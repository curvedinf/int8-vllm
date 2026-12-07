// SPDX-License-Identifier: Apache-2.0
// QSA union planner for gfx908 (MI100): shared pages of sixteen neighbouring
// queries. See the Python wrapper for the contract. Each block handles one
// group of 16 query rows; a 4096-slot hash table in LDS holds the union of
// their selected four-token pages with a bit per (query, token-in-page).
// Input: indices[row, w] logical token positions (-1 = pad), token_to_req[row]
// request ids (-1 = pad row), block_table[request, logical page] physical
// pages of page_tokens tokens. Output: pages[g, :count] = resolved cache slot
// = physical_page * page_tokens + token_in_page of the block's first token
// (four-token indexer blocks never straddle a page), masks[g, 0/1, :count]
// (bit query*4 + token_in_block; word 0 = queries 0-7), counts[g] (bit 31 set
// = table overflow, caller must fall back). A group may straddle requests.
#include <hip/hip_runtime.h>

#include <cstdint>

constexpr int kGroup = 16;
constexpr int kThreads = 256;
constexpr int kCap = 4096;
constexpr int kProbe = 64;

__device__ __forceinline__ int32_t lds_cas(int32_t addr, int32_t expected, int32_t value) {
    int32_t old;
    asm volatile("ds_cmpst_rtn_b32 %0, %1, %2, %3"
                 : "=&v"(old) : "v"(addr), "v"(expected), "v"(value) : "memory");
    return old;
}

__device__ __forceinline__ int32_t lds_or(int32_t addr, int32_t value) {
    int32_t old;
    asm volatile("ds_or_rtn_b32 %0, %1, %2" : "=&v"(old) : "v"(addr), "v"(value) : "memory");
    return old;
}

extern "C" __global__ void __launch_bounds__(kThreads, 1) qsa_union_plan(
    const int32_t* __restrict__ indices, int32_t* __restrict__ pages,
    int32_t* __restrict__ masks, int32_t* __restrict__ counts,
    const int32_t* __restrict__ token_to_req,
    const int32_t* __restrict__ block_table,
    int table_width,
    int page_tokens,
    int num_pages,
    int rows,
    int width) {
    __shared__ int32_t smem[3 * kCap + kThreads + 1];
    int32_t* keys = smem;
    int32_t* lo = smem + kCap;
    int32_t* hi = smem + 2 * kCap;
    int32_t* chunk = smem + 3 * kCap;
    int32_t* overflow = chunk + kThreads;
    const int tid = threadIdx.x;
    const int group = blockIdx.x;
    const int row_base = group * kGroup;
    // ds_* addresses are byte offsets from the group segment; the single shared
    // array is its only occupant, so keys sits at 0 and the rest are fixed strides.
    const int base_lo = kCap * 4;
    const int base_hi = 2 * kCap * 4;
    const int key_base = 0;
    for (int i = tid; i < kCap; i += kThreads) {
        keys[i] = -1;
        lo[i] = 0;
        hi[i] = 0;
    }
    chunk[tid] = 0;
    *overflow = 0;
    __syncthreads();

    const int entries = kGroup * width;
    for (int e = tid; e < entries; e += kThreads) {
        const int query = e / width;
        const int sel = e % width;
        const int row = row_base + query;
        if (row >= rows) continue;
        const int token = indices[row * width + sel];
        if (token < 0) continue;
        const int request = token_to_req[row];
        if (request < 0) continue;
        // Out-of-range selections (page beyond the table, unallocated page)
        // are dropped like the Triton kernel's validity masks; their mask bits
        // stay zero, so the attention ignores them.
        const int tok_base = token & ~3;
        const int page_idx = tok_base / page_tokens;
        if (page_idx >= table_width) continue;
        const int phys = block_table[static_cast<int64_t>(request) * table_width + page_idx];
        if (phys < 0 || phys >= num_pages) continue;
        const int page = phys * page_tokens + (tok_base - page_idx * page_tokens);
        const int bit = query * 4 + (token & 3);
        const int word_base = (query < 8) ? base_lo : base_hi;
        const int shift = (query < 8) ? bit : bit - 32;
        const int hash = (page * -1640531535) & (kCap - 1);
        int r = 0;
        bool hit = false;
        #pragma unroll 1
        while (r < kProbe && !hit) {
            const int slot = (hash + r) & (kCap - 1);
            // A fresh slot takes this page; an occupied one is left alone.
            lds_cas(key_base + slot * 4, -1, page);
            hit = keys[slot] == page;
            if (hit) lds_or(word_base + slot * 4, 1 << shift);
            ++r;
        }
        if (!hit) *overflow = 1;  // caller must take the per-query path for this group
    }
    __syncthreads();

    // Atomics-free compaction: count, prefix (thread 0), scatter.
    int mine = 0;
    for (int i = tid; i < kCap; i += kThreads) {
        if (keys[i] != -1 && ((lo[i] | hi[i]) != 0)) ++mine;
    }
    chunk[tid] = mine;
    __syncthreads();
    if (tid == 0) {
        int run = 0;
        for (int t = 0; t < kThreads; ++t) {
            const int c = chunk[t];
            chunk[t] = run;
            run += c;
        }
        counts[group] = run | (*overflow << 31);
    }
    __syncthreads();
    int pos = chunk[tid];
    int32_t* out_p = pages + (int64_t)group * kCap;
    int32_t* out_m = masks + (int64_t)group * 2 * kCap;
    for (int i = tid; i < kCap; i += kThreads) {
        if (keys[i] != -1 && ((lo[i] | hi[i]) != 0)) {
            out_p[pos] = keys[i];
            out_m[pos] = lo[i];
            out_m[kCap + pos] = hi[i];
            ++pos;
        }
    }
}
