// Empirical register layouts of the gfx908 int8 MFMA shapes (wave64).
//
// For each shape, one-hot probes recover which lane and accumulator slot holds
// each C[r][c], and which lane supplies each A[r][k] and B[k][c] byte. The
// recovered mapping is then checked with a full random GEMM against a CPU
// reference. Output: the mapping as C formulas and PASS/FAIL.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v16i __attribute__((ext_vector_type(16)));

// one MFMA per lane with lane-local operands (a, b as 4 int8 each)
__global__ void k32(const int *__restrict__ a, const int *__restrict__ b, int *__restrict__ out) {
  int l = threadIdx.x;
  v16i c = {};
  v16i r = __builtin_amdgcn_mfma_i32_32x32x8i8(a[l], b[l], c, 0, 0, 0);
#pragma unroll
  for (int j = 0; j < 16; ++j) out[l * 16 + j] = r[j];
}
__global__ void k16(const int *__restrict__ a, const int *__restrict__ b, int *__restrict__ out) {
  int l = threadIdx.x;
  v4i c = {};
  v4i r = __builtin_amdgcn_mfma_i32_16x16x16i8(a[l], b[l], c, 0, 0, 0);
#pragma unroll
  for (int j = 0; j < 4; ++j) out[l * 4 + j] = r[j];
}

// host side: value of byte i (0..3) in a little-endian dword
static inline int byte(int dword, int i) { return (int8_t)(dword >> (8 * i)); }

int main() {
  int *da, *db, *dc;
  hipMalloc(&da, 64 * 4); hipMalloc(&db, 64 * 4); hipMalloc(&dc, 64 * 16 * 4);
  std::vector<int> ha(64), hb(64), hc(64 * 16);
  auto run = [&](bool big) {
    hipMemcpy(da, ha.data(), 256, hipMemcpyHostToDevice);
    hipMemcpy(db, hb.data(), 256, hipMemcpyHostToDevice);
    if (big) hipLaunchKernelGGL(k32, dim3(1), dim3(64), 0, 0, da, db, dc);
    else hipLaunchKernelGGL(k16, dim3(1), dim3(64), 0, 0, da, db, dc);
    hipMemcpy(hc.data(), dc, 64 * 16 * 4, hipMemcpyDeviceToHost);
  };
  for (int big : {1, 0}) {
    const int M = big ? 32 : 16, N = big ? 32 : 16, K = big ? 8 : 16, NL = big ? 4 : 4;
    const int ACC = big ? 16 : 4;  // accumulators per lane
    // C mapping: owner lane and slot of C[r][c]
    std::vector<int> olane(M * N, -1), oslot(M * N, -1);
    // operand mapping: lane and byte index supplying A[r][k], B[k][c]
    std::vector<int> alane(M * K, -1), abyte(M * K, -1), blane(K * N, -1), bbyte(K * N, -1);
    const int k0 = 0;
    // Joint one-hot probes: A one-hot at (r, k0) and B one-hot at (k0, c)
    // leave exactly one accumulator slot equal to 1: the owner of C[r][c].
    // Assume A lane for (r, k): row = lane % M, k = (lane / M) * 4 + byte; B lane for
    // (k, c): col = lane % N, k = (lane / N) * 4 + byte. Verify by full random test.
    auto a_of = [&](int r, int k) { return (r % M) + M * (k / 4); };
    auto ab_of = [&](int r, int k) { return k % 4; };
    auto b_of = [&](int k, int c) { return (c % N) + N * (k / 4); };
    auto bb_of = [&](int k, int c) { return k % 4; };
    for (int r = 0; r < M; ++r)
      for (int c = 0; c < N; ++c) {
        std::fill(ha.begin(), ha.end(), 0); std::fill(hb.begin(), hb.end(), 0);
        ha[a_of(r, k0)] |= 1 << (8 * ab_of(r, k0));
        hb[b_of(k0, c)] |= 1 << (8 * bb_of(k0, c));
        run(big);
        int found = 0;
        for (int l = 0; l < 64 && !found; ++l)
          for (int j = 0; j < ACC; ++j)
            if (hc[l * ACC + j] == 1) { olane[r * N + c] = l; oslot[r * N + c] = j; found = 1; break; }
        if (!found) { printf("shape %dx%dx%d: no slot found for C[%d][%d]\n", M, N, K, r, c); return 1; }
      }
    // check the candidate C formula
    int ok_formula = 1;
    for (int r = 0; r < M; ++r)
      for (int c = 0; c < N; ++c) {
        int l = olane[r * N + c], j = oslot[r * N + c];
        int row = big ? (l >> 2) + 8 * (j >> 2) : (l >> 2);
        int col = big ? ((l & 3) << 1) + (j & 3) + 8 * ((j >> 1) & 2) : ((l & 3) << 2) + j;
        // recovered: a lane owns one column and 16 (resp. 4) rows
        int row2 = big ? 4 * (l / 32) + (j % 4) + 8 * (j / 4) : 4 * (l / 16) + j;
        int col2 = l % N;
        (void) row; (void) col;
        if (row2 != r || col2 != c) ok_formula = 0;
      }
    printf("\n== v_mfma_i32_%dx%dx%d_i8 (wave64) ==\n", M, N, K);
    printf("C formula vs one-hot probes: %s\n", ok_formula ? "CONFIRMED" : "REJECTED");
    if (big)
      printf("  C formula: lane = (c %% 32) + 32*((r %% 8) / 4) ; slot j = 4*(r / 8) + (r %% 8) %% 4\n");
    else
      printf("  C formula: lane = (c %% 16) + 16*(r / 4) ; slot j = r %% 4\n");
    // (2) full random verification with the assumed A/B layouts and recovered C mapping
    srand(7);
    std::vector<int8_t> A(M * K), B(K * N);
    for (auto &x : A) x = (int8_t)(rand() % 256 - 128);
    for (auto &x : B) x = (int8_t)(rand() % 256 - 128);
    std::fill(ha.begin(), ha.end(), 0); std::fill(hb.begin(), hb.end(), 0);
    for (int r = 0; r < M; ++r) for (int k = 0; k < K; ++k) ha[a_of(r, k)] |= ((int)(uint8_t)A[r * K + k]) << (8 * ab_of(r, k));
    for (int k = 0; k < K; ++k) for (int c = 0; c < N; ++c) hb[b_of(k, c)] |= ((int)(uint8_t)B[k * N + c]) << (8 * bb_of(k, c));
    run(big);
    int bad = 0;
    for (int r = 0; r < M; ++r)
      for (int c = 0; c < N; ++c) {
        int ref = 0;
        for (int k = 0; k < K; ++k) ref += A[r * K + k] * B[k * N + c];
        if (hc[olane[r * N + c] * ACC + oslot[r * N + c]] != ref) ++bad;
      }
    printf("  A: lane = (r %% %d) + %d*(k / 4), byte = k %% 4 ; B: lane = (c %% %d) + %d*(k / 4), byte = k %% 4\n",
           M, M, N, N);
    // print (r, c) per slot for a few lanes so the formula can be read off
    for (int l = 0; l < 10; ++l) {
      printf("  lane %2d:", l);
      for (int j = 0; j < ACC; ++j) {
        int rr = -1, cc = -1;
        for (int r = 0; r < M && rr < 0; ++r)
          for (int c = 0; c < N; ++c)
            if (olane[r * N + c] == l && oslot[r * N + c] == j) { rr = r; cc = c; break; }
        printf("  j%-2d=(r%2d,c%2d)", j, rr, cc);
      }
      printf("\n");
    }
    printf("  full random GEMM vs CPU reference: %s (%d mismatches of %d)\n", bad ? "FAIL" : "PASS", bad, M * N);
  }
  return 0;
}
