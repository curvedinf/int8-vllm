// Derive the gfx908 v_mfma_f32_16x16x16f16 register layout: one-hot A, identity B.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
using h4 = _Float16 __attribute__((ext_vector_type(4)));
using v4f = float __attribute__((ext_vector_type(4)));
__global__ void probe(float* c, const float* a, const float* b) {
    // lane -> 4 halves for A and B, 4 floats for C
    h4 av, bv; v4f cv = {};
    for (int i = 0; i < 4; ++i) { av[i] = (_Float16)a[threadIdx.x * 4 + i]; bv[i] = (_Float16)b[threadIdx.x * 4 + i]; }
    cv = __builtin_amdgcn_mfma_f32_16x16x16f16(av, bv, cv, 0, 0, 0);
    for (int i = 0; i < 4; ++i) c[threadIdx.x * 4 + i] = cv[i];
}
int main() {
    float *a, *b, *c;
    hipMalloc(&a, 256 * 4); hipMalloc(&b, 256 * 4); hipMalloc(&c, 256 * 4);
    float ha[256], hb[256], hc[256];
    // One-hot A at (lane L, elem I); B identity hypothesis: find B layout first
    // by using A = all ones halves? Instead: B = one-hot too, A = all ones:
    // C[m][n] = sum_k A[m][k] B[k][n] = sum_k B[k][n] -> tells which n each C holds
    // and which k each B lane/elem holds. Then A = one-hot, B = identity-like (sum_n) for A layout.
    for (int i = 0; i < 256; ++i) ha[i] = 1.0f;
    // Run 1..4: B one-hot at (lane, elem) positions; A all ones -> C[m][n] = 1 at n = n(B pos) for all m
    // A layout: A one-hot at (L, I), B = identity in the derived B layout:
    // B[l][i] = 1 iff (l/16)*4 + i == l % 16. C = A -> the single 1 sits at C lane n = k(L, I).
    printf("A (lane,elem) -> (m = lane%%16, k) ; expect 1 at C lane k with all 4 rows (lane/16, elem)\n");
    for (int L = 0; L < 64; L += 5) for (int I = 0; I < 4; ++I) {
        for (int i = 0; i < 256; ++i) { ha[i] = 0.0f; hb[i] = (((i / 4) / 16) * 4 + (i % 4) == (i / 4) % 16) ? 1.0f : 0.0f; }
        ha[L * 4 + I] = 1.0f;
        float fa[256], fb[256], fc[256];
        for (int i = 0; i < 256; ++i) { fa[i] = ha[i]; fb[i] = hb[i]; fc[i] = -7.f; }
        hipMemcpy(a, fa, 1024, hipMemcpyHostToDevice); hipMemcpy(b, fb, 1024, hipMemcpyHostToDevice);
        hipMemcpy(c, fc, 1024, hipMemcpyHostToDevice);
        probe<<<1, 64>>>(c, a, b); hipDeviceSynchronize();
        hipMemcpy(hc, c, 1024, hipMemcpyDeviceToHost);
        printf("  A(%2d,%d): C ones at", L, I);
        for (int l = 0; l < 64; ++l) for (int j = 0; j < 4; ++j) if (hc[l * 4 + j] == 1.f) printf(" lane%d/elem%d", l, j);
        printf("\n");
    }
    return 0;
}
