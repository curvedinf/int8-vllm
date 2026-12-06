#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
__device__ __forceinline__ int32_t cas(int32_t addr, int32_t expected, int32_t value) {
    int32_t old;
    asm volatile("ds_cmpst_rtn_b32 %0, %1, %2, %3" : "=&v"(old) : "v"(addr), "v"(expected), "v"(value) : "memory");
    return old;
}
__global__ void k(int32_t* out) {
    __shared__ int32_t lds[64];
    lds[threadIdx.x] = -1;
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t o1 = cas(4, -1, 5);
        int32_t o2 = cas(4, 5, 7);
        int32_t o3 = cas(4, -1, 9);
        int32_t o4 = cas(8, -1, 11);
        int32_t o5 = cas(8, 11, 13);
        out[0] = o1; out[1] = o2; out[2] = o3; out[3] = lds[1]; out[4] = o4; out[5] = o5; out[6] = lds[2];
    }
    __syncthreads();
}
int main() {
    int32_t* d; hipMalloc(&d, 64); int32_t h[8] = {0};
    k<<<1, 64>>>(d); hipDeviceSynchronize(); hipMemcpy(h, d, 32, hipMemcpyDeviceToHost);
    printf("o1=%d o2=%d o3=%d final=%d | o4=%d o5=%d final2=%d (expect -1 5 5 7 | -1 11 13)\n", h[0], h[1], h[2], h[3], h[4], h[5], h[6]);
    printf("err=%s\n", hipGetErrorString(hipGetLastError()));
    return 0;
}
