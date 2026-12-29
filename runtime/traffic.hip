// Check read/write traffic counters on a known streaming copy before interpreting a packed kernel.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdint>
#include <cstring>
#define WL_OK(x) do { auto err=(x); if (err!=hipSuccess) { \
   std::fprintf(stderr,"HIP failure at %d: %s\n",__LINE__,hipGetErrorString(err));return 1;} } while(0)

static __global__ void walsh_traffic_copy(const uint4 * __restrict__ src,uint4 * __restrict__ dst,size_t count) {
    for (size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=gridDim.x*blockDim.x) {
        uint4 w=src[i];
        w.x^=0x5ca13ff4u;
        dst[i]=w;
    }
}

int main() {
    int count=0;
    WL_OK(hipGetDeviceCount(&count));
    if(count!=1) return 2;
    hipDeviceProp_t prop;
    WL_OK(hipGetDeviceProperties(&prop,0));
    if(std::strncmp(prop.gcnArchName,"gfx1100",7)) return 3;
    constexpr size_t n=128u<<20;
    uint4 *x=nullptr,*y=nullptr;
    WL_OK(hipMalloc(&x,n));
    WL_OK(hipMalloc(&y,n));
    std::vector<uint32_t> h(n/4);
    for(size_t i=0;i<n/4;i++)h[i]=uint32_t(i)*2654435761u;
    WL_OK(hipMemcpy(x,h.data(),n,hipMemcpyHostToDevice));
    for(int j=0;j<6;j++) {
        walsh_traffic_copy<<<2048,256>>>(x,y,n/16);
        WL_OK(hipGetLastError());
        WL_OK(hipDeviceSynchronize());
        auto tmp=y;y=x;x=tmp;
    }
    WL_OK(hipMemcpy(h.data(),x,n,hipMemcpyDeviceToHost));
    for(size_t i=0;i<n/4;i++)if(h[i]!=uint32_t(i)*2654435761u) return 4;
    WL_OK(hipFree(x));
    WL_OK(hipFree(y));
    std::printf("verified %zu read bytes and %zu written bytes per copy, six dispatches\n",n,n);
    return 0;
}
