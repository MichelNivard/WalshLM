// Diagnostic build only. Count calls for each input operand and each packed byte.
// The counter updates are intentionally excluded from every performance measurement.
template<typename T> struct wl_observed;
template<typename T> struct wl_meter {
    const wl_observed<T> * begin;
    unsigned * counts;
    size_t size;
};
template<typename T> static __device__ wl_meter<T> wl_counter;
template<typename T> struct wl_observed {
    T value;
    __device__ __forceinline__ operator T() const {
        const auto info=wl_counter<T>;
        const size_t j=(size_t)(this-info.begin);
        if(j>=info.size) __builtin_trap();
        atomicAdd(info.counts+j,1u);
        return value;
    }
};
static_assert(sizeof(wl_observed<float>)==sizeof(float));
static_assert(sizeof(wl_observed<unsigned char>)==1);

static __global__ void wl_init(const unsigned char * a,unsigned * p,size_t bytes,
                               const float * x,unsigned * q,size_t n) {
    wl_counter<unsigned char> = {(const wl_observed<unsigned char> *)a,p,bytes};
    wl_counter<float> = {(const wl_observed<float> *)x,q,n};
}
extern "C" int bind_access(const unsigned char * a,unsigned * p,size_t bytes,
                           const float * x,unsigned * q,size_t n,hipStream_t stream) {
    wl_init<<<1,1,0,stream>>>(a,p,bytes,x,q,n);
    return (int)hipGetLastError();
}
