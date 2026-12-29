// HIP wave32 kernel for gfx1100. Each wave computes one row for N token positions.
#define WL_FN static __device__ __forceinline__
#define WALSH_DATA static __device__ __constant__ const
/*TABLES*/
/*DECODE*/

template <int format, int N>
static __global__ void walsh_mm(const unsigned char * __restrict__ a,
                               const float * __restrict__ x, const float * gain,
                               float * __restrict__ dst, int n, int m, int batch) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= m) { return; }
    constexpr int mode = format < GGML_TYPE_WALSH_W4_WIDE ? format :
        GGML_TYPE_WALSH_W4 + (format - GGML_TYPE_WALSH_W4_WIDE)%3;
    constexpr int stride = mode == GGML_TYPE_WALSH_W4 || mode == GGML_TYPE_WALSH_NV ? 18 :
                           mode == GGML_TYPE_WALSH_PAIR ? 12 : 10;
    const int i = threadIdx.x;
    const int token = blockIdx.y * N;
    float sum[N] = {};
    for (int col = 0; col < n; col += 32) {
        const size_t index = ((size_t)wl_storage_row(format,row)*n+col)/32;
        const auto data = wl_read(format,a,index,stride);
        const unsigned char * p = data.p;
        float w;
        if constexpr (mode == GGML_TYPE_WALSH_NV) {
            w = wl_nv(p,i,*gain);
        } else {
            int v = wl_coeff(mode,p,i);
            #pragma unroll
            for (int h = 1; h < 32; h *= 2) {
                int other = __shfl_xor(v,h,32);
                v = other + ((i & h) ? -v : v);
            }
            w = wl_finish(mode,data,i,v,*gain);
        }
        // BF16 round to nearest even, no dense intermediate.
        unsigned int bits = __float_as_uint(w);
        w = __uint_as_float((bits+32767u+((bits>>16)&1u))&0xffff0000u);
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            if (token+j < batch) { sum[j] += w*x[(token+j)*n+col+i]; }
        }
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        #pragma unroll
        for (int h = 16; h > 0; h /= 2) { sum[j] += __shfl_xor(sum[j],h,32); }
        if (i == 0 && token+j < batch) { dst[(token+j)*m + row] = sum[j]; }
    }
}

template<int mode, int N>
static void walsh_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    auto a = dst->src[0];
    const int n = a->ne[0], m = a->ne[1], batch = dst->src[1]->ne[1];
    GGML_ASSERT(n%32 == 0 && dst->src[2] && ggml_is_scalar(dst->src[2]));
    GGML_ASSERT(mode < GGML_TYPE_WALSH_W4_PAGE || ((size_t)m*n)%1024 == 0);
    GGML_ASSERT(mode < GGML_TYPE_WALSH_W4_PAGE_ROPE || m%64 == 0);
    dim3 threads(32,4), blocks((m+3)/4,(batch+N-1)/N);
    walsh_mm<mode,N><<<blocks, threads, 0, ctx.stream()>>>(
        (const unsigned char *) a->data, (const float *) dst->src[1]->data,
        (const float *) dst->src[2]->data, (float *) dst->data, n, m, batch);
    CUDA_CHECK(cudaGetLastError());
}

static void walsh_hip(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    #define WL_CASE(mode) case mode: \
        if (dst->src[1]->ne[1] == 1) { walsh_launch<mode,1>(ctx,dst); } \
        else { walsh_launch<mode,8>(ctx,dst); } break
    switch (dst->src[0]->type) {
        WL_CASE(GGML_TYPE_WALSH_W4);
        WL_CASE(GGML_TYPE_WALSH_W2);
        WL_CASE(GGML_TYPE_WALSH_PAIR);
        WL_CASE(GGML_TYPE_WALSH_NV);
        WL_CASE(GGML_TYPE_WALSH_D4);
        WL_CASE(GGML_TYPE_WALSH_D4X);
        WL_CASE(GGML_TYPE_WALSH_W4_WIDE);
        WL_CASE(GGML_TYPE_WALSH_PAIR_WIDE);
        WL_CASE(GGML_TYPE_WALSH_W2_WIDE);
        WL_CASE(GGML_TYPE_WALSH_W4_PAGE);
        WL_CASE(GGML_TYPE_WALSH_PAIR_PAGE);
        WL_CASE(GGML_TYPE_WALSH_W2_PAGE);
        WL_CASE(GGML_TYPE_WALSH_W4_PAGE_ROPE);
        WL_CASE(GGML_TYPE_WALSH_PAIR_PAGE_ROPE);
        WL_CASE(GGML_TYPE_WALSH_W2_PAGE_ROPE);
        default: GGML_ABORT("unsupported WalshLM type");
    }
    #undef WL_CASE
}
