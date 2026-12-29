// Optional gfx1100 candidates. Each wave computes one integer Walsh transform at a time.
// The tile keeps BF16 fragments only in registers and local data share.
static __device__ __forceinline__ short wl_round(float x) {
    unsigned int u=__float_as_uint(x);
    return (short)((u+32767u+((u>>16)&1u))>>16);
}

template <int format>
static __device__ __forceinline__ short wl_value(const unsigned char * a, float gain, int m, int n,
                                                  int row, int col, int i) {
    if (row>=m) return 0;
    constexpr int mode=format<GGML_TYPE_WALSH_W4_WIDE ? format :
                       GGML_TYPE_WALSH_W4 + (format-GGML_TYPE_WALSH_W4_WIDE)%3;
    constexpr int stride=mode==GGML_TYPE_WALSH_W4 || mode==GGML_TYPE_WALSH_NV ? 18 :
                         mode==GGML_TYPE_WALSH_PAIR ? 12 : 10;
    const size_t index=((size_t)wl_storage_row(format,row)*n+col)/32;
    const auto data=wl_read(format,a,index,stride);
    if constexpr(mode==GGML_TYPE_WALSH_NV) return wl_round(wl_nv(data.p,i,gain));
    int z=wl_coeff(mode,data.p,i);
    #pragma unroll
    for(int h=1;h<32;h*=2) {
        const int other=__shfl_xor(z,h,32);
        z=other+((i&h)?-z:z);
    }
    return wl_round(wl_finish(mode,data,i,z,gain));
}

// More waves per dot product. Disjoint segments and one cross-wave sum per output.
template<int format,int N,int S>
static __global__ void wl_split(const unsigned char * __restrict__ a,
        const float * __restrict__ x,const float * gain,float * __restrict__ dst,int n,int m,int batch) {
    const int row=blockIdx.x;
    const int lane=threadIdx.x, wave=threadIdx.y;
    const int token=blockIdx.y*N;
    float sum[N]={};
    for (int col=wave*32;col<n;col+=32*S) {
        const unsigned int b=(unsigned short)wl_value<format>(a,*gain,m,n,row,col,lane);
        const float w=__uint_as_float(b<<16);
        #pragma unroll
        for (int j=0;j<N;++j) if (token+j<batch) sum[j]+=w*x[(token+j)*n+col+lane];
    }
    __shared__ float partial[N][S];
    #pragma unroll
    for (int j=0;j<N;++j) {
        #pragma unroll
        for(int h=16;h>0;h/=2) sum[j]+=__shfl_xor(sum[j],h,32);
        if (!lane) partial[j][wave]=sum[j];
    }
    __syncthreads();
    if (!wave && lane<N && token+lane<batch) {
        float v=0;
        #pragma unroll
        for(int q=0;q<S;++q) v+=partial[lane][q];
        dst[(token+lane)*m+row]=v;
    }
}

// One wave per 16-by-16 output subtile. RDNA 3 requires replicated A and B
// fragments in lanes 0..15 and 16..31 for the BF16 wave32 intrinsic.
template<int format,int M,int T>
static __global__ void wl_prefill(const unsigned char * __restrict__ a,
        const float * __restrict__ x,const float * gain,float * __restrict__ dst,int n,int m,int batch) {
    constexpr int waves=M*T/256;
    static_assert(M%16==0 && T%16==0 && waves<=16);
    const int lane=threadIdx.x,wave=threadIdx.y;
    const int row=blockIdx.x*M,token=blockIdx.y*T;
    const int t=wave/(M/16)*16, r=(wave%(M/16))*16;
    using vector16=short __attribute__((ext_vector_type(16)));
    using vector8=float __attribute__((ext_vector_type(8)));
    vector8 accum={};
    __shared__ short weights[M][34];
    __shared__ short inputs[T][34];
    for (int col=0;col<n;col+=32) {
        #pragma unroll
        for (int i=wave;i<M;i+=waves)
            weights[i][lane]=wl_value<format>(a,*gain,m,n,row+i,col,lane);
        #pragma unroll
        for (int i=wave;i<T;i+=waves)
            inputs[i][lane]=(token+i<batch) ? wl_round(x[(token+i)*n+col+lane]) : 0;
        __syncthreads();
        #pragma unroll
        for (int k=0;k<32;k+=16) {
            vector16 in,weight;
            #pragma unroll
            for(int j=0;j<16;++j) {
                in[j]=inputs[t+(lane&15)][k+j];
                weight[j]=weights[r+(lane&15)][k+j];
            }
            accum=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(in,weight,accum);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j=0;j<8;++j) {
        int p=token+t+2*j+(lane>>4),q=row+r+(lane&15);
        if (p<batch && q<m) dst[p*m+q]=accum[j];
    }
}
