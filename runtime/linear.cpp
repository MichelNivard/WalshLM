// Run GGML directly on one backend. No scheduler or CPU fallback.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

static void load(ggml_tensor * t) {
    std::vector<unsigned char> data(ggml_nbytes(t));
    if (fread(data.data(),1,data.size(),stdin)!=data.size()) { exit(8); }
    ggml_backend_tensor_set(t,data.data(),0,data.size());
}

int main(int argc,char **argv) {
    if (argc!=2) { return 1; }
    auto backend=ggml_backend_init_by_type(atoi(argv[1]) ? GGML_BACKEND_DEVICE_TYPE_GPU : GGML_BACKEND_DEVICE_TYPE_CPU,nullptr);
    if (!backend) { return 2; }
    fprintf(stderr,"backend %s\n",ggml_backend_name(backend));
    int32_t h[4];
    while (fread(h,sizeof(int32_t),4,stdin)==4) {
        const int n=h[1], m=h[2], batch=h[3];
        if (!GGML_IS_WALSH(h[0]) || n%32 || n<=0 || n>8192 || m<=0 || m>65536 || int64_t(n)*m>67108864 || batch<=0 || batch>2048) { return 3; }
        auto ctx=ggml_init({1<<20,nullptr,true});
        auto w=ggml_new_tensor_2d(ctx,ggml_type(h[0]),n,m);
        auto s=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,1);
        auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,n,batch);
        auto y=ggml_mul_mat_ext(ctx,w,x,s,nullptr);
        auto graph=ggml_new_graph_custom(ctx,16,false);
        ggml_build_forward_expand(graph,y);
        if (!ggml_backend_supports_op(backend,y)) { return 4; }
        auto buf=ggml_backend_alloc_ctx_tensors(ctx,backend);
        if (!buf) { return 5; }
        load(s);
        load(w);
        load(x);
        if (ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS) { return 6; }
        ggml_backend_synchronize(backend);
        std::vector<float> result(m*batch);
        ggml_backend_tensor_get(y,result.data(),0,ggml_nbytes(y));
        fwrite(result.data(),sizeof(float),result.size(),stdout);
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(backend);
    return 0;
}
