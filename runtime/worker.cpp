// Private binary pipes for exact supplied-token tests and generation, no network listener.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}

static bool observe(ggml_tensor * t, bool ask, void *) {
    if (ask && t->op == GGML_OP_MUL_MAT && GGML_IS_WALSH(t->src[0]->type)) {
        const auto w = t->src[0];
        static std::set<std::string> seen;
        std::string name = w->name;
        if (w->buffer && seen.insert(name).second) {
            fprintf(stderr,"walsh_weight %s %s\n",name.c_str(),ggml_backend_buffer_name(w->buffer));
        }
    }
    return false;
}

static void bytes(const void * data, size_t size) {
    if (fwrite(data,1,size,stdout)!=size) { throw std::runtime_error("pipe write"); }
}

int main(int argc, char ** argv) {
    if (argc != 7) {
        fprintf(stderr,"usage: worker MODEL N_GPU_LAYERS CONTEXT_PER_SEQ SEQS THREADS CHECK\n");
        return 2;
    }
    const auto start = Clock::now();
    llama_backend_init();
    const int layers=atoi(argv[2]), n_ctx=atoi(argv[3]), seqs=atoi(argv[4]), threads=atoi(argv[5]);
    const bool check=atoi(argv[6])!=0;
    llama_model_params mp=llama_model_default_params();
    mp.n_gpu_layers=layers;
    mp.split_mode=LLAMA_SPLIT_MODE_LAYER;
    // llama.cpp assigns the output layer a slot too. For 25 and 31 slots this
    // boundary assigns exactly half the transformer blocks to each card.
    std::vector<float> split(llama_max_devices(),0.0f);
    if (layers > 0 && split.size() >= 2) {
        split[0]=47.0f;
        split[1]=53.0f;
        mp.tensor_split=split.data();
    }
    mp.check_tensors=check;
    llama_model * model=llama_model_load_from_file(argv[1],mp);
    if (!model) { return 3; }
    llama_context_params cp=llama_context_default_params();
    cp.n_ctx=n_ctx*seqs;
    cp.n_seq_max=seqs;
    cp.n_batch=std::min(n_ctx*seqs,2048);
    cp.n_ubatch=std::min<int>(cp.n_batch,512);
    cp.n_threads=cp.n_threads_batch=threads;
    cp.type_k=cp.type_v=GGML_TYPE_BF16;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_AUTO;
    cp.offload_kqv=layers!=0;
    if (check) { cp.cb_eval=observe; }
    llama_context * ctx=llama_init_from_model(model,cp);
    if (!ctx) { return 4; }
    llama_batch_ext * batch=llama_batch_ext_init(ctx);
    const int vocab=llama_vocab_n_tokens(llama_model_get_vocab(model));
    const auto load_time=seconds(start);
    bytes(&vocab,sizeof(int));
    bytes(&load_time,sizeof(double));
    fflush(stdout);
    int32_t cmd[4];
    // [reset, sequence count, tokens per sequence, outputs (0 last argmax, 1 all logits, 2 last logits)]
    int pos=0;
    while (fread(cmd,sizeof(int32_t),4,stdin)==4) {
        const int reset=cmd[0], count=cmd[1], len=cmd[2], op=cmd[3];
        if (count<=0 || count>seqs || len<=0 || len>n_ctx || op<0 || op>2) { return 5; }
        if (reset) {
            llama_memory_clear(llama_get_memory(ctx),false);
            pos=0;
        }
        if (pos+len>n_ctx) { return 6; }
        std::vector<llama_token> ids(count*len);
        if (fread(ids.data(),sizeof(llama_token),ids.size(),stdin)!=ids.size()) { return 7; }
        const int chunk=cp.n_batch/count;
        for (int base=0; base<len; base+=chunk) {
            const int end=std::min(len,base+chunk);
            llama_batch_ext_clear(batch);
            for (int s=0; s<count; ++s) {
                for (int j=base; j<end; ++j) {
                    const auto id=ids[s*len+j];
                    if (id<0 || id>=vocab) { return 8; }
                    const int idx=llama_batch_ext_add_token(batch,s,id);
                    const llama_pos p=pos+j;
                    if (idx<0) { return 9; }
                    llama_batch_ext_set_pos(batch,idx,&p);
                    llama_batch_ext_set_output_logits(batch,idx,op==1 || j==len-1);
                }
            }
            if (llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)) { return 10; }
            llama_synchronize(ctx);
            for (int s=0; s<count; ++s) {
                for (int j=base; j<end; ++j) {
                    if (op!=1 && j!=len-1) { continue; }
                    const float * logits=llama_get_logits_ith(ctx,s*(end-base)+j-base);
                    if (!logits) { return 11; }
                    if (op==0) {
                        const int best=std::max_element(logits,logits+vocab)-logits;
                        bytes(&best,sizeof(int));
                    } else { bytes(logits,vocab*sizeof(float)); }
                }
            }
        }
        pos+=len;
        fflush(stdout);
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
