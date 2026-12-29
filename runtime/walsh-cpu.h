// Reference only. Decode at most 32 weights per thread at a time.
#define WL_FN static inline
#define WALSH_DATA static const
/*TABLES*/
/*DECODE*/

static void walsh_cpu(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * a = dst->src[0];
    const struct ggml_tensor * x = dst->src[1];
    const int format = a->type;
    const int mode = wl_base(format);
    const int64_t n = a->ne[0], m = a->ne[1], batch = x->ne[1];
    GGML_ASSERT(n%32 == 0 && dst->src[2] && ggml_is_scalar(dst->src[2]));
    GGML_ASSERT(format < GGML_TYPE_WALSH_W4_PAGE || (m*n)%1024 == 0);
    GGML_ASSERT(format < GGML_TYPE_WALSH_W4_PAGE_ROPE || m%64 == 0);
    const float gain = *(const float *) dst->src[2]->data;
    GGML_ASSERT(gain > 0 && isfinite(gain));
    const size_t stride = ggml_row_size(a->type,32);
    const float * input = (const float *) x->data;
    float * out = (float *) dst->data;
    for (int64_t row = params->ith; row < m; row += params->nth) {
        for (int64_t b = 0; b < batch; ++b) { out[row+b*m] = 0; }
        for (int64_t col = 0; col < n; col += 32) {
            const size_t index = ((size_t)wl_storage_row(format,row)*n+col)/32;
            struct wl_group data = wl_read(format,(const unsigned char *)a->data,index,stride);
            const unsigned char * p = data.p;
            int z[32];
            float w[32];
            if (mode != GGML_TYPE_WALSH_NV) {
                for (int i = 0; i < 32; ++i) { z[i] = wl_coeff(mode,p,i); }
                for (int h = 1; h < 32; h *= 2) {
                    for (int r = 0; r < 32; r += 2*h) {
                        for (int i = r; i < r+h; ++i) {
                            int l = z[i], right = z[i+h];
                            z[i] = l+right;
                            z[i+h] = l-right;
                        }
                    }
                }
            }
            for (int i = 0; i < 32; ++i) {
                float v = mode == GGML_TYPE_WALSH_NV ? wl_nv(p,i,gain) : wl_finish(mode,data,i,z[i],gain);
                w[i] = GGML_BF16_TO_FP32(GGML_FP32_TO_BF16(v));
            }
            for (int64_t b = 0; b < batch; ++b) {
                float sum = 0.0f;
                for (int i = 0; i < 32; ++i) { sum += input[b*n+col+i]*w[i]; }
                out[row+b*m] += sum;
            }
        }
    }
}
