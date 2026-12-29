// Input is one 32-weight segment, or two consecutive 16-weight NV blocks.
WL_FN float wl_nv(const unsigned char * p, int i, float gain) {
    p += (i >> 4) * 9;
    int q = (p[1 + ((i & 15) >> 1)] >> (4 * (i & 1))) & 15;
    float s = wl_f8[p[0] & 127] * gain;
    return (q & 8 ? -s : s) * wl_f4[q & 7];
}

WL_FN int wl_coeff(int mode, const unsigned char * p, int i) {
    int q;
    if (mode == GGML_TYPE_WALSH_W4) {
        return 2*((p[2 + (i >> 1)] >> (4 * (i & 1))) & 15) - 15;
    } else if (mode == GGML_TYPE_WALSH_W2) {
        return 2*((p[2 + (i >> 2)] >> (2 * (i & 3))) & 3) - 3;
    } else if (mode == GGML_TYPE_WALSH_PAIR) {
        int pos = 5*(i & 15), offset = 2 + (pos >> 3);
        q = ((p[offset] | ((offset < 11 ? p[offset+1] : 0) << 8)) >> (pos & 7)) & 31;
        int code = q & 7;
        return i < 16 ? (q & 8 ? -1 : 1)*(2*(code/3)+1) : (q & 16 ? -1 : 1)*(2*(code%3)+1);
    } else if (mode == GGML_TYPE_WALSH_D4) {
        return 2*wl_d4[4*p[2 + (i >> 2)] + (i & 3)];
    } else {
        int j = i >> 2;
        q = ((p[1+j] | (p[2+j]<<8)) >> j) & 511;
        return 2*wl_d4x[4*q + (i & 3)];
    }
}

WL_FN float wl_finish(int mode, const unsigned char * p, int i, int v, float gain) {
    int r = p[0], l = mode == GGML_TYPE_WALSH_D4X ? ((157*r+53)&255) : p[1];
    int k = (mode == GGML_TYPE_WALSH_D4X ? r : l+r) & 15;
    double step = mode == GGML_TYPE_WALSH_W4 ? wl_step_w4[k] :
                  mode == GGML_TYPE_WALSH_PAIR ? wl_step_pair[k] :
                  mode == GGML_TYPE_WALSH_W2 ? wl_step_w2[k] :
                  mode == GGML_TYPE_WALSH_D4 ? wl_step_d4[k] : wl_step_d4x[k];
    if ((wl_sign[i < 16 ? l : 256+r] >> (i & 15)) & 1) { v = -v; }
    return (float)((v*0.5)*step*gain);
}
#undef WL_FN
#undef WALSH_DATA
