// Input is one 32-weight segment, or two consecutive 16-weight NV blocks.
WL_FN float wl_nv(const unsigned char * p, int i, float gain) {
    p += (i >> 4) * 9;
    int q = (p[1 + ((i & 15) >> 1)] >> (4 * (i & 1))) & 15;
    float s = wl_f8[p[0] & 127] * gain;
    return (q & 8 ? -s : s) * wl_f4[q & 7];
}

// A page can cross projection rows. For 64-dimensional Q/K heads in those
// matrices, map logical GGML rows to their native order before reading a page.
WL_FN int wl_storage_row(int mode, int row) {
    return mode >= GGML_TYPE_WALSH_W4_PAGE_ROPE ?
        (row & ~63) + ((row & 1) << 5) + ((row & 63) >> 1) : row;
}

WL_FN int wl_base(int mode) {
    return mode < GGML_TYPE_WALSH_W4_WIDE ? mode :
        GGML_TYPE_WALSH_W4 + (mode - GGML_TYPE_WALSH_W4_WIDE)%3;
}

struct wl_group {
    const unsigned char * p;
    int selector;
    int exponent;
};

WL_FN struct wl_group wl_read(int mode, const unsigned char * src, size_t index, size_t stride) {
    struct wl_group out;
    out.p = src + index*stride;
    out.selector = 0;
    out.exponent = 0;
    if (mode == GGML_TYPE_WALSH_NV) { return out; }
    if (mode < GGML_TYPE_WALSH_W4_PAGE) {
        const int lo = out.p[0], hi = out.p[1];
        out.selector = lo | (hi << 8);
        if (mode >= GGML_TYPE_WALSH_W4_WIDE && ((hi+lo)&15) == 15 && hi >= 64) {
            out.exponent = (hi >> 4) - 3;
        }
        return out;
    }
    const unsigned char * head = src + (index & ~(size_t)31)*stride;
    const int j = index & 31;
    const unsigned int mask = !(head[0]&1) ? 0u : (head[0] >> 1) |
        ((unsigned)head[1]<<7) | ((unsigned)head[2]<<15) | ((unsigned)head[3]<<23) |
        ((unsigned)head[4]<<31);
    const int n = __builtin_popcount(mask);
    const int bits = 479-4*n, q = bits/32, r = bits%32;
    const int pos = n ? 33+j*q+(j < r ? j : r) : (j ? j*16 : 1);
    const int w = n ? q+(j < r) : (j ? 16 : 15);
    const unsigned char * sel = head+(pos>>3);
    out.selector = ((sel[0] | (sel[1]<<8) | (sel[2]<<16)) >> (pos&7)) & ((1<<w)-1);
    if ((mask >> j)&1) {
        const int before = __builtin_popcount(mask & ((1u<<j)-1));
        const int at = 512-4*(n-before);
        out.exponent = 1+((head[at/8]>>(at&7))&15);
    }
    // wl_coeff addresses the first coefficient byte at p[2].
    out.p = head+62+j*(stride-2);
    return out;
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

WL_FN float wl_finish(int mode, struct wl_group data, int i, int v, float gain) {
    int r = data.selector&255, l = mode == GGML_TYPE_WALSH_D4X ? ((157*r+53)&255) : (data.selector>>8);
    int k = (mode == GGML_TYPE_WALSH_D4X ? r : l+r) & 15;
    double step = mode == GGML_TYPE_WALSH_W4 ? wl_step_w4[k] :
                  mode == GGML_TYPE_WALSH_PAIR ? wl_step_pair[k] :
                  mode == GGML_TYPE_WALSH_W2 ? wl_step_w2[k] :
                  mode == GGML_TYPE_WALSH_D4 ? wl_step_d4[k] : wl_step_d4x[k];
    if ((wl_sign[i < 16 ? l : 256+r] >> (i & 15)) & 1) { v = -v; }
    return (float)((v*0.5)*step*gain*wl_exp[data.exponent]);
}
#undef WL_FN
#undef WALSH_DATA
