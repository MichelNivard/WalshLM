#include <hip/hip_runtime.h>
#include "ggml.h"
#include "wave.h"
#include "tile.h"

template<int mode>
static int launch(int variant, const unsigned char * a,const float * x,const float * gain,float * d,
                  int n,int m,int batch,hipStream_t stream) {
    if (m<=0 || n<=0 || n%32 || batch<=0) return -1;
    dim3 base(32,4),block((m+3)/4,(batch+7)/8);
    if (!variant) {
        if (batch==1) walsh_mm<mode,1><<<block,base,0,stream>>>(a,x,gain,d,n,m,batch);
        else walsh_mm<mode,8><<<block,base,0,stream>>>(a,x,gain,d,n,m,batch);
    } else if (variant==1 && batch<=4) {
        if (batch==1) wl_split<mode,1,2><<<m,dim3(32,2),0,stream>>>(a,x,gain,d,n,m,batch);
        else wl_split<mode,4,2><<<m,dim3(32,2),0,stream>>>(a,x,gain,d,n,m,batch);
    } else if (variant==2 && batch<=4) {
        if (batch==1) wl_split<mode,1,4><<<m,dim3(32,4),0,stream>>>(a,x,gain,d,n,m,batch);
        else wl_split<mode,4,4><<<m,dim3(32,4),0,stream>>>(a,x,gain,d,n,m,batch);
    } else if (variant==3) {
        wl_prefill<mode,32,32><<<dim3((m+31)/32,(batch+31)/32),dim3(32,4),0,stream>>>(a,x,gain,d,n,m,batch);
    } else if (variant==4) {
        wl_prefill<mode,32,64><<<dim3((m+31)/32,(batch+63)/64),dim3(32,8),0,stream>>>(a,x,gain,d,n,m,batch);
    } else return -2;
    return (int)hipGetLastError();
}
extern "C" int probe(int mode,int variant,const unsigned char * a,const float * x,const float * gain,float * d,
                     int n,int m,int batch,hipStream_t stream) {
    switch(mode) {
        /*CASES*/
        default: return -3;
    }
}
