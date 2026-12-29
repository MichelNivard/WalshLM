"""Generate the private GGML extension against the exact upstream revision.
Run with python -m runtime.adapt on a clean, detached llama.cpp source tree.
"""
from pathlib import Path
import subprocess,sys,math
from walshlm import codec,wide,page,loader

UPSTREAM='e7cf044795a45a80a7882f2399a462ab7135e521'
FORMATS=['w4','pair','w2','nv','d4','d4x']+list(loader.RANGED)+[m+'-rope' for m in page.MODES]
def name(m):return 'WALSH_'+m.upper().replace('-','_')
def tables():
    signed=[sum(int(x<0)<<i for i,x in enumerate(row)) for row in codec.MASK.reshape(512,16)]
    def emit(t,n,vals,fmt):
        return f'WALSH_DATA {t} wl_{n}[] = {{\n'+''.join('    '+', '.join(map(fmt,vals[i:i+16]))+',\n'
                         for i in range(0,len(vals),16))+'};\n'
    s=emit('unsigned short','sign',signed,lambda x:hex(x))
    s+=emit('float','f4',codec.F4,lambda x:str(float(x))+'f')
    s+=emit('float','f8',list(codec.F8)+[0],lambda x:str(float(x))+'f')
    s+=emit('signed char','d4',codec.lattice(256).ravel(),lambda x:str(int(x)))
    s+=emit('signed char','d4x',codec.lattice(512).ravel(),lambda x:str(int(x)))
    for m in FORMATS[:6]:
        if m!='nv':s+=emit('double','step_'+m,codec.STEPS[m]/math.sqrt(32),lambda x:repr(float(x)))
    s+=emit('double','exp',[2.**(e/3.) for e in range(17)],lambda x:repr(float(x)))
    return s

def patch(tree):
    def git(*args):
        return subprocess.check_output(['git','-C',str(tree),*args],text=True).strip()
    if git('rev-parse','HEAD')!=UPSTREAM or git('status','--porcelain'):
        raise RuntimeError('use a clean checkout at '+UPSTREAM)
    def sub(file,needle,new):
        path=tree/file
        t=path.read_text()
        if t.count(needle)!=1:raise RuntimeError((file,needle,t.count(needle)))
        path.write_text(t.replace(needle,new))
    def before(file,needle,new):
        sub(file,needle,new+needle)
    def lines(fn):return ''.join(fn(name(m),i,codec.GROUP[m.split('-')[0]],codec.BLOCK_BYTES[m.split('-')[0]])+'\n' for i,m in enumerate(FORMATS,144))
    cases=lines(lambda n,*_:f'        case GGML_TYPE_{n}:')
    sub('ggml/include/ggml.h','        GGML_TYPE_COUNT   = 144,',
        lines(lambda n,i,*_:f'        GGML_TYPE_{n} = {i},')+'        GGML_TYPE_COUNT = 159,')
    before('ggml/include/ggml.h','    enum ggml_ftype {',
       '    #define GGML_IS_WALSH(t) ((t) >= GGML_TYPE_WALSH_W4 && (t) <= GGML_TYPE_WALSH_W2_PAGE_ROPE)\n\n')
    before('ggml/src/ggml.c','    [GGML_TYPE_NVFP4] = {',
        lines(lambda n,i,g,b:f'    [GGML_TYPE_{n}] = {{ .type_name = "{n.lower()}", .blck_size = {g}, .type_size = {b}, .is_quantized = true }},'))
    before('ggml/src/ggml.c','        case GGML_TYPE_NVFP4:\n',cases)
    before('ggml/src/ggml-cpu/ggml-cpu.c','    [GGML_TYPE_NVFP4] = {',
        lines(lambda n,*_:f'    [GGML_TYPE_{n}] = {{ .vec_dot_type = GGML_TYPE_F32, .nrows = 1 }},'))
    before('ggml/src/ggml-quants.c','        case GGML_TYPE_NVFP4:\n',
        cases+'''            if (type == GGML_TYPE_WALSH_NV) {
                for (size_t j = 0; j < nb; ++j) {
                    if (((const uint8_t *) data)[9*j] > 126) { return false; }
                }
            }
            break;
''')
    before('include/llama.h','        LLAMA_FTYPE_MOSTLY_PTQ1_0',
        lines(lambda n,i,*_:f'        LLAMA_FTYPE_MOSTLY_{n} = {i},'))
    before('src/llama-model-loader.cpp','        case LLAMA_FTYPE_MOSTLY_PTQ1_0:',
        lines(lambda n,*_:f'        case LLAMA_FTYPE_MOSTLY_{n}: name = "{n}"; break;'))
    before('src/llama-model-loader.cpp','            case GGML_TYPE_PTQ1_0:',
        lines(lambda n,*_:f'            case GGML_TYPE_{n}: ftype = LLAMA_FTYPE_MOSTLY_{n}; break;'))
    c='gguf-py/gguf/constants.py'
    before(c,'    PTQ1_0  = 143',lines(lambda n,i,*_:f'    {n} = {i}'))
    before(c,'    MOSTLY_PTQ1_0 ',lines(lambda n,i,*_:f'    MOSTLY_{n} = {i}'))
    before(c,'    GGMLQuantizationType.PTQ1_0:',lines(lambda n,i,g,b:f'    GGMLQuantizationType.{n}: ({g}, {b}),'))
    support='''            if (GGML_IS_WALSH(op->src[0]->type)) {
                return op->op == GGML_OP_MUL_MAT && op->src[1]->type == GGML_TYPE_F32 &&
                       op->type == GGML_TYPE_F32 && op->src[2] && ggml_is_scalar(op->src[2]) &&
                       op->src[2]->type == GGML_TYPE_F32 && op->src[3] == NULL &&
                       ggml_is_matrix(op->src[0]) && ggml_is_matrix(op->src[1]) &&
                       ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
                       ggml_is_contiguous(op);
            }
'''
    before('ggml/src/ggml-cpu/ggml-cpu.cpp','            if (ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD &&',support)
    before('ggml/src/ggml-cuda/ggml-cuda.cu','                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {',
           '#ifdef GGML_USE_HIP\n'+support+'#endif\n')
    folder=Path(__file__).parent
    for kind in ['cpu','hip']:
        root=tree/'ggml/src'/('ggml-cpu' if kind=='cpu' else 'ggml-cuda')
        (root/'walsh.h').write_text((folder/('walsh-'+kind+'.h')).read_text().replace('/*TABLES*/',tables()).replace('/*DECODE*/',(folder/'decode.h').read_text()))
    before('ggml/src/ggml-cpu/ggml-cpu.c','void ggml_compute_forward_mul_mat(\n','#include "walsh.h"\n\n')
    before('ggml/src/ggml-cpu/ggml-cpu.c','    // the FWHT writes F32 only',
            '    if (GGML_IS_WALSH(src0->type)) { walsh_cpu(params, dst); return; }\n')
    file='ggml/src/ggml-cuda/mm.cu'
    before(file,'void ggml_cuda_op_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {',
           '#ifdef GGML_USE_HIP\n#include "walsh.h"\n#endif\n\n')
    before(file,'    const bool scale_folded = dst->op == GGML_OP_MUL_MAT_ID ?',
           '#ifdef GGML_USE_HIP\n    if (GGML_IS_WALSH(dst->src[0]->type)) { walsh_hip(ctx, dst); return; }\n#endif\n')
if __name__=='__main__':patch(Path(sys.argv[1]))
