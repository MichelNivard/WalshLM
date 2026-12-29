from copy import deepcopy
import unittest
import numpy as np
import torch
from evaluation.tokens import measure,aggregate
from evaluation.bootstrap import token_panel
from walshlm.queue import ident as training_id
from scripts.quality_tables import check_record,compare,ident

def fixture(chat=False):
    a=np.zeros((8,4),'i')
    a[1:,0]=[0,1,1,1,0,1,1]
    a[1:,1]=[0,1,1,0,1,1,0]
    a[2,2]=1
    a[7,3]=1
    logits=torch.zeros((7,49152))
    logits[:,0]=torch.tensor([4.,0.,.04,.5,.75,.9,1.3])
    state=None
    example=dict(index=0,origin='x',domain='chat' if chat else 'c4',source='s',length=len(a))
    out=[]
    for label in ('bf16','student'):
        metrics,diagnostics,state=measure(a,logits,state,chat,0)
        rows=[dict(**example,metrics=metrics,diagnostics=diagnostics)]
        out.append(dict(method=label,summary=aggregate(rows),items=rows))
        logits[1:5,1]=1.
    x,y=[d['summary']['metrics']['primary'] for d in out]
    out[1]['bf16']=dict(excess_nll=y['nll']-x['nll'])
    return out

class Tables(unittest.TestCase):
    def test_paired(self):
        for chat in [False,True]:
            reference,fit=fixture(chat)
            a,b=[check_record(x,reference,chat)['metrics']['primary'] for x in (reference,fit)]
            r=token_panel(dict(bf16=reference['items'],student=fit['items']),['bf16'],'unit',draws=25)
            pairs=r['results']['student']['comparisons']['bf16']
            measures=compare(b,a,pairs)
            self.assertAlmostEqual(measures['excess_nll'],fit['bf16']['excess_nll'])
            self.assertEqual(ident(fit),training_id(fit))
    def test_tamper(self):
        t,f=fixture()
        for col in ('teacher_right','margin_0.5','entropy_inf','positions_1_4','full','primary'):
            x=deepcopy(f)
            x['items'][0]['metrics'][col][0]+=1
            with self.assertRaises(ValueError):check_record(x,t,False)
        x=deepcopy(f)
        x['items'][0]['diagnostics']['high_margin_flips']+=1
        with self.assertRaises(ValueError):check_record(x,t,False)
        x=deepcopy(f)
        x['items'][0]['origin']='Z'
        with self.assertRaises(ValueError):check_record(x,t,False)
