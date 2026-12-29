"""Exercise card assembly with synthetic scores, including lower-rate controls."""
from unittest import TestCase
from unittest.mock import patch
from release.scorecard import panel,ident

def fixture(chat):
    key='model'+('-Instruct' if chat else '')
    methods={}
    files={'results/task-scores.csv':[]}
    labels={'BF16':'bf16','Original NVFP4':'original','Matched NVFP4':'matched-3',
            'Strongest NVFP4':'strongest','WalshLM':'3'}
    for tag in labels.values():
        h='model.safetensors' if tag=='bf16' else 'packed.safetensors'
        methods[tag]={'hashes':{h:tag}}
    lock={'boards':{key:{'methods':methods}}}
    files['configs/locked.json']=lock
    files[f'results/choices/{key}.json']={'methods':{'3':{'match':'matched-3'}}}
    quality={}
    pairs={}
    for i,(name,tag) in enumerate(labels.items()):
        spec={'key':key,'method':tag,'freeze':ident(lock)}
        q=quality[name]=dict(perplexity=5.,accuracy_pct=60+i,agreement_pct=100-i)
        files[f'results/quality/{key}/decoded/main/{tag}.json']=dict(method=tag,artifact=tag,spec=spec,
            summary=dict(metrics=dict(primary=q)))
        tasks={k:{'score':.3} for k in ('arc:easy','arc:challenge','trivia_qa','hellaswag','gsm8k')}
        if chat:
            tasks={'ifeval':dict(metrics=dict(prompt_level_strict_acc=.123)),'gsm8k':tasks['gsm8k']}
            for test,metric in [('behavior','exact_ended'),('rewrite','micro_rouge_l')]:
                files[f'results/chat/{key}/{tag}/{test}-greedy.json']=dict(name=test,seed=None,spec=spec,
                    summary={'all':{metric:.456}})
        files[f'results/core/{key}/{tag}/all.json']=dict(spec=spec,mean=.21,tasks=tasks)
        files['results/task-scores.csv'].append(dict(checkpoint=key,method=tag,scope='group',task='mean',
            metric='score',reference='',value='21.0'))
        pairs[tag]=dict(accuracy_pp=dict(estimate=4-i,ci95=[3-i,5-i],valid_draws=20000))
    files[f'results/intervals/{key}/tokens-main.json']=dict(spec=dict(freeze=ident(lock),draws=20000),
         report={'estimates':{'pooled':{'results':{'3':{'comparisons':pairs}}}}})
    return key,files,quality

class Card(TestCase):
    def test_two_panels(self):
        for chat in (False,True):
            key,files,quality=fixture(chat)
            with patch('release.scorecard.pinned',side_effect=lambda revision,path:files[path]):
                def render():return panel(key,'3','abc',quality,'https://example.org')
                s=render()
                self.assertIn('+2.00 [+1.00, +3.00] against Matched NVFP4',s)
                self.assertIn('| Original NVFP4 | 21.00 |',s)
                self.assertIn('12.30 | 30.00 | 45.60 | 45.60' if chat else 'ARC Easy',s)
                self.assertEqual(len(set(line.count('|') for line in s.splitlines() if line.startswith('|'))),1)
                if chat:
                    record=files[f'results/chat/{key}/3/behavior-greedy.json']
                    record['seed']=1729
                    with self.assertRaisesRegex(ValueError,'greedy'):render()
                    record['seed']=None
                files['results/task-scores.csv'][3]['value']='22'
                with self.assertRaisesRegex(ValueError,'core mean'):render()
                files['results/task-scores.csv'][3]['value']='21'
                files[f'results/quality/{key}/decoded/main/matched-3.json']['artifact']='wrong'
                with self.assertRaisesRegex(ValueError,'token results'):render()

