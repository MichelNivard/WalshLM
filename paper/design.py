"""Evaluation protocol, split evidence and independent prompt checks."""
from .typeset import Book,result

def split(b):
    b.start('Design    /    Data separation','What was held out during compression?')
    b.para('The four checkpoints have separate teachers, fits and leaderboards. A prompt taken from public releases related to SmolLM2 training may already be familiar to the source model. Here, held out means excluded from the compression fit and its tuning. We cannot infer absence from pretraining or instruction tuning.')
    b.head('From whole documents to token windows')
    b.para('Base calibration and development draw in turn from WikiText-103 training articles, Python-Edu and Cosmopedia v2. We hash the source and document or repository identity before slicing. One of ten buckets supplies development. The final prose and code windows use separate sources, with 1,024, 2,048 and 4,096 tokens. We never score a prediction across a document boundary. We report WikiText-2 separately for historical continuity.')
    b.para('Instruct draws public training conversations from smol-smoltalk for 135M and SmolTalk for 1.7B. Within a source we stratify by single or multiple turns and by prompt and response lengths, divided at 128 tokens. Complete held-out conversations from the corresponding test split and UltraChat supply the final two domains.')
    rows=[]
    for size in ['135M','1.7B']:
        for chat in [False,True]:
            key='SmolLM2-'+size+('-Instruct' if chat else '')
            names=['smol-smoltalk' if size=='135M' else 'SmolTalk','UltraChat'] if chat else ['C4','GitHub Code Clean']
            records=[r for r in result('split-'+key)['splits'] if r['set'].startswith('test-')]
            for label,r in zip(names,records,strict=True):
                assert label.lower().split()[0] in r['set']
                n,total,count=('examples','input_tokens','assistant_tokens') if chat else ('docs','tokens','targets')
                rows.append([size+(' Instruct' if chat else ' Base'),label,f"{r[n]:,}",f"{r[total]:,}",f"{r[count]:,}"])
    b.table(['Checkpoint','Source','Items','Input tokens','Scored targets'],rows,[108,131,62,98,107],height=16.5)
    b.note('Base has one fewer target than input tokens in each window. Instruct counts assistant content only. Prompts, role headers, end markers and padding contribute context or structure and receive no primary score.')
    b.head('Screening and a correction before scoring')
    pre=result('extra-preflight')
    clean=result('extra-clean')
    replacements=[result('clean-SmolLM2-'+k+'-Instruct')['replacements'] for k in ['135M','1.7B']]
    assert pre['matches']==9 and clean['matches']==0 and replacements==[7,2]
    b.para('We compared normalized words, exact ten-word runs and sets of five-word shingles, rejecting Jaccard similarities of 0.8 or higher. Screening covered complete examples and reformatted messages, benchmark continuations and reference answers. A subsequent check against the official MT-Bench file found nine shared ten-word runs in the calibration panel. We replaced seven small and two large chat examples, preserving sampling strata. The repeated check found no matches.')
    b.para('The change affected 24 long-draw 135M Instruct trials. We marked all 24 as superseded and repeated the affected comparisons before selection. The initial 8,192-token prefixes at 1.7B were unchanged. Screening reduces exact and near overlap. It cannot rule out paraphrase or semantic overlap.')
    b.note('The public split manifests report inputs and hashes. The local source text, model replies and judge rationales stay private. The development table preserves excluded records and identifies the valid replacements.')

def tasks(b):
    b.start('Design    /    Tasks','From common prefixes to generated replies')
    groups=result('task-preflight')['tasks']
    data={}
    for suffix,panel in groups.items():
        by={}
        for name,task in panel.items():
            bucket=name if not name.startswith('bbh:') else 'bbh'
            by[bucket]=by.get(bucket,0)+task['prompts']
            assert task['truncated_prompts']==0 and task.get('truncated_pairs',0)==0
        data[suffix]=by
    b.para('We followed the pinned SmolLM2 evaluation lists and ported inference to ROCm. A second implementation checked the rendered prompts, tokenized choices and scorer behavior against LightEval before any benchmark predictions. The preflight compared 176 prompts, 236 tokenized pairs and 1,100 synthetic scoring cases. No prompt or continuation was truncated on the full core panel.')
    def count(k,t):
        x=data[k].get(t)
        return '—' if x is None else f'{x:,}'
    labels=[('hellaswag','HellaSwag'),('arc:easy','ARC Easy'),('arc:challenge','ARC Challenge'),
        ('piqa','PIQA'),('mmlu_pro','MMLU-Pro'),('commonsense_qa','CommonsenseQA'),('winogrande','Winogrande'),
        ('openbook_qa','OpenBookQA'),('trivia_qa','TriviaQA'),('gsm8k','GSM8K'),('ifeval','IFEval'),('bbh','BBH, 27 subtasks')]
    assert set(dict(labels))==set.union(*(set(x) for x in data.values()))
    gen=dict(trivia_qa='Normalized match',gsm8k='Extracted number',ifeval='Four compliance scores',bbh='Trimmed exact match')
    rows=[[label,count('Base',k),count('-Instruct',k),str(dict(gsm8k=5,bbh=3).get(k,0)),gen.get(k,'Choice likelihood')] for k,label in labels]
    rows.append(['Total',*[f"{sum(data[k].values()):,}" for k in ('Base','-Instruct')],'',''])
    b.table(['Task','Base','Instruct','Shots','Scoring'],rows,[143,69,75,56,163],accent=(len(rows)-1,),height=15.8)
    b.note('A dash marks a task outside the corresponding suite. We divide choice log likelihood by character count, excluding one leading space when present. We average the two ARC scores and the 27 BBH scores within each group. Each resulting task group has equal weight in the core mean.')
    b.para('The core context cap is 2,048. GSM8K has 256 new tokens, TriviaQA 20, IFEval 1,280 and BBH the remaining context. For Base we cut at the first new question marker. For chat we use the native generation prefix and end token. For IFEval we report strict and loose checks separately at instruction and prompt level and average the four measures for the core score.')
    b.head('Additional tests of dialogue')
    d=result('extra-clean')
    b.para(f"MT-Bench has {d['mt_count']} conversations. Each model sees its own first answer on turn two. A local Qwen2.5-7B-Instruct judge compares anonymized replies in both orders, with the official references for math, coding and reasoning. We keep this paired local comparison separate from published numerical scores. We also evaluate {d['rewrite_count']:,} OpenRewrite-Eval items by micro ROUGE-L and inspect a fixed blinded subset for omissions and unsupported statements.")
    b.para(f"The {d['behavior_count']} behavior checks vary correction, retention, structured output, format and stopping over short and long histories. Greedy generation is the reference. A fixed tenth of the supplementary cases also uses nucleus sampling with p = 0.9 and temperature 0.7 on two seeds.")

def selection(b):
    b.start('Design    /    Estimation','Choosing a fit and measuring uncertainty')
    b.para('The goals of next-token prediction and instruction following can diverge. We made a separate choice for each model size, variant and rate, using only development evidence. For Base we minimize the mean of three domain negative log likelihoods. For Instruct we maximize the average exact success rate over formatting, rewriting and multi-turn memory. Each family has 32 generated cases and each case permits 96 new tokens.')
    b.head('What qualifies as a close result')
    b.para('A candidate is in the leading group if its disadvantage relative to the primary leader is at most one paired bootstrap standard error of their difference. Among these candidates, Instruct first prefers lower assistant-content NLL. Both variants then prefer higher true next-token accuracy, higher BF16 agreement, lower packed decode latency and fewer bytes. A lexical identifier resolves an exact tie. Latency uses batch one and a 512-token input.')
    b.para('We advance the primary leader, the choice under this rule and the Instruct NLL leader when different. Each carries its own matched NVFP4 control. We also carry the strongest NVFP4. Prose-only Instruct fits remain diagnostic. The released Instruct weights must have a dialogue calibration component. All transferred configurations are fitted again on the target checkpoint.')
    b.para('We average like-for-like calibration draws before the final choice. The three seeds at 135M are 1729, 3253 and 5051. The large models use the first two. We fix 1729 for release at every rate. Draw-to-draw variation is reported separately from evaluation sampling error. With two or three fits we cannot estimate the tail risk of an unusually bad calibration sample.')
    b.head('Token statistics')
    b.formula('NLL = −sum log p(observed token | prefix) / N      PPL = exp(NLL)')
    b.para('We take the FP32 log-softmax and sum in FP64. Lowest token ID breaks equal maxima. Agreement counts the top choice matching the BF16 teacher on the same prefix. Accuracy counts the top choice matching the actual next token. A model can disagree with BF16 and be correct. In chat, we condition on all prior reference replies. We score first response tokens and end markers separately.')
    b.head('Paired comparisons')
    b.para('We resample the same documents, conversations or task items across methods, preserving source and task strata. Both turns of a conversation stay together. For each of 20,000 draws we recompute pooled ratios and group averages. The 2.5th and 97.5th percentiles give the interval. Perplexity changes are relative percentages. Agreement and accuracy differences are percentage points.')
    b.para('Intervals describe the evaluated sample under the fixed fits and protocol. They omit uncertainty from searching among methods. Development comparisons are exploratory. Failure to resolve a difference does not establish practical equivalence.')

if __name__=='__main__':
    b=Book('.local/paper-draft/design.pdf',True)
    split(b)
    tasks(b)
    selection(b)
    b.finish()
