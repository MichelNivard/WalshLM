"""Template-checked role masks. All boolean masks refer to token positions before shifting."""
from dataclasses import dataclass
import numpy as np

@dataclass
class Dialogue:
    ids: np.ndarray
    assistant: np.ndarray
    starts: np.ndarray
    ends: np.ndarray

    def weights(self, mode, emphasis=False):
        if mode not in ('uniform','assistant','hybrid'): raise ValueError(mode)
        # Input row t contributes to the prediction of t+1.
        prompt={'uniform':1.,'assistant':0.,'hybrid':.25}[mode]
        values=np.where(self.assistant,1.,prompt)
        if emphasis: values[self.starts | self.ends]=2.
        return np.r_[values[1:],0].astype('f')

def render(tokenizer,messages):
    if not messages or any(m['role'] not in ('system','user','assistant') for m in messages):
        raise ValueError('unsupported roles')
    if any(s in m['content'] for m in messages for s in ('<|im_start|>','<|im_end|>')):
        raise ValueError('embedded delimiter')
    text=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=False)
    enc=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    ids=np.array(enc.input_ids,dtype=np.int64)
    left,right=np.asarray(enc.offset_mapping).T
    if not np.array_equal(ids,tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=False)):
        raise ValueError('tokenization mismatch')
    content,starts,ends=np.zeros((3,len(ids)),bool)
    cursor=0
    for m in messages:
        header='<|im_start|>'+m['role']+'\n'
        start=text.index(header,cursor)+len(header)
        end=start+len(m['content'])
        if text[start:end]!=m['content'] or not text.startswith('<|im_end|>',end):
            raise ValueError('format mismatch')
        cursor=end+len('<|im_end|>')
        if m['role']!='assistant': continue
        selected=(left>=start)&(right<=end)&(right>left)
        crossing=((left<start)&(right>start))|((left<end)&(right>end))
        if crossing.any(): raise ValueError('token straddles role boundary')
        stop=(left==end)&(ids==tokenizer.eos_token_id)
        if stop.sum()!=1: raise ValueError('missing end of turn')
        ends|=stop
        if selected.any(): starts[np.flatnonzero(selected)[0]]=True
        content|=selected
    return Dialogue(ids,content,starts,ends)

def prompt(tokenizer,messages):
    return tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)

def dev_cases():
    # Deterministic disjoint formatting, rewriting and memory development tasks.
    nouns='cobalt timber quartz ink mango olive copper bronze'.split()
    names='Sana Remy Jo Lin'.split()
    for i in range(32):
        noun=nouns[i%8]
        name=names[i//8]
        key=f'{noun}-{120+i}'
        yield 'constraints',i,[dict(role='user',content=f'Write {key} in uppercase inside square brackets. Output only the bracketed text.')],f'[{key.upper()}]'
        yield 'rewrite',i,[dict(role='user',content=f'Rewrite in the active voice. Keep the original words where possible. Return only the rewritten sentence.\nThe {noun} was collected by {name}.')],f'{name} collected the {noun}.'
        yield 'memory',i,[dict(role='user',content=f'My locker tag is {key}. Remember it for later. Reply OK.'),
                           dict(role='assistant',content='OK'),
                           dict(role='user',content=f'{name} has a different locker. What is my tag? Reply with the tag only.')],key
