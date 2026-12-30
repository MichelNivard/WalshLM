"""Exercise the same one-token update the deployment task runner sends to both runtimes."""
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from evaluation.inference import generate
from runtime.latency import TorchSession

class CachedSession(unittest.TestCase):
    def test_single_stream(self):
        session=TorchSession.__new__(TorchSession)
        session.device='cpu'
        session.past=None
        session.torch=torch
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(130)
            session.engine=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=32,
                intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2)).eval()
        tok=SimpleNamespace(pad_token_id=2,bos_token_id=1,eos_token_id=2,
                            decode=lambda seq,**opts:' '.join(map(str,seq)))
        prompt=[1,4,8,7]
        answer,=generate(session,tok,[dict(input=prompt,budget=6,stops=[])],'cpu',eos=[100],batch_size=1)
        full=list(prompt)
        for _ in range(6):
            expected=session.run(np.array([full]),True,0)
            full.append(int(expected[0]))
        self.assertEqual(full[len(prompt):],answer['ids'])
        self.assertEqual(session.run(np.array(prompt),True,1).shape,(1,len(prompt),32))
        for bad in [np.zeros((1,1,1)),np.array(1),np.array([])]:
            with self.assertRaises(ValueError):session.run(bad)

