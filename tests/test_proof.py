from unittest import TestCase
from release.proof import verify_record,BACKENDS,KEYS,DATA,read

class Rehearsal(TestCase):
    def test_identical_prompts(self):
        for key in KEYS[-2:]:
            reports=read(DATA/'rehearsal'/(key+'.json'))['versions']
            self.assertEqual(set(reports),set(BACKENDS))
            common={verify_record(key,r,k,r['checksums']) for k,r in reports.items()}
            self.assertEqual(len(common),1)
    def test_bad_evidence(self):
        k=KEYS[-1]
        r=read(DATA/'rehearsal'/(k+'.json'))['versions']['ggml-hip']
        def check():verify_record(k,r,'ggml-hip',r['checksums'])
        check()
        r['buffers']['ROCm0']=167
        with self.assertRaises(ValueError):check()
        r['buffers']['ROCm0']=168
        r['total']['correct']+=1
        with self.assertRaises(ValueError):check()
        r['total']['correct']-=1
        r['generated'].pop()
        with self.assertRaises(ValueError):check()
