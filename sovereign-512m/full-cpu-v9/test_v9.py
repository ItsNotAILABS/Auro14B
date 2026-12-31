import unittest,torch as t,json
from full import forward
from pathlib import Path
class Checks(unittest.TestCase):
 def test_groups(self):
  groups={'dev':set(),'train':set()}
  for l in Path('tokens.jsonl').read_text().splitlines():
   r=json.loads(l);groups[r['s']].add(r['h'])
   self.assertTrue(0<=r['mask']<len(r['ids'])-1<=256)
   self.assertTrue(all(0<=i<1536 for i in r['ids']))
  self.assertFalse(groups['dev']&groups['train'])
 def test_heldout(self):
  groups={'dev':set(),'train':set()}
  with open('source.jsonl') as f:
   for line in f:
    s,d,key,*_=json.loads(line)
    groups[s].add(key)
  self.assertFalse(groups['dev']&groups['train'])
 def test_parent(self):
  import full
  ck=full.load(full.base)
  self.assertEqual(sum(w.numel() for k,w in ck['model'].items() if k!='lm_head.weight'),512024064)
 def test_bank(self):
  with open('bank.json') as f:bank=json.load(f)
  self.assertEqual(sum(r['passages'] for r in bank.values()),2200000)
if __name__=='__main__':unittest.main()
