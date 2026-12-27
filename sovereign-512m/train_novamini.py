"""Bounded, resumable CPU-only full-parameter continual pretraining + assistant SFT."""
import argparse, hashlib, json, math, os, random, time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from auro_foundry.generation import load_model
from auro_foundry.training import _sha256_file as sha
ROOT=Path(__file__).resolve().parent
SYSTEM="You are AURO, a helpful local assistant. Reply in the user's language. Explain clearly and verify claims. Do not invent access or actions."
LANGS=('en','es','fr','de','it','pt')
SOURCES=['data/replay/dataset/train.bin','data/continual-dialogues.jsonl']+[f'evaluation-data/dataset/eval-language-{l}.bin' for l in LANGS]
def save_json(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False));os.replace(tmp,p)
def examples(t):
    rows=[];seen=set()
    for line in (ROOT/SOURCES[1]).read_text().splitlines():
        r=json.loads(line);assert r['user'] not in seen;seen.add(r['user'])
        prompt=[t.bos_id,t.control_id('<system>'),*t.encode(SYSTEM),t.control_id('<user>'),*t.encode(r['user']),t.control_id('<assistant>')]
        completion=[*t.encode(r['assistant']),t.eos_id];x=prompt+completion[:-1];y=[-100]*(len(prompt)-1)+completion
        rows.append((r,x,y))
    return rows
@torch.no_grad()
def evaluate(m,t,rows):
    m.eval();results={};weighted=Counter();counts=Counter()
    with torch.autocast('cpu',dtype=torch.bfloat16):
        for l in LANGS:
            data=np.memmap(ROOT/f'evaluation-data/dataset/eval-language-{l}.bin',dtype='<u4',mode='r')
            z=torch.from_numpy(np.stack([np.array(data[s:s+49],dtype=np.int64) for s in (0,len(data)//2)]));nll=float(m(z[:,:-1],z[:,1:],loss_only=True).loss)
            r,x,y=next((r,x,y) for r,x,y in rows if r['lang']==l and r['split']=='validation');y=torch.tensor([y]);n=int(y.ne(-100).sum());sft=float(m(torch.tensor([x]),y,loss_only=True).loss)
            results[l]={'language_nll':nll,'language_positions':96,'assistant_nll':sft,'assistant_positions':n}
            weighted['language']+=96*nll;counts['language']+=96;weighted['assistant']+=n*sft;counts['assistant']+=n
    return {'by_language':results,**{k+'_nll':weighted[k]/counts[k] for k in counts},'positions':dict(counts),'limits':'Six held-out language streams, two 48-token windows each; six held-out authored assistant targets, not an intelligence benchmark.'}
def main():
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=ROOT/'runs/cpu-growth-25m/final.pt');p.add_argument('--out',type=Path,default=ROOT/'runs/novamini-recovery-v1');p.add_argument('--pretrain',type=int,default=6);p.add_argument('--align',type=int,default=6);p.add_argument('--seq',type=int,default=48);p.add_argument('--batch',type=int,default=1);p.add_argument('--threads',type=int,default=6);p.add_argument('--lr',type=float,default=.002);p.add_argument('--resume',action='store_true');p.add_argument('--checkpoint-every',type=int,default=6);p.add_argument('--max-seconds',type=float,default=0);p.add_argument('--skip-eval',action='store_true');a=p.parse_args()
    if not (0<=a.pretrain and 0<=a.align and a.pretrain+a.align>0 and 8<=a.seq<=256 and 1<=a.batch<=4 and 1<=a.threads<=32 and a.checkpoint_every>0 and 0<a.lr<=.02 and a.max_seconds>=0):p.error('invalid bounded schedule')
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);random.seed(20261226);torch.manual_seed(20261226);a.out.mkdir(parents=True,exist_ok=True);ck=a.out/'final.pt'
    if ck.exists()!=a.resume:raise ValueError('Existing output requires --resume; missing output cannot resume')
    parent_hash=sha(a.parent);source=ck if a.resume else a.parent;m,t,meta,_=load_model(source,'cpu');assert meta['parameters']==25960960 and t.vocab_size==1536
    lineage={'parent_checkpoint_sha256':parent_hash,'tokenizer_sha256':t.digest(),'sources':{s:sha(ROOT/s) for s in SOURCES}};rows=examples(t);train=[r for r in rows if r[0]['split']=='train'];assert len(train)==len(LANGS);data=np.memmap(ROOT/SOURCES[0],dtype='<u4',mode='r');opt=torch.optim.Adafactor(m.parameters(),lr=a.lr,weight_decay=0.,foreach=False);history=[];base_tokens=meta['tokens_seen'];base_step=meta['step']
    if a.resume:
        old=torch.load(ck,map_location='cpu',weights_only=True,mmap=True);assert old['evidence']==lineage;history=old['history'];base_tokens=old['base_tokens'];base_step=old['base_step'];opt.load_state_dict(old['optimizer']);random.setstate(old['python_rng']);torch.set_rng_state(old['torch_rng']);del old
        for group in opt.param_groups:group['lr']=a.lr
    assert len(history)<a.pretrain+a.align
    if not a.skip_eval:
        before=evaluate(m,t,rows);save_json(a.out/f'baseline-{len(history)}.json',before);print('BASELINE',json.dumps(before),flush=True)
    def save():
        cfg=m.config.to_dict();cfg['model_id']='NOVA-MINI-25M-Recovery-v1';state={k:v.detach().to(torch.float16) for k,v in m.state_dict().items() if k!='lm_head.weight'};state['lm_head.weight']=state['token_embedding.weight'];tmp=ck.with_suffix('.tmp')
        torch.save({'schema':'auro.novamini.recovery.v1','model':state,'model_config':cfg,'tokenizer_path':'tokenizer.json','step':base_step+len(history),'tokens_seen':base_tokens+sum(r['target_positions'] for r in history),'base_step':base_step,'base_tokens':base_tokens,'evidence':lineage,'history':history,'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state(),'python_rng':random.getstate(),'weight_format':'float16'},tmp);os.replace(tmp,ck);del state;t.save(a.out/'tokenizer.json');digest=sha(ck);ck.with_suffix('.pt.sha256').write_text(digest+'\n');save_json(a.out/'training-receipt.json',{'schema':'auro.novamini.recovery.receipt.v1','parameters':meta['parameters'],'checkpoint_sha256':digest,**lineage,'optimizer':'Adafactor full-parameter FP32 master/BF16 compute','updates':len(history),'target_positions':sum(r['target_positions'] for r in history),'history':history,'checkpoint_rounding':'FP16 weights, optimizer/RNG preserved; resume not bit-exact.'});print('SAVED',len(history),digest,flush=True)
    start=time.monotonic()
    for i in range(len(history),a.pretrain+a.align):
        tick=time.monotonic();stage='language' if i<a.pretrain else 'instruction';m.train();opt.zero_grad(set_to_none=True)
        if stage=='language':
            starts=[random.randrange(len(data)-a.seq-1) for _ in range(a.batch)];z=torch.tensor(np.stack([np.array(data[s:s+a.seq+1],dtype=np.int64) for s in starts]));x,y=z[:,:-1],z[:,1:];sample=starts
        else:
            r,xx,yy=train[(i-a.pretrain)%len(train)];x,y=torch.tensor([xx]),torch.tensor([yy]);sample=[r['lang']]
        with torch.autocast('cpu',dtype=torch.bfloat16):loss=m(x,y,loss_only=True).loss
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=True);assert bool(torch.isfinite(loss)&torch.isfinite(norm));opt.step();opt.zero_grad(set_to_none=True)
        rec={'step':i+1,'stage':stage,'learning_rate':a.lr,'loss':float(loss),'grad_norm':float(norm),'target_positions':int(y.ne(-100).sum()),'sample':sample,'seconds':time.monotonic()-tick};history.append(rec);print('STEP',json.dumps(rec),flush=True)
        stop=bool(a.max_seconds and time.monotonic()-start>=a.max_seconds)
        if stop or i+1 in (a.pretrain,a.pretrain+a.align) or (i+1)%a.checkpoint_every==0:save()
        if stop:break
    if not a.skip_eval:save_json(a.out/'after-master.json',evaluate(m,t,rows))
if __name__=='__main__':main()
