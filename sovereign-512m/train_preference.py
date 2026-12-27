"""CPU preference-aware alignment with intent mismatch negatives and multi-turn SFT.
Not full DPO; length-normalized contrastive margin plus supervised and language loss.
"""
import json,random,time,math
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from auro_foundry.generation import load_model
from auro_foundry.training import _sha256_file
from chat_sft import example,batches,SYSTEM
ROOT=Path(__file__).resolve().parent
MULTI=[
 ('I am starting a small business.','I can help you think through your business. What are you working on?','It is a bookkeeping app.','Let us begin with your users, the records they need, and the workflows they perform. Then we can define the first useful features.'),
 ('I am nervous about investing.','That is understandable. It is okay to take your time and learn first.','Where do I start?','Start with basic concepts, the costs and risks, and practice with hypothetical scenarios. You do not need to rush into a trade.'),
 ('I need to understand the cash flow statement.','It describes cash moving into and out of a business.','What about profit?','Profit measures revenue minus expenses. It differs from the movement of cash, so you should examine both.'),
 ('I have two quotes from different providers.','We can compare their terms, fees, timing and source.','Which one should I use?','Share the two quotes and their timestamps. I can compare the stated terms without assuming either one is still valid.'),
 ('Hola, quiero aprender sobre finanzas.','¡Claro! Podemos estudiar los conceptos poco a poco.','¿Qué debo aprender primero?','Empieza con ingresos, gastos, ahorro, riesgo y el valor del dinero en el tiempo.'),
 ('My Python program fails.','Let us isolate the error. Do you have a traceback?','Not yet.','Try running the program from your terminal to capture the error message. Then share the relevant traceback and a small example.'),
 ('Can we work on this together?','Yes. Tell me what you are trying to accomplish.','I want to build an app.','Great. Who will use it, and what should they be able to do first?'),
 ('I have a private report.','You can choose what to share or store locally.','Does everyone see it?','No. Use a local private store and keep access limited. Sharing or external research requires your permission.'),
 ('¿Me puedes ayudar con un problema?','Por supuesto. Cuéntame qué sucede.','No entiendo los costos.','Podemos revisarlos juntos. Dime qué costos tienes y de qué periodo son.'),
 ('I am reading about economics.','I can help explain the ideas.','Could you explain it like a beginner?','Of course. Tell me the specific concept and I will use a simple example.'),
]
def multi_ex(t,row,length):
 q,a,q2,a2=row
 p=[t.bos_id,t.control_id('<system>'),*t.encode(SYSTEM),t.control_id('<user>'),*t.encode(q),t.control_id('<assistant>'),*t.encode(a),t.eos_id,t.control_id('<user>'),*t.encode(q2),t.control_id('<assistant>')]
 answer=[*t.encode(a2),t.eos_id];x=p+answer[:-1];y=[-100]*(len(p)-1)+answer
 return x+[t.pad_id]*(length-len(x)),y+[-100]*(length-len(y))
def main():
 torch.set_num_threads(3);torch.manual_seed(713);rng=random.Random(713)
 parent=ROOT/'runs/quality-language-v4/final.pt';m,t,meta,_=load_model(parent,'cpu')
 rows=[json.loads(l) for l in (ROOT/'data/quality-teacher-v4.jsonl').read_text().splitlines() if json.loads(l)['split']=='train'];length=m.config.max_seq_len
 multi=[multi_ex(t,r,length) for r in MULTI]
 pfile=ROOT/'data/quality-multiturn-v5.json';pfile.write_text(json.dumps(MULTI,ensure_ascii=False,indent=2))
 opt=torch.optim.AdamW(m.parameters(),lr=.00013,betas=(.9,.95),weight_decay=.01);lang=np.memmap(ROOT/'data/replay/dataset/train.bin',dtype='<u4',mode='r');history=[];cnt=0;start=time.monotonic()
 def loss(ex):
  x,y=batches(ex,list(range(len(ex))),'cpu');end=int(y.ne(-100).nonzero()[:,1].max())+1
  return m(x[:,:end],y[:,:end],loss_only=True).loss
 for i in range(48):
  m.train();opt.zero_grad(set_to_none=True);pos=[];neg=[]
  for row in rng.sample(rows,3):
   wrong=rng.choice([x for x in rows if x['assistant']!=row['assistant']])
   pos.append(example(t,row,length));neg.append(example(t,{**row,'assistant':wrong['assistant']},length))
  good=loss(pos);bad=loss(neg)
  # Encourage correct response vs same prompt with mismatched intent, preserving CE.
  preference=F.softplus(0.6+good-bad);((.50*good)+(.20*preference)).backward()
  ml=loss(rng.sample(multi,2));(.15*ml).backward()
  off=rng.randrange(len(lang)-65);z=torch.from_numpy(np.array(lang[off:off+65],dtype=np.int64))[None,:];ll=m(z[:,:-1],z[:,1:],loss_only=True).loss;(.15*ll).backward()
  norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);assert torch.isfinite(norm)
  opt.step();cnt+=sum(sum(v!=-100 for v in x[1]) for x in pos)+64
  if i==0 or (i+1)%12==0:
   r=dict(step=i+1,positive_nll=float(good.detach()),negative_nll=float(bad.detach()),contrast_loss=float(preference.detach()),multi_turn_nll=float(ml.detach()),language_nll=float(ll.detach()));history.append(r);print(json.dumps(r),flush=True)
 out=ROOT/'runs/preference-language-v5';out.mkdir(exist_ok=True);ck=out/'final.pt';cfg=m.config.to_dict();cfg['model_id']='AURO-Language-6.7M-Preference-v5'
 ev=dict(parent_checkpoint_sha256=_sha256_file(parent),tokenizer_sha256=t.digest(),teacher_sha256=_sha256_file(ROOT/'data/quality-teacher-v4.jsonl'),multi_turn_sha256=_sha256_file(pfile),language_replay_sha256=_sha256_file(ROOT/'data/replay/dataset/train.bin'))
 torch.save(dict(schema='auro.preference.v5',model=m.state_dict(),model_config=cfg,tokenizer_path='tokenizer.json',step=48,tokens_seen=cnt,evidence=ev,optimizer=opt.state_dict(),rng_state=torch.get_rng_state(),python_rng_state=rng.getstate()),ck);t.save(out/'tokenizer.json');ck.with_suffix('.pt.sha256').write_text(_sha256_file(ck)+'\n')
 r=dict(schema='auro.preference.receipt.v5',**ev,parameters=meta['parameters'],checkpoint_sha256=_sha256_file(ck),optimizer_updates=48,positive_teacher_and_replay_target_positions=cnt,history=history,multi_turn_dialogues=len(MULTI),duration_seconds=time.monotonic()-start,limitations='Original handcrafted teacher corpus, contrastive intent negatives and 10 multi-turn examples. Not DPO or broad conversational certification.')
 (out/'training-receipt.json').write_text(json.dumps(r,indent=2));print('FINAL',json.dumps(r),flush=True)
if __name__=='__main__':main()
