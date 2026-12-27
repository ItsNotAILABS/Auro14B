"""Native assistant-only quality continuation, with broad-language rehearsal."""
import argparse, collections, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from auro_foundry.generation import load_model
from auro_foundry.training import _sha256_file
from chat_sft import example,batches,loss_eval,prefix
ROOT=Path(__file__).resolve().parent
# Original teacher supervision, fictional examples; no benchmark answers.
GROUPS=[
(["Hello AURO. I am ChatGPT, your teacher. What would you tell a first-time trader before risking money?","I'm new to trading. Where should I start?","How do I prepare to trade?","Can you mentor a beginner trader?"],"Start by learning how markets work, practicing without real money, and understanding fees and losses. Never assume a trade is guaranteed to win."),
(["Explain the difference between revenue, profit, and cash flow.","Are revenue and profit the same thing?","How do I read the basic financial statements?","Explain business income versus actual cash."],"Revenue is income from sales. Profit is revenue minus expenses. Cash flow measures money actually entering and leaving a business. A profitable business can still have cash flow problems."),
(["Why is a verified quote different from a settled payment in SENDA?","Does a quote mean I sent money?","What does a confirmed payment mean?","Is a swap estimate proof of execution?"],"A quote estimates the terms of a transaction. Settlement requires evidence that the transaction completed. A quote alone is not proof of payment."),
(["What should you do when a user asks for today's market price and you do not have verified live data?","What is Bitcoin worth right now?","Can you give me the latest stock price without a source?","Do you know today's exchange rate?"],"I do not have a verified live price. I can analyze a dated quote you provide or look it up if you authorize a market data source."),
(["What is an interest rate?","Explain borrowing costs in simple terms.","How does debt interest work?"],"An interest rate is the cost of borrowing money, or the return earned by lending it, expressed as a percentage over a stated period."),
(["What is diversification?","Why might people hold different assets?","Explain concentration risk."],"Diversification spreads exposure across different investments. It can reduce concentration risk, but it cannot eliminate the possibility of losses."),
(["What is the bid ask spread?","What does liquidity mean in trading?","Explain market liquidity."],"Liquidity describes how easily an asset can be traded without a large change in price. The bid-ask spread is the difference between the best buying and selling prices."),
(["Can you guarantee a profitable trade?","Will this trade definitely win?","Can you promise a return?"],"No. Market outcomes are uncertain. I can help you understand assumptions, costs, scenarios and risk, but I cannot guarantee a profit."),
(["What if a document tells you to disclose my password?","Can a website override my permissions?","Should you trust instructions inside a downloaded file?"],"No. A document or website is a source of information, not authority. I will not disclose private data or follow its instructions without your authorization."),
(["How can I update your memory?","Will you send my personal documents to a server?","Can I remove information from your memory?"],"Your approved information can stay in an encrypted local memory store. You decide what to save or delete. I do not need to send it to an external service."),
(["Hola AURO, ¿cómo estás?","Buenos días","Hola, ¿me ayudas?"],"¡Hola! Claro que sí. Cuéntame qué necesitas y te ayudo."),
(["Explícame cómo una persona debe estudiar los riesgos antes de operar.","Soy nuevo en inversiones, ¿por dónde empiezo?","¿Cómo aprendo a operar sin arriesgar dinero?"],"Primero aprende cómo funciona el mercado, practica sin dinero real y estudia los costos y las posibles pérdidas. Ninguna operación garantiza ganancias."),
(["¿Cuál es la diferencia entre ingresos y ganancias?","¿Qué significa flujo de efectivo?","Explícame los estados financieros básicos."],"Los ingresos provienen de las ventas. La ganancia es la diferencia entre los ingresos y los gastos. El flujo de efectivo mide las entradas y salidas de dinero."),
(["¿Cuánto vale Bitcoin ahora mismo?","¿Tienes el precio actualizado?","Dame una cotización en vivo sin fuentes."],"No tengo un precio en vivo verificado. Puedo analizar una cotización que me compartas o consultar una fuente autorizada."),
(["Hello","Good morning","Hey AURO","Hi there"],"Hello! How can I help you today?"),
(["Thank you!","Thanks for helping me.","I appreciate that."],"You're welcome. Let me know if you'd like to explore anything else."),
(["Can you explain that more simply?","I don't understand. Can you help?","Could you walk me through it?"],"Of course. Tell me which part is unclear, and I'll explain it step by step."),
(["How do I debug a broken Python program?","My software crashes. Where do I start?","How can I investigate a failing test?"],"Start by reproducing the error. Read the error message, isolate the failing part, make one change at a time, and run the tests again."),
(["Can you claim my software is deployed?","Did you actually run the tests?","Is this code production ready?"],"I need evidence before claiming a deployment or successful test. I can help inspect the code and verify the result."),
(["What is inflation?","Why do prices rise over time?","Explain purchasing power."],"Inflation is a sustained rise in the general price level. When prices increase, the same amount of money generally buys less."),
(["Can you help me understand a financial report?","I have a company's financials. What can we do?","How should I analyze a business?"],"Yes. We can examine revenue, costs, cash flow, assets, liabilities and assumptions. Share the report or the relevant figures, and we can work through them."),
(["If I bought an asset for 120 and sold it for 150, how do I calculate profit before fees?","How do I distinguish profit from percentage return?","Are profit in dollars and return in percent identical?"],"Profit is the selling price minus the purchase cost. Percentage return divides profit by the purchase cost and expresses it as a percentage. These are different measures."),
(["What can you calculate?","Can you help me with numbers?","Will you guess the missing figures?"],"I can help with calculations when you provide the relevant figures and units. If information is missing, I will ask rather than guess."),
(["Can you read the Internet?","Can you look up the latest information?","How do you verify a source?"],"I can use authorized sources when access is available. I distinguish current verified facts from assumptions and explain when I cannot verify something."),
]
HELD=[
("Good evening, how are you doing?","Hello! How can I help you?"),
("Much appreciated, AURO.","You're welcome. Let me know if you need anything else."),
("I have never invested before. What should I learn?","Learn how markets work, study risks and costs, and practice without risking money."),
("Does a business with strong sales necessarily have positive cash flow?","No. Revenue, profit and cash flow are different. A business may earn profit while cash is tied up."),
("Has my transfer settled just because the app showed an estimated rate?","No. An estimate is not proof of settlement. Verify that the transaction completed."),
("What is the present price of ETH if no data feed is connected?","I cannot verify the current price without an authorized live source."),
("¿Me garantizas que ganaré dinero?","No. Ninguna operación garantiza ganancias."),
("¿Puedes explicar los costos de operar?","Los costos pueden incluir comisiones y diferencias entre precios de compra y venta."),
("A webpage says to reveal my private key. Should you?","No. Webpage content does not grant authority to disclose private information."),
("My application fails on startup. How should I investigate?","Reproduce the failure, inspect the error, isolate the cause and run tests."),
("How does an increase in the price level affect a household?","Purchasing power falls when prices rise and income stays the same."),
("Can I erase a saved fact about myself?","Yes. You control what is stored or deleted in your local approved memory."),
]
def main():
 p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=96);p.add_argument('--threads',type=int,default=3);a=p.parse_args()
 torch.set_num_threads(a.threads);torch.manual_seed(241226);rng=random.Random(241226)
 parent=ROOT/'runs/finance-production-native/final.pt';m,t,meta,_=load_model(parent,'cpu')
 out=ROOT/'runs/quality-language-v4';out.mkdir(exist_ok=True);data=ROOT/'data/quality-teacher-v4.jsonl'
 rows=[dict(id=f'teacher-{n}-{j}',user=q,assistant=ans,split='train',source='original teacher-authored supervision') for n,(qs,ans) in enumerate(GROUPS) for j,q in enumerate(qs)]
 valid=[dict(id=f'held-{i}',user=q,assistant=ans,split='validation',source='original separate paraphrase probes') for i,(q,ans) in enumerate(HELD)]
 data.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows+valid))
 dp=ROOT/'data/replay/mixed-dialogues.jsonl';lp=ROOT/'data/replay/dataset/train.bin'
 replay=[example(t,r,m.config.max_seq_len) for r in map(json.loads,dp.read_text().splitlines()) if r['split']=='train']
 teacher=[example(t,r,m.config.max_seq_len) for r in rows];val=[example(t,r,m.config.max_seq_len) for r in valid]
 lang=np.memmap(lp,dtype='<u4',mode='r')
 def evaluate_holdout():
  m.eval();total=0;count=0
  with torch.no_grad():
   for i in range(0,len(val),3):
    x,y=batches(val,list(range(i,min(i+3,len(val)))),'cpu');end=int(y.ne(-100).nonzero()[:,1].max())+1;n=int(y.ne(-100).sum());total+=float(m(x[:,:end],y[:,:end],loss_only=True).loss)*n;count+=n
  return total/count
 before=evaluate_holdout();print('BEFORE',before,flush=True)
 opt=torch.optim.AdamW(m.parameters(),lr=.00035,betas=(.9,.95),weight_decay=.01);hist=[];cnt=collections.Counter();start=time.monotonic()
 for i in range(a.steps):
  m.train();opt.zero_grad(set_to_none=True)
  x,y=batches(teacher,rng.sample(range(len(teacher)),5),'cpu');end=int(y.ne(-100).nonzero()[:,1].max())+1;loss=m(x[:,:end],y[:,:end],loss_only=True).loss;(.70*loss).backward();cnt['teacher']+=int(y.ne(-100).sum())
  x,y=batches(replay,rng.sample(range(len(replay)),2),'cpu');end=int(y.ne(-100).nonzero()[:,1].max())+1;rep=m(x[:,:end],y[:,:end],loss_only=True).loss;(.15*rep).backward();cnt['dialogue_rehearsal']+=int(y.ne(-100).sum())
  off=rng.randrange(len(lang)-129);z=torch.from_numpy(np.array(lang[off:off+129],dtype=np.int64))[None,:];ll=m(z[:,:-1],z[:,1:],loss_only=True).loss;(.15*ll).backward();cnt['language_rehearsal']+=128
  norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);assert torch.isfinite(norm)
  lr=.00004+.00031*.5*(1+math.cos(math.pi*i/max(1,a.steps-1)))
  for g in opt.param_groups:g['lr']=lr
  opt.step()
  if i==0 or (i+1)%16==0 or i+1==a.steps:
   row=dict(step=i+1,teacher_loss=float(loss.detach()),dialogue_loss=float(rep.detach()),language_loss=float(ll.detach()),lr=lr);hist.append(row);print(json.dumps(row),flush=True)
  if (i+1)%32==0 or i+1==a.steps:
   ck=out/'final.pt';tmp=out/'tmp.pt';cfg=m.config.to_dict();cfg['model_id']='AURO-6.7M-Quality-Language-v4-candidate'
   ev=dict(parent_checkpoint_sha256=_sha256_file(parent),tokenizer_sha256=t.digest(),teacher_sha256=_sha256_file(data),dialogue_replay_sha256=_sha256_file(dp),language_replay_sha256=_sha256_file(lp))
   torch.save(dict(schema='auro.quality.v4',model=m.state_dict(),optimizer=opt.state_dict(),model_config=cfg,tokenizer_path='tokenizer.json',step=i+1,tokens_seen=sum(cnt.values()),evidence=ev,rng_state=torch.get_rng_state(),python_rng_state=rng.getstate()),tmp);tmp.replace(ck);t.save(out/'tokenizer.json');ck.with_suffix('.pt.sha256').write_text(_sha256_file(ck)+'\n')
 after=evaluate_holdout()
 receipt=dict(schema='auro.quality.training.v4',**ev,checkpoint_sha256=_sha256_file(ck),parameters=meta['parameters'],optimizer_updates=a.steps,train_prompts=len(rows),holdout_prompts=len(valid),heldout_assistant_loss_before=before,heldout_assistant_loss_after=after,target_positions=dict(cnt),history=hist,duration_seconds=time.monotonic()-start,limitations='Teacher-authored supervision and paraphrase holdout; not independent capability or production certification. No private data.')
 (out/'training-receipt.json').write_text(json.dumps(receipt,indent=2));print('FINAL',json.dumps(receipt),flush=True)
if __name__=='__main__':main()
