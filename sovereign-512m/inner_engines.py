"""Private deterministic dispatch. No model-authored arguments, network, or execution authority."""
import re,unicodedata
from decimal import Decimal,localcontext
from finance_math import calculate
from finance_question import answer as finance_answer
from local_reference import words
N=r'(\d{1,12}(?:\.\d{1,8})?)'
BUY=[
 (rf'(?:if )?i bought (?:an? asset |a stock |it )?for (\$?){N} and sold (?:it )?for (\$?){N}[,.]? (?:how do i calculate |what is |what was |what\x27s )(?:my |the )?(?:profit|loss|return)(?: before fees)?[?.]?',False),
 (rf'(?:si )?compré (?:un activo )?por (\$?){N} y (?:lo )?vendí por (\$?){N}[,.]? ¿?(?:cuál es |cuánto es |cuánto gané)(?:mi |la )?(?:ganancia|pérdida|rendimiento)?(?: antes de comisiones)?[?.]?',True),
]
CONCEPTS=[
 (r'(?:explain (?:the difference between )?|what(?: is| are|\x27s) |difference between )(?:revenue, profit, and cash flow|revenue, profit and cash flow|revenue and profit|revenue versus profit|revenue vs profit)[?.]?', 'Revenue is income from sales. Profit is revenue minus expenses. Cash flow measures cash actually entering and leaving a business. Profit and cash flow can differ.','financial statements'),
 (r'(?:why is a verified quote different from a settled payment in senda|does a quote mean (?:i sent money|my payment settled)|is a quote proof of payment)[?.]?', 'A quote describes expected transaction terms. It does not prove that a payment settled. Check the authorized transaction receipt and confirmation status.','SENDA settlement'),
 (r'(?:what is net present value|explain (?:net present value|npv))[?.]?', 'Net present value discounts future cash flows to their present value, including the initial investment. A positive NPV under stated assumptions means discounted inflows exceed discounted outflows.','NPV'),
 (r'¿?(?:qué es|explica) (?:el )?valor presente neto[?.]?', 'El valor presente neto descuenta los flujos de efectivo a su valor actual, incluyendo la inversión inicial. Depende de los flujos previstos y la tasa de descuento.','VPN'),
]
def answer(question,index,runtime,history=None):
 if not isinstance(question,str) or not 0<len(question.encode())<=1024:raise ValueError('Enter a bounded question.')
 q=' '.join(unicodedata.normalize('NFC',question).casefold().split())
 for pat,es in BUY:
  m=re.fullmatch(pat,q)
  if not m:continue
  u,a,v,b=m.groups()
  if u!=v or Decimal(a)<=0:return {'status':'clarification_required','answer':'Please specify matching units and a positive purchase cost.','verified':False,'network_used':False}
  result=calculate('pnl_before_fees',{'purchase':a,'sale':b})
  with localcontext() as ctx:
   ctx.prec=36;pct=(Decimal(b)-Decimal(a))/Decimal(a)*100
   pct_text=format(pct.quantize(Decimal('.000001')).normalize(),'f')
  amount=format(Decimal(result['value']).normalize(),'f')
  reply=(f'Resultado antes de comisiones: {u}{amount}. Rendimiento: {pct_text}%.' if es else f'Your profit or loss before fees is {u}{amount}. Your percentage return is {pct_text}%.')
  return {'status':'calculated','answer':reply,'verified':True,'network_used':False,'evidence':{'formula':'sale − purchase; (sale − purchase) / purchase × 100','inputs':{'purchase':a,'sale':b,'unit':u or 'unspecified'},'profit':amount,'return_percent_rounded_to_6_places':pct_text,'scope':'arithmetic of supplied figures, not verified market data'}}
 result=finance_answer(question)
 if result['status']=='calculated':
  return {'status':'calculated','answer':f"{result['operation'].replace('_',' ').capitalize()}: {result['display_value']}.",'verified':True,'network_used':False,'evidence':result}
 for pat,response,topic in CONCEPTS:
  if re.fullmatch(pat,q):return {'status':'reference_answer','answer':response,'verified':False,'network_used':False,'evidence':{'topic':topic,'source':'reviewable local authored explanation; no live verification'}}
 # Explicitly never answer current data with stale references or model guess.
 if re.search(r'\b(today|current|currently|latest|right now|live|hoy|ahora|actualizado|en vivo)\b',q) and re.search(r'\b(price|quote|rate|balance|market|stock|bitcoin|eth|btc|precio|cotización|saldo|mercado)\b',q):
  return {'status':'source_required','answer':'I do not have a verified current value. Provide a dated quote or authorize a public source in World research.','verified':False,'network_used':False}
 if re.search(r'\d',q) and re.search(r'\b(profit|return|loss|margin|interest|calculate|ganancia|pérdida|calcula|rendimiento)\b',q):
  return {'status':'clarification_required','answer':'Please specify the financial calculation, exact figures, matching units, fees and periods where relevant. I will not guess.','verified':False,'network_used':False}
 # Avoid automatically claiming a semantically unrelated retrieved paragraph is an answer.
 hits=index.search(question)['matches']
 if hits:
  first=hits[0];topic=set(words(first['topic']));query=set(words(question))
  if topic and topic<=query and len(topic)>=2 and first['relevance']>=10:
   return {'status':'reference_excerpt','answer':first['excerpt'],'verified':False,'network_used':False,'evidence':first}
 native=runtime.chat(question,history,80) if history else runtime.dispatch('language',{'question':question,'max_tokens':80})['result']
 return {'status':'native_draft','answer':native['answer'],'verified':False,'network_used':False,'warning':'Unverified research model draft; it can be incorrect.'}
