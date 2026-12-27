// Fixed-point inputs and rational intermediates, rounded once at display time.
const scale=1000000n;
function units(s){const [a,b='']=s.split('.');return BigInt(a)*scale+BigInt(b.padEnd(6,'0'))}
function fmt(n,d){
 if(d<=0n)throw Error('The denominator must be positive.');
 const r=((n<0n?-n:n)*scale+d/2n)/d;
 return (n<0n&&r?'-':'')+(r/scale)+('.'+String(r%scale).padStart(6,'0')).replace(/\.?0+$/,'')
}
export function route(task,rules){
 const s=task.toLowerCase().trim().replace(/\s+/g,' ').replace(/^(?:calculate|what is|compute) |\b(?:is|are|and|what is) |[.?,:](?= |$)|\$(?=[0-9])/g,'').replace(/ +/g,' ').trim();
 for(const [operation,pattern,keys] of rules){
  const m=s.match(new RegExp('^'+pattern.replaceAll('@','([0-9]{1,12}(?:[.][0-9]{1,6})?)')+'$'));
  if(!m)continue;
  const inputs=Object.fromEntries(keys.map((k,i)=>[k,m[i+1]])),a=units(m[1]),b=units(m.at(-1));
  let answer,formula;
  switch(operation){
   case 'gross_margin':answer=fmt((a-b)*100n,a)+'%';formula='(revenue − cost) / revenue';break;
   case 'equity':answer=fmt(a-b,scale);formula='assets − liabilities';break;
   case 'pnl_before_fees':answer=fmt(b-a,scale);formula='sale − purchase';break;
   case 'loan_to_value':answer=fmt(a*100n,b)+'%';formula='loan / collateral';break;
   case 'spread_bps':
    if(!a||b<a)throw Error('Use a positive bid and an ask at or above the bid.');
    answer=fmt((b-a)*20000n,a+b)+' bps';formula='(ask − bid) / midpoint × 10,000';break;
   case 'arithmetic':formula=s;answer=({'+':()=>fmt(a+b,scale),'-':()=>fmt(a-b,scale),'*':()=>fmt(a*b,scale*scale),'/':()=>fmt(a,b)})[inputs.op]();break;
   default:throw Error('Unsupported calculation')
  }
  return {operation,inputs,formula,answer}
 }
 return null
}
