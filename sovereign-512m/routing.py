"""Only complete, unambiguous input templates may invoke local arithmetic."""
from decimal import Decimal, localcontext, ROUND_HALF_UP
import json,re
from pathlib import Path
from finance_math import calculate

rules=json.loads((Path(__file__).parent/'native-showcase/public/routes.json').read_text())
number=r'([0-9]{1,12}(?:\.[0-9]{1,6})?)'
def route(task):
    s=re.sub(r'\s+',' ',task.lower().strip())
    s=re.sub(r'^(?:calculate|what is|compute) |\b(?:is|are|and|what is) |[.?,:](?= |$)|\$(?=[0-9])','',s)
    s=re.sub(r' +',' ',s).strip()
    for op,pattern,keys in rules:
        match=re.fullmatch(pattern.replace('@',number),s)
        if not match:continue
        v=dict(zip(keys,match.groups()))
        with localcontext() as ctx:
            ctx.prec=48
            if op=='arithmetic':
                a,b=Decimal(v['a']),Decimal(v['b'])
                if v['op']=='/' and b==0:raise ValueError('Division by zero')
                result={'+':lambda:a+b,'-':lambda:a-b,'*':lambda:a*b,'/':lambda:a/b}[v['op']]()
                formula=s
            else:
                receipt=calculate(op,v)
                result=Decimal(receipt['value'])
                formula=receipt['formula']
            pct=op in ('loan_to_value','gross_margin')
            value=(result*(100 if pct else 1)).quantize(Decimal('0.000001'),rounding=ROUND_HALF_UP)
            display=format(value.normalize(),'f')
            return dict(operation=op,inputs=v,formula=formula,answer=(display if value else '0')+('%' if pct else ' bps' if op=='spread_bps' else ''))
