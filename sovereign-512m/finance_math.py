"""Deterministic bounded educational financial calculations. No market data, advice or orders."""
from decimal import Decimal,localcontext,InvalidOperation
import math
def D(x):
    if isinstance(x,bool) or not isinstance(x,(int,float,str,Decimal)):raise ValueError("numeric input required")
    try:v=Decimal(str(x))
    except InvalidOperation:raise ValueError("invalid number")
    if not v.is_finite() or abs(v)>Decimal("1e15"):raise ValueError("numeric bounds")
    return v
def _ratio(x):
    x=D(x)
    if not Decimal("-0.99")<=x<=Decimal("10"):raise ValueError("rate bounds")
    return x
def _prob(x):
    x=D(x)
    if not 0<=x<=1:raise ValueError("probability or fraction must be between 0 and 1")
    return x
def _periods(n):
    if type(n) is not int or not 0<=n<=360:raise ValueError("periods integer 0..360")
    return n
def calculate(operation,values):
    if not isinstance(values,dict):raise ValueError("named parameters required")
    with localcontext() as ctx:
        ctx.prec=36
        if operation=="present_value":
            if set(values)!={"future_value","rate","periods"}:raise ValueError("expected future_value,rate,periods")
            v=D(values["future_value"])/(1+_ratio(values["rate"]))**_periods(values["periods"])
            form="FV/(1+r)^n"
        elif operation=="future_value":
            if set(values)!={"present_value","rate","periods"}:raise ValueError("expected present_value,rate,periods")
            v=D(values["present_value"])*(1+_ratio(values["rate"]))**_periods(values["periods"])
            form="PV*(1+r)^n"
        elif operation=="npv":
            if set(values)!={"cash_flows","rate"}:raise ValueError("expected cash_flows,rate")
            flows=values["cash_flows"]
            if not isinstance(flows,list) or not 1<=len(flows)<=361:raise ValueError("bounded list starting at t=0")
            rate=_ratio(values["rate"]);v=sum(D(x)/(1+rate)**i for i,x in enumerate(flows));form="sum(CF_t/(1+r)^t)"
        elif operation=="wacc":
            if set(values)!={"debt_weight","debt_cost","equity_cost","tax_rate"}:raise ValueError("expected weights and rates")
            wd=_prob(values["debt_weight"]);v=(1-wd)*_ratio(values["equity_cost"])+wd*_ratio(values["debt_cost"])*(1-_prob(values["tax_rate"]));form="(1-wd)*ke+wd*kd*(1-tax)"
        elif operation=="expected_credit_loss":
            if set(values)!={"exposure","pd","lgd"}:raise ValueError("expected exposure,pd,lgd")
            e=D(values["exposure"])
            if e<0:raise ValueError("exposure nonnegative")
            v=e*_prob(values["pd"])*_prob(values["lgd"]);form="EAD*PD*LGD"
        elif operation=="gross_margin":
            if set(values)!={"revenue","cost"}:raise ValueError("expected revenue,cost")
            r=D(values["revenue"]);c=D(values["cost"])
            if r<=0 or c<0:raise ValueError("positive revenue; nonnegative cost")
            v=(r-c)/r;form="(revenue-cost)/revenue"
        elif operation=="equity":
            if set(values)!={"assets","liabilities"}:raise ValueError("expected assets,liabilities")
            v=D(values["assets"])-D(values["liabilities"]);form="assets-liabilities"
        elif operation=="pnl_before_fees":
            if set(values)!={"purchase","sale"}:raise ValueError("expected purchase,sale")
            v=D(values["sale"])-D(values["purchase"]);form="sale-purchase"
        elif operation=="simple_interest":
            if set(values)!={"principal","rate","periods"}:raise ValueError("expected principal,rate,periods")
            v=D(values["principal"])*_ratio(values["rate"])*_periods(values["periods"]);form="P*r*n"
        elif operation=="duration_estimate":
            if set(values)!={"modified_duration","yield_change"}:raise ValueError("expected modified_duration,yield_change")
            dur=D(values["modified_duration"]);dy=D(values["yield_change"])
            if not 0<=dur<=100 or abs(dy)>Decimal("0.05"):raise ValueError("small yield shift and bounded duration required")
            v=-dur*dy;form="-Dmod*delta_y; first-order price fraction"
        elif operation=="spread_bps":
            if set(values)!={"bid","ask"}:raise ValueError("expected bid,ask")
            bid=D(values["bid"]);ask=D(values["ask"])
            if bid<=0 or ask<bid:raise ValueError("invalid quote")
            v=(ask-bid)/((ask+bid)/2)*10000;form="(ask-bid)/mid*10000"
        elif operation=="fx_conversion":
            if set(values)!={"amount","quote_per_base","fee"}:raise ValueError("expected amount,quote_per_base,fee")
            amount=D(values["amount"]);rate=D(values["quote_per_base"]);fee=D(values["fee"])
            if amount<0 or rate<=0 or fee<0 or fee>amount:raise ValueError("invalid conversion")
            v=(amount-fee)*rate;form="(amount_base-fee_base)*quote_per_base"
        elif operation=="debt_service_coverage":
            if set(values)!={"net_operating_income","debt_service"}:raise ValueError("expected income and scheduled debt service")
            income=D(values["net_operating_income"]);service=D(values["debt_service"])
            if service<=0:raise ValueError("debt service must be positive")
            v=income/service;form="net_operating_income/debt_service"
        elif operation=="return_on_invested_capital":
            if set(values)!={"nopat","invested_capital"}:raise ValueError("expected NOPAT and invested capital")
            capital=D(values["invested_capital"])
            if capital<=0:raise ValueError("invested capital must be positive")
            v=D(values["nopat"])/capital;form="NOPAT/invested_capital"
        elif operation=="loan_to_value":
            if set(values)!={"loan","collateral_value"}:raise ValueError("expected loan and collateral value")
            loan=D(values["loan"]);cv=D(values["collateral_value"])
            if loan<0 or cv<=0:raise ValueError("invalid loan/collateral")
            v=loan/cv;form="loan/collateral_value"
        elif operation=="cash_conversion_cycle":
            if set(values)!={"days_inventory","days_receivable","days_payable"}:raise ValueError("expected three day counts")
            a,b,c=(D(values[k]) for k in ("days_inventory","days_receivable","days_payable"))
            if min(a,b,c)<0:raise ValueError("day counts nonnegative")
            v=a+b-c;form="DIO+DSO-DPO"
        elif operation=="portfolio_weighted_return":
            if set(values)!={"weights","returns"}:raise ValueError("expected weights and returns")
            w=values["weights"];r=values["returns"]
            if not isinstance(w,list) or not isinstance(r,list) or len(w)!=len(r) or not 1<=len(w)<=1000:raise ValueError("matched bounded vectors required")
            w=[_prob(x) for x in w]
            if sum(w)!=1:raise ValueError("weights must sum to 1 exactly")
            v=sum(a*_ratio(b) for a,b in zip(w,r));form="sum(weight_i*return_i); hypothetical not forecast"
        elif operation=="internal_rate_of_return":
            if set(values)!={"cash_flows"}:raise ValueError("expected conventional cash flows")
            f=values["cash_flows"]
            if not isinstance(f,list) or not 2<=len(f)<=361:raise ValueError("bounded cash flows required")
            f=[D(x) for x in f]
            if f[0]>=0 or min(f[1:])<0 or sum(f[1:])==0:raise ValueError("only conventional initial outflow followed by nonnegative inflows")
            def npv_at(r):return sum(x/(1+r)**i for i,x in enumerate(f))
            lo=Decimal("-.99");hi=Decimal("10")
            if npv_at(lo)<0 or npv_at(hi)>0:raise ValueError("root outside supported rate bounds")
            for _ in range(100):
                mid=(lo+hi)/2
                if npv_at(mid)>0:lo=mid
                else:hi=mid
            v=(lo+hi)/2;form="rate where NPV=0; conventional unique root; bounded bisection"
        elif operation=="scenario_pnl":
            if set(values)!={"notional","price_change","cost"}:raise ValueError("expected notional, fractional price change, cost")
            n=D(values["notional"]);r=_ratio(values["price_change"]);c=D(values["cost"])
            if n<0 or c<0:raise ValueError("notional and cost nonnegative")
            v=n*r-c;form="notional*price_change-cost; hypothetical long exposure"
        else:raise ValueError("unknown read-only calculation")
        if not v.is_finite() or abs(v)>Decimal("1e100"):raise ValueError("result outside bounds")
        return {"operation":operation,"value":format(v.normalize(),"f"),"formula":form,"input_convention":"rates are decimal fractions; inputs hypothetical unless user supplies verified numbers","external_mutation":False,"live_quote":False}
