import unittest
from inner_engines import answer
from local_reference import ReferenceIndex
class Draft:
 def dispatch(self,mode,p):
  assert mode=='language'
  return {'result':{'answer':'Unverified draft'}}
class Tests(unittest.TestCase):
 def setUp(self):self.index=ReferenceIndex();self.runtime=Draft()
 def runq(self,q):return answer(q,self.index,self.runtime)
 def test_teacher(self):
  x=self.runq('If I bought an asset for 120 and sold it for 150, how do I calculate profit before fees?')
  self.assertEqual(x['evidence']['profit'],'30');self.assertEqual(x['evidence']['return_percent_rounded_to_6_places'],'25')
 def test_heldout(self):
  from decimal import Decimal
  for a,b in [(235,272),(1200,830),(80,80),(17,51),(100,0),(12.5,15.25)]:
   q=f'I bought it for {a} and sold it for {b}. What is my profit?'
   x=self.runq(q);self.assertEqual(Decimal(x['evidence']['profit']),Decimal(str(b))-Decimal(str(a)))
   self.assertFalse(x['network_used'])
 def test_money_units(self):
  self.assertEqual(self.runq('I bought it for $50 and sold it for 60. What is my profit?')['status'],'clarification_required')
  self.assertEqual(self.runq('I bought it for $50 and sold it for $60. What is my profit?')['evidence']['profit'],'10')
 def test_spanish(self):
  x=self.runq('Compré por 100 y vendí por 80. ¿Cuál es mi ganancia?');self.assertEqual(x['evidence']['profit'],'-20')
 def test_no_fabrication(self):
  self.assertEqual(self.runq('What is the current Bitcoin price?')['status'],'source_required')
  self.assertEqual(self.runq('Calculate profit if I bought for 100')['status'],'clarification_required')
  self.assertEqual(self.runq('I bought it for 0 and sold it for 60. What is my profit?')['status'],'clarification_required')
 def test_previous_grammar(self):
  self.assertEqual(self.runq('Asset costs 100 and sells for 130. Calculate profit before fees.')['status'],'calculated')
 def test_exact_match(self):
  x=self.runq('I bought it for 100 and sold it for 120. What is my profit? Fees were 10.')
  self.assertEqual(x['status'],'clarification_required')
 def test_unverified_language(self):
  self.assertFalse(self.runq('Hello my friend')['verified'])
 def test_explanation(self):
  self.assertEqual(self.runq('Explain the difference between revenue, profit, and cash flow.')['status'],'reference_answer')
if __name__=='__main__':unittest.main()
