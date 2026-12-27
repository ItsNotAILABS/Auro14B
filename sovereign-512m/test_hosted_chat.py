"""Actual HTTP contract test with a fake isolated engine only for boundary tests.
Exact checkpoint generation is tested separately in live_smoke.py."""
import json,threading,unittest,http.client
from hosted_chat import Server
class Fake:
 meta={'model_id':'contract-fixture'}
 def generate(self,q,h,n):return {'answer':'fixture','generated_tokens':1}
class Hosted(unittest.TestCase):
 def setUp(self):
  self.token='T'*40;self.server=Server(('127.0.0.1',0),Fake(),self.token,'http://localhost');self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
 def tearDown(self):self.server.shutdown();self.server.server_close();self.thread.join()
 def send(self,method,path,body=None,auth=True,origin='http://localhost'):
  headers={'Origin':origin,'Content-Type':'application/json'}
  if auth:headers['Authorization']='Bearer '+self.token
  c=http.client.HTTPConnection('127.0.0.1',self.server.server_port,timeout=4);c.request(method,path,body,headers);r=c.getresponse();status=r.status;data=r.read();c.close();return status,data
 def test_boundaries(self):
  body=json.dumps({'question':'hi','history':[],'max_tokens':1});self.assertEqual(self.send('GET','/healthz',auth=False)[0],200);self.assertEqual(self.send('GET','/api/model',auth=False)[0],401);self.assertEqual(self.send('GET','/api/model')[0],200);self.assertEqual(self.send('POST','/api/chat',body,auth=False)[0],401);self.assertEqual(self.send('POST','/api/chat',body,origin='https://evil.invalid')[0],403);self.assertEqual(self.send('POST','/api/chat','{}')[0],400);self.assertEqual(self.send('POST','/api/chat','x'*20001)[0],413);self.assertEqual(self.send('POST','/api/tools',body)[0],404);self.assertEqual(self.send('POST','/api/chat',body)[0],200);self.assertEqual(self.send('GET','/')[0],200)
if __name__=='__main__':unittest.main()
