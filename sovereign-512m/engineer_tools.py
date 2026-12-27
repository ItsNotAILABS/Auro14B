"""Read-only bounded Python inspection. No shell, imports, generated-code execution or writes."""
import ast, hashlib, os, stat, tokenize, io
from pathlib import Path
MAX=256*1024
def inspect_source(source):
 if not isinstance(source,str) or not 0<len(source.encode())<=MAX:raise ValueError("source bounds")
 digest=hashlib.sha256(source.encode()).hexdigest()
 try:tree=ast.parse(source);compile(tree,'<review>','exec')
 except (SyntaxError,ValueError,RecursionError) as e:
  return {'status':'syntax_error','line':getattr(e,'lineno',None),'message':str(getattr(e,'msg','invalid source')),'sha256':digest,'executed':False}
 nodes=list(ast.walk(tree))
 if len(nodes)>30000:raise ValueError("AST bounds")
 findings=[];defs=[];imports=[]
 for n in nodes:
  if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):defs.append({'name':n.name,'line':n.lineno,'type':type(n).__name__})
  if isinstance(n,ast.Import):imports.extend(x.name for x in n.names)
  if isinstance(n,ast.ImportFrom):imports.append(n.module or '')
  if isinstance(n,ast.ExceptHandler) and n.type is None:findings.append({'line':n.lineno,'kind':'bare_except'})
  if isinstance(n,ast.Call):
   name=ast.unparse(n.func) if isinstance(n.func,(ast.Name,ast.Attribute)) else ''
   if name in ('eval','exec','os.system','subprocess.Popen','subprocess.run','pickle.loads','pickle.load','yaml.load'):findings.append({'line':n.lineno,'kind':'review_dynamic_execution_or_deserialization','call':name})
  if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)):
   for d in [*n.args.defaults,*n.args.kw_defaults]:
    if isinstance(d,(ast.List,ast.Dict,ast.Set)):findings.append({'line':n.lineno,'kind':'mutable_default','function':n.name})
 return {'status':'compiled','sha256':digest,'lines':len(source.splitlines()),'definitions':defs[:200],'imports':sorted(set(imports))[:200],'findings':findings[:200],'executed':False,'warning':'Static checks are not a security audit or proof of functional correctness.'}
def inspect_file(root,relative):
 if not isinstance(relative,str) or len(relative)>512:raise ValueError("path bounds")
 p=Path(relative)
 if p.is_absolute() or not p.parts or '..' in p.parts or p.suffix!='.py':raise ValueError("relative Python file required")
 # Dir-fd walk with O_NOFOLLOW at every component, not an unchecked resolve/symlink.
 fd=os.open(Path(root),os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
 try:
  for part in p.parts[:-1]:
   nextfd=os.open(part,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=fd);os.close(fd);fd=nextfd
  f=os.open(p.parts[-1],os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=fd)
  with os.fdopen(f,'rb') as stream:
   s=os.fstat(stream.fileno())
   if not stat.S_ISREG(s.st_mode) or s.st_size>MAX or s.st_nlink!=1:raise ValueError("unsafe source file")
   data=stream.read(MAX+1)
  if len(data)>MAX:raise ValueError("source too large")
  encoding,_=tokenize.detect_encoding(io.BytesIO(data).readline)
  return {'relative_path':relative,'raw_sha256':hashlib.sha256(data).hexdigest(),**inspect_source(data.decode(encoding))}
 finally:os.close(fd)
