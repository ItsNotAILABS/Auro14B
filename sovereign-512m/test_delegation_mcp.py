"""Run manually with both private checkpoints installed."""
import asyncio, json, sys
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def smoke():
    script = Path(__file__).with_name('delegation.py').resolve()
    params = StdioServerParameters(command=sys.executable,args=[str(script),'--mcp'],env={'PYTHONPATH':__import__('os').pathsep.join(sys.path)})
    async with stdio_client(params) as (reader,writer), ClientSession(reader,writer) as client:
        await client.initialize()
        tools = sorted(t.name for t in (await client.list_tools()).tools)
        assert tools==['delegate','finance_check']
        task='Sales are 125 and cost of goods sold is 80. What is gross margin as a percentage?'
        async def call(name,**kw):
            r=await client.call_tool(name,kw)
            assert not r.isError,r.content
            return json.loads(r.content[0].text)
        result=await call('delegate',task=task,target='both',max_tokens=16)
        assert set(result['drafts'])=={'mini','auro'} and not result['actions_taken']
        assert all(d['generated_tokens'] and not d['verified'] for d in result['drafts'].values())
        check=await call('finance_check',operation='gross_margin',values={'revenue':125,'cost':80})
        assert check['value']=='0.36'
        assert result['calculator']['answer']=='36%'
        for tool,args in [('delegate',{'target':'other','task':task}),('delegate',{'task':task,'max_tokens':65}),('finance_check',{'operation':'trade','values':{}})]:
            assert (await client.call_tool(tool,args)).isError
        print(json.dumps(dict(task=task,result=result,calculator=check,rejected_invalid_calls=3,tools=tools),indent=2))

if __name__=='__main__':asyncio.run(smoke())
