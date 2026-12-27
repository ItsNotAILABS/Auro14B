# AURO Agent Desk

[Open the hosted desk](https://auro-native-inference-lab.vercel.app/desk.html). Choose Margin and Run assignment. The calculator returns 36% for revenue 125 and cost 80. Click a template and replace the numbers to try a different calculation.

## Run a model

Use desktop Chromium with several GB of free memory. Load NOVAMINI with the private NOVA-MINI-25M-Recovery-v1.auro or its recovery ZIP. Load AURO with the three AURO-512M-Continual-v6-FP16.zip.part0 through part2 files together, or their joined ZIP. The app checks the release digest before decoding. Weights only last for this tab session. The large model requires about 2 GB just for expanded tensors.

Select one or both models. Each receives an independent brief with any recognized calculation appended. The app routes supported templates deterministically. Models cannot trigger actions. Review inputs and units, edit the answer, then copy or reject. No remote inference or always-on ChatGPT connection is included.

## Local assistant tools

From this directory install requirements.txt and mcp==1.29.0 into a Python 3.12 virtual environment. Extract only final.pt and tokenizer.json from each trusted ZIP into its matching runs/novamini-recovery-v1 or runs/continual-512m-v6 directory. Keep those files private. Configure a trusted stdio MCP client to run the absolute environment Python executable with the absolute path to delegation.py followed by --mcp. The two read-only tools are delegate and finance_check. A client can supply a short authorized brief and target mini, auro or both. Tool results and drafts go back to that client. Treat drafts as untrusted. No trading, account access or user memory.

Run python test_delegation_mcp.py for the two-model test. To reproduce browser checks, install Playwright, set CHROMIUM_PATH to the browser executable, then run python native-showcase/test/desk_test.py /path/to/private-archives with the mini ZIP and three large parts.

## Evidence

- [Local Chromium test](evidence/desk-test.json) covers seven calculator examples, rejection of division by zero, actual two-model generation, draft rejection and unload.
- [MCP baseline](evidence/delegation-mcp.json) and [tool-assisted run](evidence/tool-delegation.json) show why the calculator result is displayed separately. Neither model reliably explains it. These runs test integration, not professional competence.
