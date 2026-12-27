#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v python3 >/dev/null; then echo "Install Python 3.11 or 3.12 first.";exit 1;fi
python3 -c 'import sys;assert (3,11)<=sys.version_info[:2]<=(3,12), "Use Python 3.11 or 3.12"'
python3 -m venv .venv
.venv/bin/python -m pip install 'torch==2.5.1' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install 'numpy>=1.24,<3' 'cryptography>=44,<51' 'pypdf>=6,<7'
.venv/bin/python -c 'import torch,numpy,cryptography,pypdf;print("AURO local dependencies installed.")'
echo "Launch with ./launch.sh. Internet is not required for local inference or memory after installation."
