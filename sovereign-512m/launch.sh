#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then echo "Run ./setup.sh once to install local dependencies.";exit 1;fi
exec .venv/bin/python studio_server.py "$@"
