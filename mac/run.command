#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
if [ ! -x mac/.venv/bin/python ]; then
  echo "Souffly is not set up yet. Please run setup.command first."
  exit 1
fi
exec mac/.venv/bin/python -m souffly "$@"
