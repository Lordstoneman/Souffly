#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1
if [ ! -x linux/.venv/bin/python ]; then
  echo "Souffly is not set up yet. Please run linux/setup.sh first."
  exit 1
fi
exec linux/.venv/bin/python -m souffly "$@"
