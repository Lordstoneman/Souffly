#!/bin/bash
# Sets up Souffly on a Mac: Python environment, packages, speech model.
set -euo pipefail
export ORT_DISABLE_TELEMETRY=1  # no usage data for Microsoft
cd "$(dirname "$0")/.."
env="mac/.venv"

# On Intel Macs the recognition is only available up to Python 3.13
check='import sys, platform, venv, ensurepip
sys.exit(sys.version_info < (3, 10) or (sys.version_info >= (3, 14) and platform.machine() == "x86_64"))'

find_python() {
  python=""
  local v c
  for v in 3.13 3.12 3.11 3.14 3.10; do
    for c in "python$v" "/opt/homebrew/bin/python$v" "/usr/local/bin/python$v" \
             "/Library/Frameworks/Python.framework/Versions/$v/bin/python$v"; do
      if "$c" -c "$check" 2>/dev/null; then python="$c"; return 0; fi
    done
  done
  return 1
}

if ! find_python; then
  echo "Python 3.10 to 3.13 is missing."
  brew=""
  for c in brew /opt/homebrew/bin/brew /usr/local/bin/brew; do
    if command -v "$c" >/dev/null 2>&1; then brew="$c"; break; fi
  done
  answer="n"
  if [ -n "$brew" ]; then read -r -p "Install Python 3.13 with Homebrew now? (y/n) " answer || true; fi
  case "$answer" in
    y|Y|yes|Yes) "$brew" install python@3.13 ;;
  esac
  if ! find_python; then
    echo "Please install Python 3.13 from https://www.python.org/downloads/macos/"
    echo "and then run the setup again."
    exit 1
  fi
fi
echo "Using Python: $python"

free_mb=$(df -Pm . | awk 'NR==2 {print $4}')
if [ "$free_mb" -lt 600 ]; then
  echo "Not enough disk space: $free_mb MB free, about 600 MB needed."
  exit 1
fi

if ! "$env/bin/python" -c "import pip" 2>/dev/null; then
  "$python" -m venv --clear "$env"  # missing or incomplete
fi
echo "Installing packages ..."
"$env/bin/python" -m pip install --disable-pip-version-check -r requirements.txt
"$env/bin/python" -c "import numpy, onnxruntime"
[ -f models/sherpa-onnx-nemo-fast-conformer-ctc-en-de-es-fr-14288-int8/tokens.txt ] || "$env/bin/python" -m souffly download
"$env/bin/python" -c "import sounddevice"

echo
echo "Done. Start by double-clicking run.command in the mac folder."
echo "On first start the Mac asks for microphone access. Please allow it, otherwise Souffly only hears silence."
