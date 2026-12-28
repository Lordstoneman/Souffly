#!/usr/bin/env bash
# Sets up Souffly on Linux: Python environment, packages, speech model.
set -euo pipefail
export ORT_DISABLE_TELEMETRY=1  # no usage data for Microsoft
cd "$(dirname "$0")/.."
env="linux/.venv"

python=""
for c in python3 python3.13 python3.12 python3.14 python3.11 python3.10; do
  if "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then python="$c"; break; fi
done
if [ -z "$python" ]; then
  echo "Python 3.10 or newer is required."
  exit 1
fi
if ! "$python" -c "import venv, ensurepip" 2>/dev/null; then
  echo "The Python module venv is missing. On Debian/Ubuntu: sudo apt install python3-venv"
  exit 1
fi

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

echo
if ! "$env/bin/python" -c "import sounddevice" 2>/dev/null; then
  echo "PortAudio is still missing for the audio input. On Debian/Ubuntu: sudo apt install libportaudio2"
fi
echo "Done. Start with: bash linux/run.sh"
