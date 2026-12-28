# Souffly

Listens to the singing, finds the position in the lyrics from FreeShow and advances slides and sublines.
Runs entirely on your computer and recognizes German and English without switching. Audio and lyrics never leave
the computer. The usage statistics of ONNX Runtime (Microsoft) are turned off.

## Set up and start

| System | Set up once | Start | Help |
|---|---|---|---|
| Windows | `windows/setup.bat` | `windows/run.bat` | `windows/README.txt` |
| Mac | `mac/setup.command` | `mac/run.command` | `mac/README.txt` |
| Linux | `bash linux/setup.sh` | `bash linux/run.sh` | `linux/README.txt` |

The download is about 200 MB (packages and speech model), 600 MB should be free.

All systems share the program itself (`souffly`), the speech model (`models`) and the settings (`config.json`).
You can copy the whole folder to another computer, except for `.venv` inside the system folders: just run the setup
there instead.

**FreeShow (all systems):** Turn on API under Settings > Connection. Souffly uses the REST port 5506.
If a password is set there, enter it as `freeshow_password` in `config.json`.

## Use

1. Start Souffly (see above). This opens the interface at http://127.0.0.1:8765.
2. Choose the audio input and channel at the bottom. The vocal track from the mixer works best.
   For several microphones, use plus: `1+3`.
3. Output a song in FreeShow, then press **Measure sublines** once. This visibly clicks forward and back, so do it
   before the event. The value is saved. Measure again if you change "Max lines per textbox" in the output style.
4. Without the autopilot, Souffly only makes suggestions. The space bar turns the autopilot on and off.

Clicks in FreeShow always take priority: Souffly adopts the new position and waits briefly.
It switches as soon as the last word of a line begins. Use the **Lead time** slider to switch earlier or later.

### Keep the delay low

- On Windows, pick the entry with "WASAPI" or "ASIO", not MME.
- Set a short text transition in FreeShow (0 to 200 ms). It adds to every reaction time.
- The bottom right corner shows how long recognition and click take. If recognition takes more than about 100 ms,
  Souffly works in larger steps. In that case close other programs or raise `threads` in `config.json`.

More commands (use `windows\run.bat` on Windows and `bash mac/run.command` on a Mac):

    bash linux/run.sh check              shows which slides and sublines Souffly sees (changes nothing)
    bash linux/run.sh devices            lists audio inputs
    bash linux/run.sh --file song.mp3    uses a file instead of the microphone (needs ffmpeg)

## How it works

| File | Purpose |
|---|---|
| `souffly/acoustic.py` | speech model (NVIDIA FastConformer), returns probabilities for word pieces every 80 ms |
| `souffly/song.py` | turns a show into the list of all clicks (slides and sublines) |
| `souffly/tracker.py` | tests every position in the known lyrics and works out where the singing is |
| `souffly/decide.py` | decides whether it is certain enough to switch |
| `souffly/freeshow.py` | reads and controls FreeShow and verifies every click |
| `souffly/engine.py` | connects everything: listening, clicking and watching run in parallel |
| `souffly/web.py`, `ui.html` | interface |

If you sing a song differently from its arrangement in FreeShow, Souffly remembers the jump in `history.json` and
suggests it once it has happened more often than the planned order. **Forget learned jumps** deletes this for the
current song.

Tests: `linux/.venv/bin/python -m pip install pytest && linux/.venv/bin/python -m pytest tests`

## Limits

- If you spontaneously repeat a part, the next text of the arrangement appears first. Souffly jumps back after the
  first few words have been sung.
- Souffly cannot find text that is not in FreeShow.
- With a very loud band or long vowels, the model sometimes understands nothing. The line then stays as it is.
- On slides with several text boxes, the box with the most lines counts.
- The speech model is licensed under CC-BY-4.0 (NVIDIA).
