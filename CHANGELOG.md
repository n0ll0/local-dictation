# v0.2.0 — whisper.cpp backend, q4 GGML default, tray icon

The app now runs the same Estonian fine-tune through whisper.cpp as well as
Faster-Whisper, and defaults to the q4_0 GGML quantization of it. The full
large-v3-turbo accuracy fits in ~470 MB instead of the ~1.7 GB the float model
needs.

- **Two backends, one config key.** A `.bin`/`.gguf` model spec loads through
  [whisper.cpp](https://github.com/ggml-org/whisper.cpp) (via
  [pywhispercpp](https://pypi.org/project/pywhispercpp/)); a `:ct2` spec, a bare
  size or a local CTranslate2 folder still loads through Faster-Whisper.
- **q4_0 default.** `Aivo/whisper-large-v3-turbo-et-verbatim-2604-ggml`:
  the q4 quantization keeps the fine-tune's accuracy and runs on plain CPU.
- **System-tray icon.** The app now shows an icon in the notification area
  while it runs, so it is visible when idle between recordings; right-click it
  to exit. The icon is the app's own blob — rendered by the same `blob_rgba`
  the on-screen overlay uses, pre-rendered into `.ico` files by
  `design/make_icon.py` — and it changes with the app's state (idle purple,
  brighter purple while listening, amber while transcribing). No new packages:
  it is plain `ctypes` over `Shell_NotifyIcon`.
- **Silero VAD on the whisper.cpp path.** The fine-tune hallucinates on
  silence without one; a ~0.9 MB VAD model is downloaded on first use and
  configured by `vad_model`.
- The live preview spreads each whisper.cpp segment across its words, because
  the bindings expose segment timestamps rather than word timestamps.
- A silent recording now says *why*: the log reports the microphone in use and
  the peak level in dBFS against the threshold, instead of a bare "only
  silence".

# v0.1.1 — double-click install

For people who do not use terminals, the install is now the same process
driven by scripts instead of commands.

- `setup.cmd`, double-clicked from the downloaded folder, creates the
  Python environment and installs the packages, and skips anything already
  done, so it is safe to run again.
- `add-to-startup.vbs`, double-clicked, adds the hidden-at-logon shortcut
  and shows a popup that tells you where it wrote it and how to undo.
- [INSTALL.md](INSTALL.md) walks the whole install, Python download to first
  spoken words, as numbered double-clicks, with a troubleshooting section
  in plain sentences.

# v0.1.0 — first public release

Push-to-talk dictation for Windows that is fully local: hold a hotkey, speak,
let go. The audio never leaves your machine — transcription runs on your own
CPU.

## Highlights

- **One key, two gestures** — hold `Ctrl+Alt+T` to dictate a snippet, tap it
  to toggle continuous dictation; `Ctrl+Alt+X` cancels.
- **Estonian that actually works** — defaults to
  [TalTechNLP/whisper-large-v3-turbo-et-verbatim](https://huggingface.co/TalTechNLP/whisper-large-v3-turbo-et-verbatim)
  (~3× lower WER than vanilla Whisper on Estonian; 24.6 % vs 77.8 % for
  `base` on the same machine). Still transcribes English correctly when mixed
  in. Any other faster-whisper model is one config entry away.
- **Works in any text field** — the transcript is typed via `SendInput` into
  the window that had the caret; the window you start in is restored before
  pasting, so you can click elsewhere mid-recording.
- **Unobtrusive feedback** — a screen-bottom blob: swells with your voice
  while listening, spins while transcribing, settles when delivered. No
  focus, no taskbar entry, clicks pass through.

## Install

Requirements: Windows 10/11, Python 3.10–3.12, a microphone. The first run
downloads the ~460 MB model.

```bat
git clone https://github.com/n0ll0/local-dictation.git
cd local-dictation
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
start.cmd
```

Full instructions, configuration reference, and selftests: see the
[README](https://github.com/n0ll0/local-dictation#readme).

## Verify before/at first run

```bat
.venv\Scripts\python.exe dictate.py --selftest     :: mic, model, ASR, clipboard
.venv\Scripts\python.exe dictate.py --modetest     :: hold-vs-tap gesture logic
.venv\Scripts\python.exe dictate.py --injecttest   :: paste into a real text field
```

## Known limits

- `UpdateLayeredWindow` (soft feathered edges) fails on some Windows builds;
  the tool probes for it and falls back to a hard-edged window clipped with
  `SetWindowRgn`.
- Injecting into an **elevated** target is blocked by UIPI by design — logged
  as a failure, not silently typing.
- Only `CF_UNICODETEXT` is saved/restored on the clipboard.
- Whisper code-switches mid-sentence poorly; pin `language` for long
  single-language passages.

## Credits

TalTechNLP (Tallinn University of Technology) for the Estonian Whisper
fine-tune; SYSTRAN for [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper);
OpenAI for the [Whisper](https://github.com/openai/whisper) base models.
MIT license.
