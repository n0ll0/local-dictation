## What changed

- **Cloud/OpenRouter transcription**: Cloud models appear as `(cloud)` entries in the tray model submenu, fetched dynamically from OpenRouter's `GET /api/v1/models` catalog (filtered to audio-input + text-output models, free-only by default).
- **OpenRouterTranscriber**: Sends base64-encoded WAV audio via chat/completions with `input_audio`, using `openrouter_prompt` for formatting instructions.
- **Config keys**: `openrouter_api_key_file`, `openrouter_prompt`, `openrouter_base_url`, `openrouter_fetch_models`, `openrouter_free_only`, `openrouter_max_models`.
- **Fixed cloud-model UX**: `Unload`/`Load` model hidden for cloud models; shows "Cloud model" status instead.
- **Versatile verbose logging**: Logger class with DEBUG/INFO/WARN/ERROR levels, timestamps, version tags (v0.3.0), console + dictate.log output. `--verbose` and `--version` CLI flags.

## Why

User requested the ability to switch to a cloud-based approach using OpenRouter models that accept audio input (not just text transcription), with the ability to prompt the model to format the output better.

## Reviewers should know

- `config.json` restored to local default (`ggml-model-q4_0.bin`)
- All 11 mode tests and 7 selftest checks pass
- Both `dictate.py` and `feedback.py` compile cleanly
- Tested `meta/muse-ember-1.1:free` successfully via OpenRouter API

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>