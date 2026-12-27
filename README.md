# STT Benchmark Suite

A NiceGUI-based speech-to-text (STT) evaluation suite for comparing **human speech** against **synthesized screen reader speech** across multiple STT engines (e.g., Whisper, local LLM STT models), TTS voices (JAWS Eloquence, Vocalizer Expressive, Windows OneCore, NVDA eSpeak-NG, RHVoice), and high-WPM speed sweeps.

## Quick Start with `uv`

```bash
uv sync
uv run stt-benchmark
```

Then open `http://localhost:9876`.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
