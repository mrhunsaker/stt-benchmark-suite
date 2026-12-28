# STT Benchmark Suite

A NiceGUI-based speech-to-text (STT) evaluation suite for comparing **human speech** against **synthesized screen reader speech** across multiple STT engines (e.g., Whisper, local LLM STT models), TTS voices (JAWS Eloquence, Vocalizer Expressive, Windows OneCore, NVDA eSpeak-NG, RHVoice), and high-WPM speed sweeps.

## Quick Start with `uv`

Install the base application and launch it:

```bash
uv sync
uv run stt-benchmark
```

For an AMD ROCm 6.3 Linux environment:

```bash
uv sync --extra rocm
uv run --extra rocm stt-benchmark
```

For a CPU-only PyTorch environment:

```bash
uv sync --extra cpu
uv run --extra cpu stt-benchmark
```

The legacy `stt_benchmark` command remains available as an alias. The server
listens on port `9876` by default; set `STT_BENCHMARK_PORT` to override it.
Then open `http://localhost:9876`.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
