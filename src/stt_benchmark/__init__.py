"""STT Benchmark Suite package."""

from stt_benchmark.benchmark_core import analyze_runs, evaluate_transcript, run_local_llm_analysis
from stt_benchmark.scripts import PHONETIC_SCRIPT_TEXT, PHONETIC_SCRIPT_TITLE

__all__ = [
    "PHONETIC_SCRIPT_TEXT",
    "PHONETIC_SCRIPT_TITLE",
    "analyze_runs",
    "evaluate_transcript",
    "run_local_llm_analysis",
]
