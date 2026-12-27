import re
import json
import httpx
import jiwer
import pandas as pd
from collections import Counter

try:
    import pronouncing
    HAS_PRONOUNCING = True
except ImportError:
    HAS_PRONOUNCING = False


def normalize_text(text: str) -> str:
    """Standard STT normalization: lowercase, strip punctuation, collapse whitespace."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_phonemes(word: str) -> list[str]:
    """Return ARPAbet phonemes without stress digits for a word."""
    if not HAS_PRONOUNCING:
        return []
    phones = pronouncing.phones_for_word(word.lower())
    if not phones:
        return []
    return [re.sub(r"\d", "", p) for p in phones[0].split()]


def evaluate_transcript(ground_truth: str, hypothesis: str) -> dict:
    """Calculate WER, S/D/I/H counts, and word-level error pairs."""
    ref = normalize_text(ground_truth)
    hyp = normalize_text(hypothesis)

    if not ref:
        return {
            "wer": 0.0, "wer_pct": 0.0, "hits": 0, "substitutions": 0,
            "deletions": 0, "insertions": 0, "ref_words": 0,
            "errors": [], "error_phonemes": []
        }

    out = jiwer.process_words(ref, hyp)
    ref_words = ref.split()
    hyp_words = hyp.split()

    errors = []
    error_phonemes = []

    for chunk in out.alignments[0]:
        if chunk.type == "equal":
            continue
        ref_slice = " ".join(ref_words[chunk.ref_start_idx:chunk.ref_end_idx])
        hyp_slice = " ".join(hyp_words[chunk.hyp_start_idx:chunk.hyp_end_idx])
        errors.append({
            "type": chunk.type,
            "expected": ref_slice,
            "got": hyp_slice,
        })
        for w in ref_words[chunk.ref_start_idx:chunk.ref_end_idx]:
            error_phonemes.extend(get_phonemes(w))

    return {
        "wer": out.wer,
        "wer_pct": round(out.wer * 100, 2),
        "hits": out.hits,
        "substitutions": out.substitutions,
        "deletions": out.deletions,
        "insertions": out.insertions,
        "ref_words": len(ref_words),
        "errors": errors,
        "error_phonemes": error_phonemes,
    }


def analyze_runs(runs: list[dict], ground_truth: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Analyze any number of runs.
    Each run dict has: id, model, channel ('Human' | 'Synthesized'), voice, speed_wpm, transcript.
    """
    rows = []
    all_errors = []
    human_phonemes = Counter()
    synth_phonemes = Counter()

    for r in runs:
        res = evaluate_transcript(ground_truth, r.get("transcript", ""))
        rows.append({
            "Model": r["model"],
            "Channel": r["channel"],
            "Voice / Speaker": r["voice"],
            "Speed (WPM)": r.get("speed_wpm", "Natural"),
            "WER (%)": res["wer_pct"],
            "Substitutions": res["substitutions"],
            "Deletions": res["deletions"],
            "Insertions": res["insertions"],
            "Hits": res["hits"],
            "Total Words": res["ref_words"],
        })
        if r["channel"] == "Human":
            human_phonemes.update(res["error_phonemes"])
        else:
            synth_phonemes.update(res["error_phonemes"])

        for err in res["errors"]:
            all_errors.append({
                "Model": r["model"],
                "Channel": r["channel"],
                "Voice / Speaker": r["voice"],
                "Speed (WPM)": r.get("speed_wpm", "Natural"),
                "Error Type": err["type"],
                "Expected": err["expected"],
                "Transcribed": err["got"],
            })

    summary_df = pd.DataFrame(rows)
    errors_df = pd.DataFrame(all_errors)

    # Calculate Human vs. Synthesized Deltas per Model
    deltas = []
    if not summary_df.empty:
        for model, group in summary_df.groupby("Model"):
            h_rows = group[group["Channel"] == "Human"]
            s_rows = group[group["Channel"] == "Synthesized"]
            if not h_rows.empty and not s_rows.empty:
                h_wer = h_rows["WER (%)"].mean()
                s_wer = s_rows["WER (%)"].mean()
                deltas.append({
                    "Model": model,
                    "Human Avg WER (%)": round(h_wer, 2),
                    "Synth Avg WER (%)": round(s_wer, 2),
                    "Diff (Synth - Human) %": round(s_wer - h_wer, 2),
                    "Better Channel": "Human" if h_wer < s_wer else ("Synthesized" if s_wer < h_wer else "Tie"),
                })

    meta = {
        "deltas_df": pd.DataFrame(deltas),
        "human_phonemes": human_phonemes.most_common(15),
        "synth_phonemes": synth_phonemes.most_common(15),
    }
    return summary_df, errors_df, meta


async def run_local_llm_analysis(
    endpoint_url: str,
    model_name: str,
    summary_df: pd.DataFrame,
    errors_df: pd.DataFrame,
    phoneme_meta: dict,
) -> str:
    """
    Calls a local LLM (Ollama /api/chat or OpenAI-compatible /v1/chat/completions)
    to analyze phoneme-level patterns between human and synthesized speech.
    """
    human_errs = errors_df[errors_df["Channel"] == "Human"].head(40).to_dict("records") if not errors_df.empty else []
    synth_errs = errors_df[errors_df["Channel"] == "Synthesized"].head(40).to_dict("records") if not errors_df.empty else []

    prompt = f"""You are a phonetician and speech-to-text benchmark analyst.
Analyze the following STT error comparison between Human Speech and Synthesized Screen Reader Speech.

SUMMARY METRICS:
{summary_df.to_string(index=False)}

TOP ERROR-PRONE PHONEMES (ARPAbet, from CMU dict):
- Human Speech: {phoneme_meta.get('human_phonemes', [])}
- Synthesized Speech: {phoneme_meta.get('synth_phonemes', [])}

SAMPLE HUMAN TRANSCRIPTION ERRORS (Expected -> Transcribed):
{json.dumps(human_errs, indent=2)}

SAMPLE SYNTHESIZED TRANSCRIPTION ERRORS (Expected -> Transcribed):
{json.dumps(synth_errs, indent=2)}

Please provide:
1. A concise executive summary comparing Human vs. Synthesized performance (and any speech rate trends if multiple speeds are present).
2. Specific phonemes, consonant clusters, fricatives, vowels, or acronyms that caused higher error rates in HUMAN speech vs. SYNTHESIZED speech (and vice versa).
3. Why those specific errors occur acoustically (e.g., formant transitions, coarticulation, rapid speech compression at high WPM, robotic prosody).
4. Actionable recommendations for which TTS voice/rate and STT engine pairings work best.
"""

    async with httpx.AsyncClient(timeout=120.0) as client:
        # Support both Ollama (/api/chat) and OpenAI-compatible endpoints (/v1/chat/completions)
        if "/api/chat" in endpoint_url:
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
            }
            resp = await client.post(endpoint_url, json=payload)
            resp.raise_for_status()
            return resp.json()["message"]["content"]
        else:
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            }
            resp = await client.post(endpoint_url, json=payload)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]