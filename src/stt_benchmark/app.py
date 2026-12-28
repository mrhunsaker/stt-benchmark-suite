import io
import json
import os
import uuid
import pandas as pd
import plotly.express as px
import plotly.io as pio
from nicegui import ui

from stt_benchmark.benchmark_core import analyze_runs, run_local_llm_analysis
from stt_benchmark.scripts import PHONETIC_SCRIPT_TEXT, PHONETIC_SCRIPT_TITLE

CATPPUCCIN_LATTE_CSS = """
<style>
  :root {
    --ctp-mauve: #8839ef;
    --ctp-blue: #1e66f5;
    --ctp-teal: #179299;
    --ctp-green: #40a02b;
    --ctp-red: #d20f39;
    --ctp-text: #4c4f69;
    --ctp-subtext1: #5c5f77;
    --ctp-surface0: #ccd0da;
    --ctp-base: #eff1f5;
    --ctp-mantle: #e6e9ef;
    --ctp-crust: #dce0e8;
  }
  body, .q-page, .q-page-container { background-color: var(--ctp-base) !important; color: var(--ctp-text) !important; }
  .q-header { background-color: var(--ctp-mantle) !important; color: var(--ctp-text) !important; border-bottom: 1px solid var(--ctp-surface0); }
  .q-tabs { background-color: var(--ctp-crust) !important; color: var(--ctp-subtext1) !important; }
  .q-tab--active { color: var(--ctp-mauve) !important; }
  .q-card, .q-table__container { background-color: var(--ctp-mantle) !important; color: var(--ctp-text) !important; border: 1px solid var(--ctp-surface0); }
  .q-table thead tr { background-color: var(--ctp-surface0) !important; color: var(--ctp-text) !important; }
  .q-field__control { background-color: var(--ctp-base) !important; color: var(--ctp-text) !important; }
  pre, code { background-color: var(--ctp-crust) !important; color: var(--ctp-text) !important; }
</style>
"""

PRESET_VOICES = [
    "Human (Natural)",
    "JAWS - Eloquence (Reed)",
    "Vocalizer Expressive",
    "Windows OneCore (Narrator)",
    "NVDA - eSpeak-NG",
    "NVDA - RHVoice",
    "OpenEVV / Custom TTS",
]

state = {
    "ground_truth": PHONETIC_SCRIPT_TEXT,
    "runs": [
        {"id": str(uuid.uuid4()), "model": "Whisper Large-v3", "channel": "Human", "voice": "Human (Natural)", "speed_wpm": 150, "transcript": ""},
        {"id": str(uuid.uuid4()), "model": "Whisper Large-v3", "channel": "Synthesized", "voice": "JAWS - Eloquence (Reed)", "speed_wpm": 300, "transcript": ""},
    ],
    "summary_df": pd.DataFrame(),
    "errors_df": pd.DataFrame(),
    "meta": {},
    "llm_endpoint": "http://localhost:11434/api/chat",
    "llm_model": "llama3.1",
    "llm_output": "",
    "charts": {},
}


def style_latte_chart(fig):
    fig.update_layout(
        paper_bgcolor="#e6e9ef",
        plot_bgcolor="#eff1f5",
        font_color="#4c4f69",
        colorway=["#1e66f5", "#8839ef", "#40a02b", "#fe640b", "#179299", "#d20f39"],
    )
    fig.update_xaxes(gridcolor="#ccd0da", linecolor="#bcc0cc")
    fig.update_yaxes(gridcolor="#ccd0da", linecolor="#bcc0cc")
    return fig


def build_ui():
    ui.add_head_html(CATPPUCCIN_LATTE_CSS)
    ui.colors(
        primary="#1e66f5", secondary="#8839ef", accent="#179299",
        positive="#40a02b", negative="#d20f39", warning="#df8e1d",
        info="#04a5e5", dark="#4c4f69",
    )

    with ui.header().classes("items-center justify-between px-6 py-3"):
        ui.label("STT Benchmark Suite: Human vs. Screen Reader Speech").classes("text-xl font-bold")
        ui.label("WER • Phoneme Delta • Rate Sweep • Local LLM").classes("text-sm opacity-80")

    with ui.tabs().classes("w-full px-4") as tabs:
        tab_setup = ui.tab("1. Data & Inputs")
        tab_script = ui.tab("2. 2-Min Phonetic Script")
        tab_results = ui.tab("3. Results & Graphs")
        tab_llm = ui.tab("4. Local LLM Phoneme Analysis")
        tab_export = ui.tab("5. Export Reports")

    with ui.tab_panels(tabs, value=tab_setup).classes("w-full max-w-7xl mx-auto p-4"):
        with ui.tab_panel(tab_setup):
            with ui.card().classes("w-full mb-4 p-4"):
                ui.label("Ground Truth Transcript").classes("text-lg font-semibold")
                gt_area = ui.textarea(value=state["ground_truth"], on_change=lambda e: state.update({"ground_truth": e.value})).classes("w-full font-mono text-sm").props("rows=5")
                with ui.row().classes("items-center gap-4 mt-2"):
                    ui.button("Use Built-in 2-Min Script", on_click=lambda: (state.update({"ground_truth": PHONETIC_SCRIPT_TEXT}), setattr(gt_area, "value", PHONETIC_SCRIPT_TEXT))).props("outline")

            runs_container = ui.column().classes("w-full gap-3")

            def render_runs():
                runs_container.clear()
                with runs_container:
                    for idx, run in enumerate(state["runs"]):
                        with ui.card().classes("w-full p-4"):
                            with ui.row().classes("w-full items-center justify-between"):
                                ui.label(f"Test Run #{idx + 1}").classes("font-bold")
                                ui.button(icon="delete", color="negative", on_click=lambda _, rid=run["id"]: (state.update({"runs": [r for r in state["runs"] if r["id"] != rid]}), render_runs())).props("flat dense")
                            with ui.row().classes("w-full gap-3 mt-1 items-center"):
                                ui.input(label="STT Model", value=run["model"], on_change=lambda e, r=run: r.update({"model": e.value})).classes("flex-1")
                                ui.select(["Human", "Synthesized"], label="Channel", value=run["channel"], on_change=lambda e, r=run: r.update({"channel": e.value})).classes("w-40")
                                ui.input(label="Voice / Engine", value=run["voice"], autocomplete=PRESET_VOICES, on_change=lambda e, r=run: r.update({"voice": e.value})).classes("flex-1")
                                ui.number(label="Speed (WPM)", value=run["speed_wpm"], on_change=lambda e, r=run: r.update({"speed_wpm": int(e.value or 0)})).classes("w-32")
                            ui.textarea(label="STT Output Transcript", value=run["transcript"], on_change=lambda e, r=run: r.update({"transcript": e.value})).classes("w-full mt-2 font-mono text-sm").props("rows=3")

            render_runs()
            with ui.row().classes("w-full gap-3 mt-4 items-center"):
                ui.button("+ Add Human Run", on_click=lambda: (state["runs"].append({"id": str(uuid.uuid4()), "model": "Whisper Large-v3", "channel": "Human", "voice": "Human (Natural)", "speed_wpm": 150, "transcript": ""}), render_runs())).props("outline")
                ui.button("+ Add Synthesized Run", on_click=lambda: (state["runs"].append({"id": str(uuid.uuid4()), "model": "Whisper Large-v3", "channel": "Synthesized", "voice": "NVDA - eSpeak-NG", "speed_wpm": 300, "transcript": ""}), render_runs())).props("outline")
                ui.space()
                ui.button("Run Benchmark Analysis →", on_click=lambda: run_analysis_and_switch()).classes("px-6 font-bold")

        with ui.tab_panel(tab_script):
            with ui.card().classes("w-full p-6"):
                ui.label(PHONETIC_SCRIPT_TITLE).classes("text-xl font-bold mb-2")
                ui.markdown(PHONETIC_SCRIPT_TEXT.replace("\n\n", "\n\n")).classes("text-lg leading-relaxed my-4")

        results_area = ui.column().classes("w-full gap-4")
        with ui.tab_panel(tab_results):
            results_area.move(ui.column().classes("w-full"))

            def render_results():
                results_area.clear()
                df = state["summary_df"]
                if df.empty:
                    with results_area:
                        ui.label("No results yet.")
                    return
                with results_area:
                    ui.table.from_pandas(df).classes("w-full")
                    fig1 = style_latte_chart(px.bar(df, x="Model", y="WER (%)", color="Channel", barmode="group", title="WER (%) by Model"))
                    state["charts"]["wer_by_model"] = fig1
                    ui.plotly(fig1).classes("w-full h-96")

        with ui.tab_panel(tab_llm):
            with ui.card().classes("w-full p-4 gap-3"):
                ui.input(label="API Endpoint", value=state["llm_endpoint"], on_change=lambda e: state.update({"llm_endpoint": e.value})).classes("w-full")
                ui.input(label="Model Name", value=state["llm_model"], on_change=lambda e: state.update({"llm_model": e.value})).classes("w-full")
                llm_md = ui.markdown(state["llm_output"] or "*Run analysis to generate report...*").classes("w-full mt-4 p-4 rounded")

                async def trigger_llm():
                    if state["summary_df"].empty:
                        return ui.notify("Run benchmark analysis first!", type="warning")
                    res = await run_local_llm_analysis(state["llm_endpoint"], state["llm_model"], state["summary_df"], state["errors_df"], state["meta"])
                    state["llm_output"] = res
                    llm_md.content = res

                ui.button("Run Local LLM Analysis", on_click=trigger_llm)

        with ui.tab_panel(tab_export):
            with ui.card().classes("w-full p-6 gap-4"):
                ui.button("Download CSV", on_click=lambda: ui.download(state["summary_df"].to_csv(index=False).encode("utf-8"), "stt_summary.csv"))
                ui.button("Download JSON", on_click=lambda: ui.download(json.dumps({"summary": state["summary_df"].to_dict("records"), "llm_analysis": state["llm_output"]}, indent=2).encode("utf-8"), "stt_benchmark.json"))

    def run_analysis_and_switch():
        summary_df, errors_df, meta = analyze_runs(state["runs"], state["ground_truth"])
        state.update({"summary_df": summary_df, "errors_df": errors_df, "meta": meta})
        render_results()
        tabs.value = tab_results

_ALREADY_RUNNING = False

def main() -> None:
    global _ALREADY_RUNNING
    if _ALREADY_RUNNING:
        return
    _ALREADY_RUNNING = True
    port = int(os.getenv("STT_BENCHMARK_PORT", "9876"))
    build_ui()
    ui.run(title="STT Benchmark Suite", port=9876, reload=False)


if __name__ == "__main__":
    main()
