import io
import json
import uuid
import pandas as pd
import plotly.express as px
import plotly.io as pio
from nicegui import ui

from stt_benchmark.benchmark_core import analyze_runs, run_local_llm_analysis
from stt_benchmark.scripts import PHONETIC_SCRIPT_TEXT, PHONETIC_SCRIPT_TITLE

# CATPPUCCIN LATTE COLRO SCHEME
CATPPUCCIN_LATTE_CSS = """
<style>
  :root {
    --ctp-rosewater: #dc8a78;
    --ctp-flamingo: #dd7878;
    --ctp-pink: #ea76cb;
    --ctp-mauve: #8839ef;
    --ctp-red: #d20f39;
    --ctp-maroon: #e64553;
    --ctp-peach: #fe640b;
    --ctp-yellow: #df8e1d;
    --ctp-green: #40a02b;
    --ctp-teal: #179299;
    --ctp-sky: #04a5e5;
    --ctp-sapphire: #209fb5;
    --ctp-blue: #1e66f5;
    --ctp-lavender: #7287fd;
    --ctp-text: #4c4f69;
    --ctp-subtext1: #5c5f77;
    --ctp-subtext0: #6c6f85;
    --ctp-overlay2: #7c7f93;
    --ctp-overlay1: #8c8fa1;
    --ctp-overlay0: #9ca0b0;
    --ctp-surface2: #acb0be;
    --ctp-surface1: #bcc0cc;
    --ctp-surface0: #ccd0da;
    --ctp-base: #eff1f5;
    --ctp-mantle: #e6e9ef;
    --ctp-crust: #dce0e8;
  }

  body, .q-page, .q-page-container {
    background-color: var(--ctp-base) !important;
    color: var(--ctp-text) !important;
  }

  .q-header {
    background-color: var(--ctp-mantle) !important;
    color: var(--ctp-text) !important;
    border-bottom: 1px solid var(--ctp-surface0);
  }

  .q-tabs {
    background-color: var(--ctp-crust) !important;
    color: var(--ctp-subtext1) !important;
  }

  .q-tab--active {
    color: var(--ctp-mauve) !important;
  }

  .q-card {
    background-color: var(--ctp-mantle) !important;
    color: var(--ctp-text) !important;
    border: 1px solid var(--ctp-surface0);
    box-shadow: 0 2px 6px rgba(76, 79, 105, 0.08) !important;
  }

  .q-table__container {
    background-color: var(--ctp-mantle) !important;
    color: var(--ctp-text) !important;
    border: 1px solid var(--ctp-surface0);
  }

  .q-table thead tr {
    background-color: var(--ctp-surface0) !important;
    color: var(--ctp-text) !important;
  }

  .q-field__control {
    background-color: var(--ctp-base) !important;
    color: var(--ctp-text) !important;
  }

  .q-field__label, .q-field__native {
    color: var(--ctp-text) !important;
  }

  pre, code {
    background-color: var(--ctp-crust) !important;
    color: var(--ctp-text) !important;
  }
</style>
"""
# Preset voices matching your workflow
PRESET_VOICES = [
    "Human (Natural)",
    "JAWS - Eloquence (Reed)",
    "Vocalizer Expressive",
    "Windows OneCore (Narrator)",
    "NVDA - eSpeak-NG",
    "NVDA - RHVoice",
    "OpenEVV / Custom TTS",
]

# App state
state = {
    "ground_truth": PHONETIC_SCRIPT_TEXT,
    "runs": [
        {
            "id": str(uuid.uuid4()),
            "model": "Whisper Large-v3",
            "channel": "Human",
            "voice": "Human (Natural)",
            "speed_wpm": 150,
            "transcript": "",
        },
        {
            "id": str(uuid.uuid4()),
            "model": "Whisper Large-v3",
            "channel": "Synthesized",
            "voice": "JAWS - Eloquence (Reed)",
            "speed_wpm": 300,
            "transcript": "",
        },
    ],
    "summary_df": pd.DataFrame(),
    "errors_df": pd.DataFrame(),
    "meta": {},
    "llm_endpoint": "http://localhost:11434/api/chat",
    "llm_model": "llama3.1",
    "llm_output": "",
    "charts": {},
}


def build_ui():
    ui.add_head_html(CATPPUCCIN_LATTE_CSS)
    ui.colors(
        primary="#1e66f5",   # Latte Blue
        secondary="#8839ef", # Latte Mauve
        accent="#179299",    # Latte Teal
        positive="#40a02b",  # Latte Green
        negative="#d20f39",  # Latte Red
        warning="#df8e1d",   # Latte Yellow
        info="#04a5e5",      # Latte Sky
        dark="#4c4f69",      # Latte Text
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

        # ---------------------------------------------------------------------
        # TAB 1: FLEXIBLE DATA & INPUTS
        # ---------------------------------------------------------------------
        with ui.tab_panel(tab_setup):
            with ui.card().classes("w-full mb-4 p-4"):
                ui.label("Ground Truth Transcript").classes("text-lg font-semibold")
                gt_area = ui.textarea(
                    label="Paste your verified ground truth here",
                    value=state["ground_truth"],
                    on_change=lambda e: state.update({"ground_truth": e.value}),
                ).classes("w-full font-mono text-sm").props("rows=5")

                def load_gt_file(e):
                    text = e.content.read().decode("utf-8", errors="replace")
                    state["ground_truth"] = text
                    gt_area.value = text
                    ui.notify(f"Loaded ground truth from {e.name}")

                with ui.row().classes("items-center gap-4 mt-2"):
                    ui.upload(
                        label="Upload Ground Truth (.txt)",
                        auto_upload=True,
                        on_upload=load_gt_file,
                    ).props("accept=.txt flat bordered")
                    ui.button(
                        "Use Built-in 2-Min Script",
                        on_click=lambda: (
                            state.update({"ground_truth": PHONETIC_SCRIPT_TEXT}),
                            setattr(gt_area, "value", PHONETIC_SCRIPT_TEXT),
                        ),
                    ).props("outline")

            runs_container = ui.column().classes("w-full gap-3")

            def render_runs():
                runs_container.clear()
                with runs_container:
                    for idx, run in enumerate(state["runs"]):
                        with ui.card().classes("w-full p-4 border-l-4 " + (
                            "border-blue-500" if run["channel"] == "Human" else "border-emerald-500"
                        )):
                            with ui.row().classes("w-full items-center justify-between gap-3"):
                                ui.label(f"Test Run #{idx + 1}").classes("font-bold text-slate-700")
                                ui.button(
                                    icon="delete",
                                    color="negative",
                                    on_click=lambda _, rid=run["id"]: remove_run(rid),
                                ).props("flat dense")

                            with ui.row().classes("w-full gap-3 mt-1 items-center"):
                                ui.input(
                                    label="STT Model (e.g. Whisper v3, Parakeet, Gemini)",
                                    value=run["model"],
                                    on_change=lambda e, r=run: r.update({"model": e.value}),
                                ).classes("flex-1")

                                ui.select(
                                    ["Human", "Synthesized"],
                                    label="Channel",
                                    value=run["channel"],
                                    on_change=lambda e, r=run: (r.update({"channel": e.value}), render_runs()),
                                ).classes("w-40")

                                ui.input(
                                    label="Voice / Engine",
                                    value=run["voice"],
                                    autocomplete=PRESET_VOICES,
                                    on_change=lambda e, r=run: r.update({"voice": e.value}),
                                ).classes("flex-1")

                                ui.number(
                                    label="Speed (WPM)",
                                    value=run["speed_wpm"],
                                    on_change=lambda e, r=run: r.update({"speed_wpm": int(e.value or 0)}),
                                ).classes("w-32")

                            tx_area = ui.textarea(
                                label="STT Output Transcript",
                                value=run["transcript"],
                                on_change=lambda e, r=run: r.update({"transcript": e.value}),
                            ).classes("w-full mt-2 font-mono text-sm").props("rows=3")

                            def make_upload_handler(r, area):
                                def handler(e):
                                    txt = e.content.read().decode("utf-8", errors="replace")
                                    r["transcript"] = txt
                                    area.value = txt
                                    ui.notify(f"Loaded transcript for {r['model']} ({r['voice']})")
                                return handler

                            ui.upload(
                                label="Upload Transcript (.txt)",
                                auto_upload=True,
                                on_upload=make_upload_handler(run, tx_area),
                            ).props("accept=.txt flat dense")

            def add_run(channel="Synthesized", voice="JAWS - Eloquence (Reed)", wpm=300):
                state["runs"].append({
                    "id": str(uuid.uuid4()),
                    "model": state["runs"][-1]["model"] if state["runs"] else "Whisper Large-v3",
                    "channel": channel,
                    "voice": voice,
                    "speed_wpm": wpm,
                    "transcript": "",
                })
                render_runs()

            def add_speed_sweep():
                base_model = state["runs"][-1]["model"] if state["runs"] else "Whisper Large-v3"
                for wpm in [180, 250, 350, 450, 550]:
                    state["runs"].append({
                        "id": str(uuid.uuid4()),
                        "model": base_model,
                        "channel": "Synthesized",
                        "voice": "JAWS - Eloquence (Reed)",
                        "speed_wpm": wpm,
                        "transcript": "",
                    })
                render_runs()
                ui.notify("Added 5 Eloquence speed sweep slots (180–550 WPM)")

            def remove_run(rid):
                state["runs"] = [r for r in state["runs"] if r["id"] != rid]
                render_runs()

            render_runs()

            with ui.row().classes("w-full gap-3 mt-4 items-center"):
                ui.button("+ Add Human Run", on_click=lambda: add_run("Human", "Human (Natural)", 150)).props("outline")
                ui.button("+ Add Synthesized Run", on_click=lambda: add_run("Synthesized", "NVDA - eSpeak-NG", 300)).props("outline")
                ui.button("+ Add Rate Sweep (180–550 WPM)", on_click=add_speed_sweep).props("outline color=secondary")
                ui.space()
                ui.button("Run Benchmark Analysis →", on_click=lambda: run_analysis_and_switch()).classes("px-6 font-bold")

        # ---------------------------------------------------------------------
        # TAB 2: 2-MINUTE PHONETIC SCRIPT
        # ---------------------------------------------------------------------
        with ui.tab_panel(tab_script):
            with ui.card().classes("w-full p-6"):
                ui.label(PHONETIC_SCRIPT_TITLE).classes("text-xl font-bold mb-2")
                ui.label(
                    "Covers all standard US English phonemes (plosives, fricatives, affricates, diphthongs), "
                    "plus screen-reader-relevant acronyms and technical terms. Read naturally (~2 min) and run "
                    "through each screen reader voice (Eloquence, Vocalizer Expressive, OneCore, eSpeak-NG, RHVoice)."
                ).classes("text-sm text-slate-600 mb-4")
                ui.separator()
                ui.markdown(PHONETIC_SCRIPT_TEXT.replace("\n\n", "\n\n")).classes("text-lg leading-relaxed my-4")
                ui.button(
                    "Copy Script into Ground Truth",
                    on_click=lambda: (
                        state.update({"ground_truth": PHONETIC_SCRIPT_TEXT}),
                        setattr(gt_area, "value", PHONETIC_SCRIPT_TEXT),
                        ui.notify("Copied 2-minute script to Ground Truth!"),
                    ),
                )

        # # ---------------------------------------------------------------------
        # TAB 3: RESULTS & GRAPHS
        # ---------------------------------------------------------------------
        with ui.tab_panel(tab_results):
            results_area = ui.column().classes("w-full gap-4")

            def render_results():
                results_area.clear()
                df = state["summary_df"]
                deltas_df = state["meta"].get("deltas_df", pd.DataFrame())

                if df.empty:
                    with results_area:
                        ui.label("No results yet. Add transcripts in Tab 1 and click 'Run Benchmark Analysis'.").classes("text-slate-500")
                    return

                def style_latte_chart(fig):
                    fig.update_layout(
                        paper_bgcolor="#e6e9ef",  # Mantle
                        plot_bgcolor="#eff1f5",   # Base
                        font_color="#4c4f69",     # Text
                        colorway=["#1e66f5", "#8839ef", "#40a02b", "#fe640b", "#179299", "#d20f39"],
                    )
                    fig.update_xaxes(gridcolor="#ccd0da", linecolor="#bcc0cc")
                    fig.update_yaxes(gridcolor="#ccd0da", linecolor="#bcc0cc")
                    return fig
                def style_latte_chart(fig):
                    fig.update_layout(
                        paper_bgcolor="#e6e9ef",  # Mantle
                        plot_bgcolor="#eff1f5",   # Base
                        font_color="#4c4f69",     # Text
                        colorway=["#1e66f5", "#8839ef", "#40a02b", "#fe640b", "#179299", "#d20f39"],
                    )
                    fig.update_xaxes(gridcolor="#ccd0da", linecolor="#bcc0cc")
                    fig.update_yaxes(gridcolor="#ccd0da", linecolor="#bcc0cc")
                    return fig

                with results_area:
                    ui.label("Summary Metrics (All Runs)").classes("text-lg font-bold")
                    ui.table.from_pandas(df).classes("w-full")

                    if not deltas_df.empty:
                        ui.label("Human vs. Synthesized Error Rate Delta (Per STT Model)").classes("text-lg font-bold mt-4")
                        ui.table.from_pandas(deltas_df).classes("w-full")

                    # Chart 1: Human vs. Synthesized WER by Model
                    fig1 = px.bar(
                        df,
                        x="Model",
                        y="WER (%)",
                        color="Channel",
                        barmode="group",
                        title="Word Error Rate (%): Human vs. Synthesized by STT Model",
                        text="WER (%)",
                        hover_data=["Voice / Speaker", "Speed (WPM)"],
                    )
                    fig1 = style_latte_chart(fig1)  # <-- APPLY TO fig1
                    state["charts"]["wer_by_model"] = fig1
                    ui.plotly(fig1).classes("w-full h-96")

                    # Chart 2: Voice Comparison
                    fig2 = px.bar(
                        df,
                        x="Voice / Speaker",
                        y="WER (%)",
                        color="Model",
                        barmode="group",
                        title="Voice / Engine Comparison (Lower is Better)",
                        text="WER (%)",
                    )
                    fig2 = style_latte_chart(fig2)  # <-- APPLY TO fig2
                    state["charts"]["wer_by_voice"] = fig2
                    ui.plotly(fig2).classes("w-full h-96")

                    # Chart 3: Speed Sweep Curve (if numeric WPM exists)
                    synth_df = df[df["Channel"] == "Synthesized"].copy()
                    if len(synth_df["Speed (WPM)"].unique()) > 1:
                        synth_df = synth_df.sort_values("Speed (WPM)")
                        fig3 = px.line(
                            synth_df,
                            x="Speed (WPM)",
                            y="WER (%)",
                            color="Voice / Speaker",
                            line_dash="Model",
                            markers=True,
                            title="Screen Reader Speech Rate Sweep: WPM vs. WER (%)",
                        )
                        fig3 = style_latte_chart(fig3)  # <-- APPLY TO fig3
                        state["charts"]["rate_sweep"] = fig3
                        ui.plotly(fig3).classes("w-full h-96")

                    # Phoneme Breakdown
                    with ui.row().classes("w-full gap-4 mt-2"):
                        with ui.card().classes("flex-1 p-4"):
                            ui.label("Top Error-Prone Phonemes (Human)").classes("font-bold")
                            hp = state["meta"].get("human_phonemes", [])
                            ui.label(", ".join([f"/{p}/ ({c})" for p, c in hp]) if hp else "None / install pronouncing")
                        with ui.card().classes("flex-1 p-4"):
                            ui.label("Top Error-Prone Phonemes (Synthesized)").classes("font-bold")
                            sp = state["meta"].get("synth_phonemes", [])
                            ui.label(", ".join([f"/{p}/ ({c})" for p, c in sp]) if sp else "None / install pronouncing")

                    if not state["errors_df"].empty:
                        ui.label("Word-Level Error Breakdown").classes("text-lg font-bold mt-4")
                        ui.table.from_pandas(state["errors_df"]).classes("w-full")

        # ---------------------------------------------------------------------
        # TAB 4: LOCAL LLM PHONEME ANALYSIS
        # ---------------------------------------------------------------------
        with ui.tab_panel(tab_llm):
            with ui.card().classes("w-full p-4 gap-3"):
                ui.label("Local LLM Phoneme & Acoustic Error Analyst").classes("text-lg font-bold")
                ui.label(
                    "Connect to Ollama (http://localhost:11434/api/chat) or any OpenAI-compatible local server "
                    "(e.g., LM Studio at http://localhost:1234/v1/chat/completions)."
                ).classes("text-sm text-slate-600")

                with ui.row().classes("w-full gap-4"):
                    ui.input(
                        label="API Endpoint",
                        value=state["llm_endpoint"],
                        on_change=lambda e: state.update({"llm_endpoint": e.value}),
                    ).classes("flex-1")
                    ui.input(
                        label="Model Name",
                        value=state["llm_model"],
                        on_change=lambda e: state.update({"llm_model": e.value}),
                    ).classes("w-64")

                llm_md = ui.markdown(state["llm_output"] or "*Run analysis to generate report...*").classes("w-full mt-4 p-4 rounded")

                async def trigger_llm():
                    if state["summary_df"].empty:
                        ui.notify("Run the benchmark analysis first (Tab 1)!", type="warning")
                        return
                    llm_md.content = "⏳ *Analyzing phonemes and errors with local LLM...*"
                    try:
                        res = await run_local_llm_analysis(
                            state["llm_endpoint"],
                            state["llm_model"],
                            state["summary_df"],
                            state["errors_df"],
                            state["meta"],
                        )
                        state["llm_output"] = res
                        llm_md.content = res
                    except Exception as ex:
                        llm_md.content = f"**Error connecting to local LLM:** `{ex}`"

                ui.button("Run Local LLM Analysis", on_click=trigger_llm).classes("mt-2")

        # ---------------------------------------------------------------------
        # TAB 5: MULTI-FORMAT EXPORTS
        # ---------------------------------------------------------------------
        with ui.tab_panel(tab_export):
            with ui.card().classes("w-full p-6 gap-4"):
                ui.label("Export Results & Charts").classes("text-lg font-bold")

                def dl_csv():
                    if state["summary_df"].empty:
                        return ui.notify("No results to export", type="warning")
                    ui.download(state["summary_df"].to_csv(index=False).encode("utf-8"), "stt_summary.csv")

                def dl_json():
                    if state["summary_df"].empty:
                        return ui.notify("No results to export", type="warning")
                    payload = {
                        "summary": state["summary_df"].to_dict("records"),
                        "deltas": state["meta"].get("deltas_df", pd.DataFrame()).to_dict("records"),
                        "errors": state["errors_df"].to_dict("records"),
                        "llm_analysis": state["llm_output"],
                    }
                    ui.download(json.dumps(payload, indent=2).encode("utf-8"), "stt_benchmark.json")

                def dl_excel():
                    if state["summary_df"].empty:
                        return ui.notify("No results to export", type="warning")
                    buf = io.BytesIO()
                    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                        state["summary_df"].to_excel(writer, sheet_name="Summary", index=False)
                        if not state["meta"].get("deltas_df", pd.DataFrame()).empty:
                            state["meta"]["deltas_df"].to_excel(writer, sheet_name="Human_vs_Synth", index=False)
                        if not state["errors_df"].empty:
                            state["errors_df"].to_excel(writer, sheet_name="Word_Errors", index=False)
                    ui.download(buf.getvalue(), "stt_benchmark.xlsx")

                def dl_html_report():
                    if not state["charts"]:
                        return ui.notify("Run analysis first to generate charts", type="warning")
                    parts = [
                        "<html><head><title>STT Benchmark Report</title></head><body style='font-family:sans-serif;padding:20px'>",
                        "<h1>STT Benchmark Report</h1>",
                        "<h2>Summary Metrics</h2>",
                        state["summary_df"].to_html(index=False),
                    ]
                    for fig in state["charts"].values():
                        parts.append(pio.to_html(fig, full_html=False, include_plotlyjs="cdn"))
                    if state["llm_output"]:
                        parts.append(f"<h2>Local LLM Analysis</h2><pre>{state['llm_output']}</pre>")
                    parts.append("</body></html>")
                    ui.download("".join(parts).encode("utf-8"), "stt_report.html")

                def dl_png():
                    if "wer_by_model" not in state["charts"]:
                        return ui.notify("Run analysis first to generate charts", type="warning")
                    try:
                        img_bytes = pio.to_image(state["charts"]["wer_by_model"], format="png", width=1100, height=550)
                        ui.download(img_bytes, "wer_by_model.png")
                    except Exception as ex:
                        ui.notify(f"PNG export needs kaleido: {ex}", type="negative")

                with ui.row().classes("gap-3 flex-wrap"):
                    ui.button("Download CSV", on_click=dl_csv, icon="table_chart")
                    ui.button("Download Excel (.xlsx)", on_click=dl_excel, icon="grid_on")
                    ui.button("Download JSON", on_click=dl_json, icon="data_object")
                    ui.button("Download HTML Report (with Graphs)", on_click=dl_html_report, icon="web")
                    ui.button("Download Chart PNG", on_click=dl_png, icon="image")

    def run_analysis_and_switch():
        if not state["ground_truth"].strip():
            ui.notify("Please enter Ground Truth text first!", type="warning")
            return
        summary_df, errors_df, meta = analyze_runs(state["runs"], state["ground_truth"])
        state["summary_df"] = summary_df
        state["errors_df"] = errors_df
        state["meta"] = meta
        render_results()
        tabs.value = tab_results
        ui.notify("Benchmark analysis complete!")


def main() -> None:
    build_ui()
    ui.run(title="STT Benchmark Suite", port=9876, reload=False)


if __name__ == "__main__":
    main()