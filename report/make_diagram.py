"""Draw the architecture diagram (Figure 1) with Matplotlib.

Shows the components, the reasoning flow, memory and tools: the officer and the
bridge sensors, the input layer, the scope guard with its four outcomes, the
ReAct loop with its tools and memory, the verifier with retry/escalate, the
advisory card and human checkpoint, and the trace logger that records every step.

Usage:  python report/make_diagram.py   ->  outputs/figures/fig1_architecture.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "outputs" / "figures" / "fig1_architecture.png"

C_HUMAN, C_LLM, C_DET, C_MEM, C_LOG = "#f3e3c7", "#cfe0ef", "#e4ecd9", "#ecdff0", "#eeeeee"


def box(ax, x, y, w, h, title, body="", color="#ffffff", bold=True, fs=8.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                linewidth=1.0, edgecolor="#333333", facecolor=color))
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=fs + 0.6,
            fontweight="bold" if bold else "normal")
    if body:
        ax.text(x + w / 2, y + h - 0.52, body, ha="center", va="top", fontsize=fs - 0.6, linespacing=1.25)


def arrow(ax, a, b, text="", rad=0.0, color="#333333", style="-|>", ls="-", fs=7.2, offset=(0, 0.12)):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, linewidth=1.0, color=color,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2 + offset[0], (a[1] + b[1]) / 2 + offset[1], text, ha="center", va="bottom",
                fontsize=fs, color=color)


def path_arrow(ax, pts, text="", color="#333333", text_at=None, fs=7.2):
    """Right-angled arrow through the gaps between boxes."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, linewidth=1.0)
    arrow(ax, pts[-2], pts[-1], color=color)
    if text:
        ax.text(*text_at, text, ha="center", va="bottom", fontsize=fs, color=color)


def main() -> None:
    fig, ax = plt.subplots(figsize=(12, 7.4))
    ax.set_xlim(0, 24)
    ax.set_ylim(-0.9, 15.0)
    ax.axis("off")

    # Row 1: officer and sources -> input layer -> guard
    box(ax, 0.3, 11.9, 4.4, 2.4, "Officer of the watch", "target report from\nradar/ARPA, AIS and\nvisual look-out\n(structured or free text)", C_HUMAN)
    box(ax, 6.0, 11.9, 4.6, 2.4, "Input layer", "LLM: forced submit_report call\n(thinking off)\nPython: types, ranges, enums;\nmerge into memory", C_LLM)
    box(ax, 12.0, 11.9, 5.4, 2.4, "Scope guard + question policy", "deterministic: scope, minimum data,\nplausibility, source conflicts, urgency;\nassumptions listed, injection flagged", C_DET)
    box(ax, 18.8, 11.9, 4.9, 2.4, "Guard outcomes", "refuse (out of scope)\nask ONE question\nurgent warning first\nanalyse", C_DET)
    arrow(ax, (4.7, 13.1), (6.0, 13.1))
    arrow(ax, (10.6, 13.1), (12.0, 13.1))
    arrow(ax, (17.4, 13.1), (18.8, 13.1))
    path_arrow(ax, [(21.25, 14.3), (21.25, 14.75), (2.5, 14.75), (2.5, 14.3)],
               "question or refusal goes back to the officer", color="#8a5a00", text_at=(11.8, 14.8))

    # Row 2: memory, reasoning loop, tools
    box(ax, 0.3, 6.9, 4.4, 3.6, "Memory (bounded)",
        "EncounterState:\nreport + sources\nlast 6 observations\nquestions, answers,\nassumptions, conflicts\nlast 3 advisories + OOW decision", C_MEM)
    box(ax, 6.0, 6.9, 7.6, 3.6, "Reasoning loop (ReAct)",
        "Gemma 4 8B, local via Ollama\nOpenAI Chat Completions + tool calling\n"
        "temperature 0, seed 7, thinking 'low'\nthink -> call tool -> observe -> repeat\n"
        "max 14 steps, then degraded mode\nsees validated state, never raw text", C_LLM)
    box(ax, 15.0, 6.9, 8.7, 3.6, "Tools (deterministic Python)",
        "compute_encounter_geometry: CPA, TCPA, aspect\n"
        "classify_encounter: Rules 13-19 precedence\n"
        "lookup_rule: USCG handbook text only\n"
        "simulate_manoeuvre: new CPA, crosses ahead?\n"
        "bearing_trend (Rule 7(d)); plot_target (2+ fixes)\n"
        "every call validated; bad calls returned as errors", C_DET)
    path_arrow(ax, [(21.25, 11.9), (21.25, 11.2), (11.0, 11.2), (11.0, 10.5)], "analyse / urgent",
               text_at=(16.0, 11.25))
    path_arrow(ax, [(8.3, 11.9), (8.3, 11.5), (2.5, 11.5), (2.5, 10.5)], "validated report", text_at=(5.4, 11.55))
    arrow(ax, (13.6, 9.0), (15.0, 9.0), "tool call")
    arrow(ax, (15.0, 8.0), (13.6, 8.0), "result", offset=(0, -0.42))
    arrow(ax, (6.0, 8.5), (4.7, 8.5), "", style="<|-|>")
    ax.text(5.35, 8.7, "state\nsummary", ha="center", fontsize=7)

    # Row 3: trace, verifier, advisory, escalation
    box(ax, 0.3, 1.0, 4.4, 3.2, "Trace logger", "JSONL trace + transcript:\nevery LLM call, tool call,\nguard and verifier verdict\n(outputs/traces, outputs/runs)", C_LOG)
    box(ax, 6.0, 1.0, 7.6, 3.2, "Verifier (deterministic)",
        "type/role vs classifier; action allowed?\nre-simulate: CPA >= 1 nm, readily apparent,\n"
        "no crossing ahead (R15), no port turn (R17c/19d);\nmanoeuvre simulated by the agent?\n"
        "cited rules retrieved? advisory wording?", C_DET)
    box(ax, 15.0, 1.0, 4.6, 3.2, "Advisory card", "numbers from tools only;\nrules quoted with page;\nassumptions, conflicts,\nconfidence, escalation", C_HUMAN)
    box(ax, 20.6, 1.0, 3.1, 3.2, "Escalation", "geometry only,\nno action;\ndecide manually,\ncall the master", "#f6d5d0")
    arrow(ax, (10.2, 6.9), (10.2, 4.2), "submit_advisory", offset=(1.0, 0.55))
    arrow(ax, (7.6, 4.2), (7.6, 6.9), "rejected + reasons\n(one retry)", color="#a33", offset=(-1.25, 0.45))
    arrow(ax, (13.6, 2.9), (15.0, 2.9), "pass")
    path_arrow(ax, [(12.6, 1.0), (12.6, 0.45), (22.15, 0.45), (22.15, 1.0)], "fails twice or step budget spent",
               color="#a33", text_at=(17.3, 0.5))
    path_arrow(ax, [(17.3, 4.2), (17.3, 4.85), (2.5, 4.85), (2.5, 6.9)],
               "human checkpoint: OOW accepts or rejects -> memory",
               color="#8a5a00", text_at=(15.0, 4.9))
    arrow(ax, (6.0, 2.2), (4.7, 2.2), "", ls="--", color="#777777")
    ax.text(5.35, 2.45, "logs\nall steps", ha="center", fontsize=7, color="#555555")

    # legend
    for i, (c, lbl) in enumerate([(C_LLM, "LLM (Gemma 4)"), (C_DET, "deterministic code"), (C_MEM, "memory"),
                                  (C_HUMAN, "human / output"), (C_LOG, "logging")]):
        ax.add_patch(FancyBboxPatch((3.0 + i * 3.9, -0.7), 0.45, 0.35, boxstyle="round,pad=0.01", facecolor=c,
                                    edgecolor="#333"))
        ax.text(3.6 + i * 3.9, -0.53, lbl, va="center", fontsize=7.5)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT, dpi=200)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
