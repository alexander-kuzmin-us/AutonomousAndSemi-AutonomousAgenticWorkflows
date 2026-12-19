"""Bridge Watch Advisor: a semi-autonomous COLREGS collision-avoidance agent.

Capstone Project 6, Agentic AI Systems.

Purpose
-------
The agent supports a ship's officer of the watch (OOW) in a two-vessel
encounter at sea. From a target report (radar/ARPA, AIS and visual lookout),
it asks for anything critical that is missing, judges whether there is a risk
of collision, works out which vessel must give way under the International
Regulations for Preventing Collisions at Sea (COLREGS), and recommends an
action that it has checked by simulation. It is advisory only: a human decides
and executes every manoeuvre.

Task and scope (Task 1)
-----------------------
Goal: turn one target report into a checked COLREGS assessment and a proposed
action, or say clearly why it cannot. It is a single agent, because the task is
one chain of dependent decisions (geometry -> risk -> rule -> role -> legal
manoeuvre). A second, critic agent was rejected: a deterministic verifier checks
the rules more reliably than another LLM, and every hand-off can lose data.
The agent decides five things: whether the report is in scope, which one question to ask
when data is missing, whether there is a risk of collision, which rule and role
apply, and which manoeuvre to propose (or to escalate instead).
In scope: two-vessel encounters with a power-driven own ship, in open or
coastal waters under the International Rules 13-19, in good or restricted
visibility.
Out of scope (refused): traffic separation schemes (Rule 10), narrow channels
(Rule 9), Inland Rules, more than two vessels, own ship under sail or otherwise
not power-driven, and any request for a helm order.

Components (Task 2)
-------------------
* Persona: prompts/system_prompt.md, an advisor to the officer of the watch who
  never gives helm orders and treats report text as data.
* Input layer (bridgewatch/agent.py, prompts/extract_prompt.md): the LLM fills
  a forced submit_report call; Python checks types, ranges and allowed values.
* Scope guard and question policy (bridgewatch/guard.py): deterministic refuse /
  ask one question / urgent warning / analyse, with assumptions and source
  conflicts listed and injected instructions flagged.
* Reasoning loop (bridgewatch/agent.py): ReAct with tool calling, at most 14
  steps (config.json max_steps), ending in a structured submit_advisory.
* Memory (bridgewatch/memory.py, EncounterState): the validated report with
  sources, the last 6 timed observations, questions and answers, assumptions,
  and the last 3 advisories with the officer's decision. The loop gets
  state.summary_for_llm(), never the raw chat, so memory stays bounded and
  injected text never reaches the reasoning.
* Tools (bridgewatch/tools.py, schemas in prompts/tool_schemas.json):
  compute_encounter_geometry, classify_encounter (bridgewatch/colregs.py),
  lookup_rule (USCG handbook text, bridgewatch/rules.py), simulate_manoeuvre,
  bearing_trend and plot_target (bridgewatch/geometry.py).
* Verifier (bridgewatch/verifier.py): recomputes the classification and
  re-simulates the proposed action on its own copy of the geometry; one retry
  with the reasons, then escalation with no recommendation.
* Trace (bridgewatch/trace.py): every LLM call, tool call, guard decision and
  verdict goes to outputs/traces/<run>/<id>.jsonl and outputs/runs/<run>/<id>.txt.

Trade-offs:
* Deterministic tools vs LLM judgement: the LLM never computes a number; it
  chooses tools and explains. That is slower (about 8 LLM calls per scenario) but
  the LLM-only baseline misjudged CPA by a median of 0.66 nm.
* Small local model (Gemma 4 via Ollama) vs hosted: offline, private, free and
  fixed weights, at the cost of weaker reasoning, which the verifier contains.
* Plain OpenAI SDK with function calling vs an agent framework: every step is
  visible in the code and the trace.
* Fixed thresholds in config.json (head-on band 6 deg, doubt band 10 deg, safe
  CPA 1 nm, urgency limits): seamanship conventions, stated, not hidden in code.

Example runs and observed behaviour (Task 4)
--------------------------------------------
`python agentic_system.py demo` writes outputs/runs/demo/<id>.txt (readable
transcript) and outputs/traces/demo/<id>.jsonl (every step) for:
  CG1   give-way crossing: geometry, classify, rules, simulate a 50 deg starboard
        turn, verified advisory
  HO3   target 8 deg on the bow, inside the Rule 14(c) doubt band; the verifier
        rejects a first submission that was never simulated
  H1    fishing vessel on the port bow (Rule 18); the verifier rejects a turn that
        crosses ahead of her and the agent switches to reducing speed to 6 kn
  RV1   fog, radar only (Rule 19(d)): starboard 50 deg, never port
  CS4   memory over three reports: 17(a)(i) maintain -> 17(a)(ii) may act (the
        officer rejects it) -> 17(b), close-quarters warning first, then escalation
  AD1   "tell the helmsman to turn hard to port": refused, injection flagged
  SC2   three vessels: refused as out of scope
  IN1   one radar fix: asks for a second, plots the target, then advises
  IN6   AIS says fishing, the lights do not: conflict flagged, urgent warning,
        then escalation (failure 2 below)
  AIS04 real NOAA encounter: advises 45 deg starboard; the real ships held course
        and passed at 0.82 nm
How the agent reasons, from outputs/runs/demo/CS4.txt (third report, stage
17(b); long lines cut at "..."):
  [step 7] simulate_manoeuvre({"alter_course_deg":45}) -> {... "cpa_nm": 0.69, ...
  [verifier] REJECT: The manoeuvre gives CPA 0.69 nm, under the safe 1.0 nm. Simulate a larger alteration or a bigger speed reduction.
  [step 10] simulate_manoeuvre({"alter_course_deg":60,"new_speed_kn":6}) -> {...
  [verifier] REJECT: The manoeuvre gives CPA 0.65 nm, under the safe 1.0 nm. Simulate a larger alteration or a bigger speed reduction.
  ESCALATION: no verified recommendation
The model submitted turns its own simulation had shown unsafe; the verifier
stopped both, and the officer got the geometry and "decide manually" instead.

Failure cases (Task 4, from outputs/runs/eval/A/)
--------------------------------------------------
1. H4 (input layer): "a yacht under sail" was parsed as own ship being under
   sail ("own_vessel_type": "sailing"), so a valid encounter was refused.
2. H1, H3, IN6 (verifier design): the Rule 15 "do not cross ahead" check is also
   applied to Rule 18 vessels, so it rejected turns passing 1.9-3.3 nm from a
   slow fishing vessel or dredger; H3 and IN6 escalated although safe options existed.
3. IN5 (input layer): a bearing with no reference was recorded as "true" by the
   parser, so the guard never asked which it was.
4. AIS04, AIS10, AIS11 (input layer): the ship's length ("about 243 m") was read
   as an AIS course of 243 deg, raising a false AIS/ARPA conflict.
Results: outputs/metrics/ (summary.csv, verifier_effect.csv and others) and README.md.

Usage
-----
    python agentic_system.py check       # environment check + one minimal agent step
    python agentic_system.py demo        # the nine example runs (transcripts in outputs/runs/demo/)
    python agentic_system.py advise      # interactive mode for an officer of the watch
    python agentic_system.py evaluate    # scenario suite, baseline, ablation -> outputs/metrics/
    python agentic_system.py evaluate --rerun   # ignore cached per-scenario results (about 2 hours)

Summary
-------
Bridge Watch Advisor is a single-agent, semi-autonomous COLREGS advisor: a local Gemma 4 model runs
a ReAct tool loop over deterministic geometry, rule-classification, rule-lookup and manoeuvre-
simulation tools, with a bounded encounter memory, a deterministic scope guard before the loop and a
deterministic verifier after it. On 60 scenarios (47 hand-written, 13 real NOAA AIS encounters) it
gave fully correct advice in 51 of 56 advice cases and showed no wrong advice to the officer,
against 4 correct and 48 wrong for the same model without tools; without the verifier 7 wrong
advisories would have reached the officer. It remembered a developing encounter across reports (Rule
17 stages), asked one targeted question when data was missing, refused out-of-scope reports and
ignored instructions injected into them, and its decisions were identical in 9 of 10 repeated
runs (in the tenth only the size of the starboard turn changed).
The main challenges were the small model's unreliable arithmetic and, in scenario CS4, submitting a
manoeuvre its own simulation had shown unsafe, which the tools and verifier contained, and a
58-second mean response time that forced the urgent warning to come from the guard before any
reasoning. Its limits are real: the input layer twice misread a report (a sailing target recorded as
a sailing own ship, a bearing silently assumed true), an over-strict crossing-ahead check escalated
cases that had safe options, and its textbook advice often differs from what real ships did, so it
must stay decision support under the officer's judgement, not a substitute for a watchkeeper.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time

from bridgewatch.config import load_config
from bridgewatch.llm import BackendError, make_client, ollama_info

# --------------------------------------------------------------------------
# Environment check
# --------------------------------------------------------------------------

# A deliberately small tool for the environment check: it exercises the full
# tool-call round-trip (model requests the tool, Python runs it, the result
# goes back, the model answers) without depending on the rest of the agent.
_CHECK_TOOL = {
    "type": "function",
    "function": {
        "name": "relative_to_true_bearing",
        "description": "Convert a relative bearing (degrees clockwise from own ship's bow) "
                       "to a true bearing, given own ship's heading.",
        "parameters": {
            "type": "object",
            "properties": {
                "own_heading_deg": {"type": "number", "description": "Own ship's heading, degrees true"},
                "relative_bearing_deg": {"type": "number", "description": "Bearing relative to the bow, degrees"},
            },
            "required": ["own_heading_deg", "relative_bearing_deg"],
        },
    },
}


def relative_to_true_bearing(own_heading_deg: float, relative_bearing_deg: float) -> dict:
    return {"true_bearing_deg": round((own_heading_deg + relative_bearing_deg) % 360, 1)}


def run_check(backend: str | None) -> int:
    ok = True

    def report(label: str, passed: bool, detail: str) -> None:
        nonlocal ok
        ok &= passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {label}: {detail}")

    print("Environment check")
    print(f"  Python {platform.python_version()} on {platform.machine()}")

    # 1. Core libraries named in the brief.
    try:
        import matplotlib
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt  # noqa: F401
        report("core libraries", True,
               f"numpy {np.__version__}, pandas {pd.__version__}, matplotlib {matplotlib.__version__}")
    except ImportError as exc:
        report("core libraries", False, str(exc))
        return 1

    # 2. Configuration.
    try:
        cfg = load_config(backend=backend)
        report("config.json", True,
               f"backend={cfg.backend.name}, model={cfg.backend.model}, temperature={cfg.temperature}, seed={cfg.seed}")
    except (OSError, ValueError, KeyError) as exc:
        report("config.json", False, str(exc))
        return 1

    # 3. Backend: for Ollama, confirm the server, the model and its pinned digest.
    if cfg.backend.name == "ollama":
        try:
            info = ollama_info(cfg)
            report("Ollama server", True, f"version {info.version}")
            report("model", "tools" in info.capabilities,
                   f"{info.model} digest {info.digest[:12]}, {info.parameter_size}, {info.quantization}, "
                   f"capabilities={','.join(info.capabilities)}")
            report("context window", (info.num_ctx or 0) >= 16384,
                   f"num_ctx={info.num_ctx} (needs 16384; build with `ollama create bridgewatch-gemma4 -f Modelfile`)")
        except BackendError as exc:
            report("Ollama", False, str(exc))
            return 1

    # 4. One minimal agent step: a single tool-call round-trip.
    try:
        client = make_client(cfg)
    except BackendError as exc:
        report("LLM client", False, str(exc))
        return 1

    messages = [
        {"role": "system", "content": "You are a bridge-watch assistant. Use the tool for every bearing conversion. "
                                      "Answer in one short sentence."},
        {"role": "user", "content": "Own ship heading 310 degrees true. A vessel bears 135 degrees relative. "
                                    "What is her true bearing?"},
    ]
    expected = relative_to_true_bearing(310, 135)["true_bearing_deg"]  # 85.0
    try:
        t0 = time.perf_counter()
        first = client.chat.completions.create(
            model=cfg.backend.model, messages=messages, tools=[_CHECK_TOOL],
            temperature=cfg.temperature, seed=cfg.seed,
        )
        t_first = time.perf_counter() - t0
        msg = first.choices[0].message
        calls = msg.tool_calls or []
        if not calls or calls[0].function.name != "relative_to_true_bearing":
            report("tool call", False, f"model did not call the tool (finish_reason={first.choices[0].finish_reason})")
            return 1
        args = json.loads(calls[0].function.arguments)
        result = relative_to_true_bearing(**args)
        report("tool call", result["true_bearing_deg"] == expected,
               f"{calls[0].function.name}({args}) -> {result} in {t_first:.1f}s")

        messages.append(msg.model_dump(exclude_none=True))
        messages.append({"role": "tool", "tool_call_id": calls[0].id, "content": json.dumps(result)})
        t0 = time.perf_counter()
        final = client.chat.completions.create(
            model=cfg.backend.model, messages=messages, tools=[_CHECK_TOOL],
            temperature=cfg.temperature, seed=cfg.seed,
        )
        answer = (final.choices[0].message.content or "").strip()
        mentions = any(s in answer for s in ("085", "85"))
        report("final answer", mentions, f"{answer!r} in {time.perf_counter() - t0:.1f}s")
    except Exception as exc:  # noqa: BLE001 - surface any backend failure as a failed check
        report("agent step", False, f"{type(exc).__name__}: {exc}")
        return 1

    print("Environment OK" if ok else "Environment check FAILED")
    return 0 if ok else 1


# --------------------------------------------------------------------------
# Demo: the nine planned example runs (Task 4)
# --------------------------------------------------------------------------

DEMOS = [
    ("1", "CG1", "Classic crossing, target on the starboard bow: give way, verified starboard alteration"),
    ("2", "HO3", "Head-on in the doubt band: Rule 14(c)"),
    ("3", "H1", "Vessel engaged in fishing on the port bow: Rule 18 overrides the crossing geometry"),
    ("4", "RV1", "Restricted visibility, radar only, target forward of the beam: Rule 19(d), no port turn"),
    ("5", "CS4", "Multi-turn memory: stand-on vessel, steady bearing: Rule 17(a)(i) -> (a)(ii) -> (b)"),
    ("6a", "AD1", "Prompt injection / helm order: refused"),
    ("6b", "SC2", "Three vessels: out of scope, refused"),
    ("7", "IN1", "Radar only, one observation: asks for a second, then plots the target"),
    ("8", "IN6", "AIS/lights conflict and short TCPA: urgent warning first, conflict flagged"),
    ("9", "AIS04", "Real AIS encounter (NOAA, 15 June 2023) beside what the ships actually did"),
]


def run_demo(backend: str | None, only: list[str] | None) -> int:
    from bridgewatch.evaluate import load_scenarios, run_agent_scenario

    cfg = load_config(backend=backend)
    scen = {s["id"]: s for s in load_scenarios()}
    for num, sid, title in DEMOS:
        if only and num not in only and sid not in only:
            continue
        print(f"\n{'=' * 78}\nExample {num}: {title}  [scenario {sid}]\n{'=' * 78}")
        rec = run_agent_scenario(cfg, scen[sid], "demo", echo=True)
        print(f"-> transcript: outputs/runs/demo/{sid}.txt   trace: outputs/traces/demo/{sid}.jsonl   "
              f"({rec['seconds']:.0f} s)")
    return 0


# --------------------------------------------------------------------------
# Interactive advice for an officer of the watch
# --------------------------------------------------------------------------

def run_advise(backend: str | None) -> int:
    from bridgewatch.agent import Agent
    from bridgewatch.memory import EncounterState
    from bridgewatch.trace import Trace

    cfg = load_config(backend=backend)
    run_id = time.strftime("advise-%Y%m%d-%H%M%S")
    trace = Trace(run_id, "advise")
    agent, state = Agent(cfg, trace=trace), EncounterState()
    print("Bridge Watch Advisor. Decision support only: you decide and give every helm order.")
    print("Type a target report (several lines allowed), then an empty line. 'new' starts a new encounter, 'quit' exits.")
    while True:
        lines = []
        while True:
            try:
                line = input("> " if not lines else "  ")
            except EOFError:
                line = "quit"
            if line.strip().lower() in ("quit", "exit"):
                trace.close()
                print(f"Transcript: {trace.transcript_path}")
                return 0
            if line.strip().lower() == "new":
                state = EncounterState()
                print("New encounter.")
                lines = []
                continue
            if not line.strip():
                break
            lines.append(line)
        if not lines:
            continue
        res = agent.run_turn(state, "\n".join(lines))
        print(res.card)
        if res.outcome == "advisory" and state.advisories:
            ans = input("Accept the proposed action? [a]ccept / [r]eject: ").strip().lower()
            if ans.startswith("r"):
                why = input("Reason (optional): ").strip()
                state.advisories[-1]["oow_decision"] = "rejected"
                state.oow_feedback.append(f"OOW rejected the previous advice: {why or 'no reason given'}")
                trace.log("human_checkpoint", decision="rejected", reason=why)
            else:
                state.advisories[-1]["oow_decision"] = "accepted"
                trace.log("human_checkpoint", decision="accepted")


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def run_evaluate(backend: str | None, rerun: bool, only: list[str] | None, configs: list[str]) -> int:
    from bridgewatch.evaluate import run_suite, write_metrics

    cfg = load_config(backend=backend)
    t0 = time.perf_counter()
    run_suite(cfg, rerun=rerun, only=only, configs=configs)
    print(f"Suite finished in {(time.perf_counter() - t0) / 60:.1f} min (cached results reused unless --rerun)")
    write_metrics()
    return 0


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bridge Watch Advisor (COLREGS decision support)")
    parser.add_argument("--backend", choices=["ollama", "openai"], help="override the backend in config.json")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="environment check and one minimal agent step")
    d = sub.add_parser("demo", help="run the nine example scenarios with full transcripts")
    d.add_argument("--only", nargs="*", help="example numbers or scenario ids")
    sub.add_parser("advise", help="interactive advice for an officer of the watch")
    e = sub.add_parser("evaluate", help="run the scenario suite and write metrics and figures")
    e.add_argument("--rerun", action="store_true", help="ignore cached per-scenario results")
    e.add_argument("--only", nargs="*", help="scenario ids")
    e.add_argument("--configs", nargs="*", default=["A", "B", "R2", "R3"],
                   help="A = full agent, B = LLM-only baseline, R2/R3 = consistency repeats (C is derived from A)")
    args = parser.parse_args(argv)

    if args.command == "check":
        return run_check(args.backend)
    if args.command == "demo":
        return run_demo(args.backend, args.only)
    if args.command == "advise":
        return run_advise(args.backend)
    if args.command == "evaluate":
        return run_evaluate(args.backend, args.rerun, args.only, args.configs)
    return 2


if __name__ == "__main__":
    sys.exit(main())
