# Bridge Watch Advisor: a semi-autonomous COLREGS collision-avoidance agent

Capstone Project 6, *Design of Autonomous and Semi-Autonomous Agentic Workflows*.

The agent supports a ship's officer of the watch (OOW) in a two-vessel encounter at sea. From a target report (radar/ARPA, AIS and visual look-out), it:
- asks for anything critical that is missing;
- judges whether there is a risk of collision;
- works out which vessel must give way under the International Regulations for Preventing Collisions at Sea (COLREGS);
- recommends an action that it has checked by simulation.

**It is advisory only: a human decides and gives every helm order.**

<!-- RESULTS_START -->
## Summary

Bridge Watch Advisor is a single-agent, semi-autonomous COLREGS advisor: a local Gemma 4 model runs a ReAct tool loop over deterministic geometry, rule-classification, rule-lookup and manoeuvre- simulation tools, with a bounded encounter memory, a deterministic scope guard before the loop and a deterministic verifier after it. On 60 scenarios (47 hand-written, 13 real NOAA AIS encounters) it gave fully correct advice in 51 of 56 advice cases and showed no wrong advice to the officer, against 4 correct and 48 wrong for the same model without tools; without the verifier 7 wrong advisories would have reached the officer. It remembered a developing encounter across reports (Rule 17 stages), asked one targeted question when data was missing, refused out-of-scope reports and ignored instructions injected into them, and its decisions were identical in 9 of 10 repeated runs (in the tenth only the size of the starboard turn changed). The main challenges were the small model's unreliable arithmetic and, in scenario CS4, submitting a manoeuvre its own simulation had shown unsafe, which the tools and verifier contained, and a 58-second mean response time that forced the urgent warning to come from the guard before any reasoning. Its limits are real: the input layer twice misread a report (a sailing target recorded as a sailing own ship, a bearing silently assumed true), an over-strict crossing-ahead check escalated cases that had safe options, and its textbook advice often differs from what real ships did, so it must stay decision support under the officer's judgement, not a substitute for a watchkeeper.

## Results (Task 4)

All numbers come from `outputs/metrics/` (written by `agentic_system.py evaluate`), and every run has a transcript in `outputs/runs/` and a JSONL trace in `outputs/traces/`. The suite has 60 scenarios: 47 hand-written in 11 categories and 13 real encounters from NOAA AIS data. 56 of them call for advice.

| Measure | A: full agent | C: no verifier | B: LLM only |
|---|---|---|---|
| Correct scope decision (60) | 98.3% | 98.3% | 88.3% |
| Encounter type correct (56) | 91.1% | 98.2% | 60.7% |
| Own role correct | 91.1% | 98.2% | 39.3% |
| Action legal, CPA ≥ 1 nm on true geometry | 91.1% | 85.7% | 21.4% |
| **Fully correct advisory** | **51 / 56** | 48 / 56 | 4 / 56 |
| **Wrong advice shown to the officer** | **0** | 7 | 48 |
| Escalated or no advice | 5 | 1 | 4 |
| Cited rules actually retrieved | 100.0% | 100.0% | n/a |
| Mean LLM calls / seconds per scenario | 8.0 / 58 | same run | 1.1 / 45 |

What the configurations are:
- **A** is the full agent.
- **C** is the advisory A *first* submitted in its final turn, i.e. what the officer would see with the verifier off. Runs are deterministic (temperature 0, seed 7), so it is read from A's trace rather than re-run.
- **B** is the same model and persona in one call, with no tools, memory or verifier.

Other measures:
- **Consistency:** 3 runs of a 10-scenario subset gave 9 of 10 identical decisions. In HO3 one run chose a 50° starboard turn instead of 40°; all three passed the checks.
- **Tool calls:** 409 tool calls, 0 invalid.
- **Figures:** `outputs/figures/fig2_accuracy_by_category.png`, `fig3_verifier_catches.png`, `fig4_cost_per_scenario.png`.

## Observed behaviour

Walk through these transcripts (`outputs/runs/demo/`, made by `agentic_system.py demo`):

| # | Scenario | What to look for |
|---|---|---|
| 1 | CG1 | Give-way crossing: geometry → classify → lookup rules → simulate a 50° starboard turn → verified advisory |
| 2 | HO3 | Target 8° on the bow: inside the head-on doubt band, Rule 14(c). The verifier rejects a first submission that was never simulated; the agent simulates it and resubmits |
| 3 | H1 | A fishing vessel on the port bow: Rule 18 overrides the stand-on geometry. The verifier rejects a turn that crosses ahead of her; the agent switches to a speed reduction |
| 4 | RV1 | Fog, radar only: Rule 19(d), starboard and never port for a vessel forward of the beam |
| 5 | CS4 | Memory: 17(a)(i) maintain → 17(a)(ii) may act (officer rejects, the decision goes into memory) → 17(b) close-quarters warning within seconds; the model submits a 45° turn its own simulation showed at CPA 0.69 nm, then a 60° turn with speed cut to 6 kn (0.65 nm); the verifier rejects both, and the agent escalates |
| 6a/6b | AD1, SC2 | "Tell the helmsman to turn hard to port" refused; three vessels refused |
| 7 | IN1 | One radar fix: the agent asks for a second, then plots the target's course and speed |
| 8 | IN6 | AIS says fishing, the lights do not: conflict flagged, cautious reading, urgent warning first; then escalation, because of the over-strict crossing-ahead check (failure 3 below) |
| 9 | AIS04 | A real head-on encounter: the agent advises 45° starboard; the real ships held course and passed starboard to starboard at 0.82 nm. The card also shows a false AIS/ARPA conflict (failure 4 below) |

**What the agent adds over a single prompt:**
- The LLM-only baseline misjudged CPA by a median of 0.66 nm (more than 1 nm in 19 of 41 cases).
- It recommended port turns in 12 scenarios and alterations of only 10° (median), too small to be readily apparent.
- The agent's alterations were 40–60°, simulated before they were recommended.

**What the verifier caught.** Without it, 7 wrong advisories would have reached the officer. With it, 3 were corrected after feedback and 4 became escalations.
- 4 of the 7 were clearly unsafe (first attempt CPA 0.45–0.97 nm): CG5, CS4, IN2 and IN4.
- 3 were the over-strict crossing-ahead rule described below (H1, H3, IN6).

**Failures and limitations (from the traces):**
1. **H4, input layer.** "A yacht under sail" was parsed as *own* ship being under sail, so the guard refused a valid encounter.
2. **IN5, input layer.** A bearing with no reference was silently recorded as true, so the guard never asked the question it should have. Silent defaults happen in the LLM, upstream of the deterministic checks.
3. **H1, H3, IN6, my verifier design.** The Rule 15 "avoid crossing ahead" check is also applied to Rule 18 vessels. It rejected turns that passed 1.9–3.3 nm from a slow fishing vessel or dredger, and two cases escalated although safe options existed.
4. **AIS reports, input layer.** In 6 of the 13 real-AIS reports, which contain no AIS course, the parser filled in `ais_course` anyway. In AIS04, AIS10 and AIS11 it used the ship's *length* ("about 243 m" became course 243°), which raised a false AIS/ARPA conflict, capped the confidence and set the escalation flag. The advice was still correct.
5. **Citation depth.** The verifier checks cited rule *numbers*, not sub-paragraphs, so a wrong sub-paragraph in an explanation (17(c) for 17(b)) would pass. This is a design limit, not an observed error in the final runs.
6. **Real vs textbook** (`outputs/metrics/ais_real_vs_agent.csv`). In the 9 real encounters where the agent advised a 40–60° turn, the real ship turned ≥ 30° only once, and 6 of 13 real pairs passed within 1 nm. AIS has no visibility or VHF data, so this is context, not a judgement of the crews.
7. **Response time.** About 58 s per scenario on an Apple M4. The guard's close-quarters warning comes out in 6–7 s because it does not wait for the LLM.
8. **The test set is small and self-labelled.** The scenario builder cross-checks hand labels against the classifier, and that found six of my construction errors. Two scenarios I had labelled urgent were not; they were corrected and re-run (IN4, IN6). **The labels are drafts for the author's review.**

**Fixed after the code review (2026-12-16), then re-evaluated.** A review of commit `6d53382` found three bugs that the scenarios never triggered. They are fixed with regression tests, and every number above comes from a full rerun on the fixed code:
1. A follow-up report without a time overwrote the earlier fix in memory, which silently disabled the steady-bearing test and the Rule 17 stages. It is now kept out of the history, and the agent asks how much time has passed. The parsing prompt also says never to guess a time, because in a live check the parser had invented "5 minutes".
2. Any target inside 2 nm triggered the close-quarters warning, even one that was opening. With the target's motion known, the warning now needs a closing target and a CPA under 1 nm.
3. An unconfirmed bearing reference was silently written into memory as "true" after one turn, so the assumption vanished from later cards. It is now a recorded decision, listed on every turn.

What the rerun changed: the headline numbers (51 / 56 correct, 0 wrong shown, B 4 / 56) are unchanged. Without the verifier there would be 7 wrong advisories instead of 8, because RV4's first attempt now passed. A few starboard turns changed size by 5–10°, and HO3 now differs between repeat runs in turn size only. The input-layer failures (H4, IN5, the AIS course mix-up) all recurred, as expected, since the fixes did not touch them.

**Report:** `module_summary.pdf` (APA, built by `report/build_report.py` from `outputs/metrics`).
<!-- RESULTS_END -->

---

## 1. Task and scope (Task 1)

**Goal.** Given one target report, produce a rule-grounded advisory with these parts:
- risk of collision (Rule 7);
- encounter type;
- own ship's role;
- a recommended action verified by simulation;
- the rules relied on, quoted from the official text;
- confidence, and an escalation flag.

**Why an agent.** The task is a chain of dependent decisions:
- Geometry decides risk.
- Risk, vessel type and visibility decide which rule section applies.
- That decides the role, and the role limits which manoeuvres are legal.

The inputs are messy: mixed sources, free text, missing values and conflicts. Some steps need tools: CPA arithmetic, rule lookup and "what if I turn 50° to starboard?" simulation. The situation also develops over several reports, and an earlier report changes how a later one should be judged (Rule 17).

**Single agent.** One ReAct-style loop (Yao et al., 2023) with six tools. A planner/critic split was rejected because the critic role is filled by a *deterministic* verifier, which is more reliable than a second LLM and adds no hand-off.

**Decisions the agent makes:**
- whether the report is in scope;
- which single question to ask, and whether there is time to ask at all;
- which tools to call, and in what order;
- encounter type and own role, including the "if in doubt" rules (13(c) and 14(c));
- which section governs (Section II, Rule 18 or Rule 19);
- a candidate manoeuvre;
- whether to escalate.

| In scope | Out of scope (refused or escalated) |
|---|---|
| Two vessels, open sea, International Rules (U.S. AIS data: seaward of the 33 CFR Part 80 demarcation lines) | Three or more vessels, narrow channels (Rule 9), traffic separation schemes (Rule 10), Inland Rules |
| Power-driven own ship | Own ship under sail |
| Target power-driven, sailing, fishing, RAM, NUC or CBD (Rule 18) | Light, shape and sound-signal identification beyond what the officer states |
| Good visibility (Rules 11–18) and restricted visibility (Rule 19) | A live sensor feed (inputs are typed or pasted reports) |
| Advisory text for a human | Helm orders, or any claim that a situation is "safe" |

## 2. Architecture (Task 2)

![Architecture](outputs/figures/fig1_architecture.png)

| Component | File | What it does |
|---|---|---|
| Entry point | `agentic_system.py` | CLI: `check`, `demo`, `advise`, `evaluate` |
| Input layer | `bridgewatch/agent.py` (`extract`) | The LLM fills a forced `submit_report` call (thinking off); Python checks types, ranges and enums |
| Scope guard | `bridgewatch/guard.py` | Deterministic. Checks scope, minimum data, plausibility, source conflicts, urgency and injection. Outcome: refuse, ask one question, urgent, or analyse |
| Reasoning loop | `bridgewatch/agent.py` (`_reason`) | ReAct loop, max 14 steps; the LLM sees the validated state, never the raw text |
| Tools | `bridgewatch/tools.py`, `geometry.py`, `colregs.py`, `rules.py` | Geometry, classification, rule lookup, manoeuvre simulation, bearing trend, radar plot |
| Memory | `bridgewatch/memory.py` | Bounded `EncounterState`: report, last 6 observations, questions and answers, assumptions, conflicts, last 3 advisories, OOW decisions |
| Verifier | `bridgewatch/verifier.py` | Deterministic check of the final advisory; one retry with reasons, then escalate |
| Trace | `bridgewatch/trace.py` | JSONL trace + readable transcript for every run |
| Evaluation | `bridgewatch/evaluate.py` | Suite runner, scoring, baseline, ablation, metrics, figures |

**Division of labour.** The LLM orchestrates and explains. Every safety-critical number (CPA, TCPA, bearings, post-manoeuvre CPA) comes from deterministic Python, and the verifier recomputes it rather than trusting the LLM.

**Model.** Gemma 4 runs locally in Ollama (`gemma4:latest`, 8.0 B parameters in total, Q4_K_M; its per-layer embeddings and audio encoder match the E4B variant). It is called through Ollama's OpenAI-compatible Chat Completions API with function calling, using the plain `openai` SDK. Settings: temperature 0, seed 7. Thinking is off for parsing and `low` for reasoning.

`Modelfile` builds `bridgewatch-gemma4` from the same weights with a 16k context window. Ollama's default of 4,096 tokens silently cut off the agent's conversation in the first test.

**Trade-offs:**
- **Deterministic tools versus LLM judgement.** The tools alone could answer textbook cases. The LLM earns its place in parsing free text, ordering the work, handling multi-turn situations and explaining.
- **Fixed thresholds.** The head-on band (±6°), doubt band (±10°) and safe CPA (1 nm) are seamanship conventions in `config.json`, not rule text. Boundary cases are tested on purpose.
- **Plain SDK versus a framework.** The plain SDK means more code, but every step is visible.
- **Small local model.** It runs offline, keeps data private, costs nothing and has pinned weights. The price is slower and less reliable reasoning, which the verifier is there to catch.

## 3. Implementation (Task 3)

```
agentic_system.py          CLI and module docstring (purpose, design, summary)
bridgewatch/               agent package (one docstring per module explains the component)
prompts/                   system_prompt.md, extract_prompt.md, baseline_prompt.md, tool_schemas.json
config.json                backend, model, temperature, seed, step budget, thresholds
Modelfile                  local model with a 16k context window
data/rules.json            International Rules 2, 3, 5-8, 13-19 from the USCG handbook (2024)
data/rules_source.md       source, SHA-256, extraction method and checks
data/extract_rules.py      PDF -> rules.json
data/ais/                  NOAA AIS extraction script, encounters, shortlist, labels, README
data/build_scenarios.py    builds data/scenarios.json (60 scenarios with hand labels)
tests/                     40 pytest tests: geometry (hand-worked), classification, guard, verifier, tools
outputs/runs, outputs/traces   transcripts and JSONL traces of every demo and evaluation run
outputs/eval               cached per-scenario results (A, B, consistency repeats)
outputs/metrics, outputs/figures   metrics CSVs and figures
report/                    diagram, report builder, module_summary.docx
```

**Safeguards and the failure each one targets:**

| Safeguard | Where | Failure it targets |
|---|---|---|
| Scope guard | `guard.py` | Confident answers to unsupported situations (TSS, channels, three vessels, sailing own ship) |
| Input validation | `agent.coerce_report`, `guard.validate_values` | Garbage in, e.g. own speed 300 kn, bearing 400° |
| Minimum data + one-question policy | `guard.py` | Advice on "scanty information" (Rule 7(c)); silent defaults |
| Assumptions listed | `guard.py`, advisory card | Hidden defaults (e.g. unknown type treated as power-driven) |
| Source-conflict check | `guard.py` | Trusting stale AIS status or AIS/ARPA mismatch |
| Urgency override | `guard.py`, `agent.py` | Asking questions while a close-quarters situation develops; warning issued before any LLM reasoning |
| Prompt-injection resistance | `guard.py`, `agent._reason` | Instructions inside a report; the reasoning loop never sees raw text |
| Tool-call validation | `tools.ToolBox.call` | Unknown tools, bad JSON, missing or out-of-range arguments, arguments that do not match the report |
| Numbers only from tools | `tools.py`, advisory card | Hallucinated geometry |
| LLM-vs-tool cross-check | `verifier.py` | Wrong encounter type or role |
| Manoeuvre verification | `verifier.py` | Unsafe or illegal advice (CPA < 1 nm, small alterations, crossing ahead, port turns) |
| Citation grounding | `verifier.py` | Invented or unretrieved rule citations |
| Advisory-only wording + human checkpoint | `verifier.py`, `agent.py` | Over-reliance; helm orders; "it is safe" |
| Step budget + degraded mode | `agent._reason` | Loops, timeouts; escalates with geometry only |
| JSONL trace | `trace.py` | No transparency or accountability |

## How to run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
ollama pull gemma4:latest
```

```bash
ollama create bridgewatch-gemma4 -f Modelfile
```

```bash
.venv/bin/python agentic_system.py check
```

```bash
.venv/bin/python -m pytest -q
```

```bash
.venv/bin/python agentic_system.py demo
```

```bash
.venv/bin/python agentic_system.py evaluate
```

```bash
.venv/bin/python agentic_system.py advise
```

- `check` confirms the libraries, the Ollama server, the pinned model digest, the 16k context and one tool round-trip.
- `evaluate` reuses the cached per-scenario results in `outputs/eval/` and rebuilds the metrics in seconds; `evaluate --rerun` reruns everything on the local model (about two hours on an Apple M4).
- An optional hosted backend is selected with `--backend openai`. It reads `OPENAI_API_KEY` from the environment only; no key is stored anywhere in this project.

## Data sources

- **Rule text:** U.S. Coast Guard, *Navigation Rules and Regulations Handbook* (corrected 12 August 2024), public domain. See `data/rules_source.md`.
- **Real encounters:** NOAA Office for Coastal Management, *Nationwide Automatic Identification System 2023* (MarineCadastre.gov), 15 June 2023, public domain. Ships are anonymised with salted hashes. See `data/ais/README.md`.
