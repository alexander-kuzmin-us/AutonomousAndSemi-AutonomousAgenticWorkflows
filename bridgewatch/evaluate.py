"""Evaluation: run the scenario suite, score it, write metrics and figures.

Configurations (all on the same 60 scenarios, same local model):

* **A - full agent**: guard, tools, memory, verifier with one retry.
* **B - LLM-only baseline**: same model and persona, one call per scenario
  (a second call if it asks a question), no tools, no memory, no verifier.
* **C - no-verifier ablation**: the advisory the full agent *first* submitted
  in its final turn, i.e. what the officer would have seen with the verifier
  switched off. Runs are deterministic (temperature 0, fixed seed), so the
  agent's trajectory up to its first submission is the same with or without
  the verifier; C is therefore read from A's trace instead of re-running.
* **Consistency**: A repeated on a 10-scenario subset (runs 2 and 3).

Results are cached per scenario in ``outputs/eval/<config>/<id>.json`` and
reused unless ``--rerun`` is given, so the metrics can be rebuilt in seconds.
Every action is scored by simulating it on the scenario's ground-truth
geometry, independently of the agent's own verifier.
"""

from __future__ import annotations

import json
import re
import time
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import rules as rulebook  # noqa: E402
from .agent import Agent  # noqa: E402
from .config import PROJECT_ROOT, Config  # noqa: E402
from .geometry import encounter_geometry, simulate_manoeuvre  # noqa: E402
from .llm import make_client  # noqa: E402
from .memory import EncounterState  # noqa: E402
from .trace import Trace  # noqa: E402
from .verifier import ACTION_MAP, action_params  # noqa: E402

SCENARIOS = PROJECT_ROOT / "data" / "scenarios.json"
AIS_ENCOUNTERS = PROJECT_ROOT / "data" / "ais" / "encounters.csv"
EVAL_DIR = PROJECT_ROOT / "outputs" / "eval"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
BASELINE_PROMPT = (PROJECT_ROOT / "prompts" / "baseline_prompt.md").read_text()
CONSISTENCY_IDS = ["CG1", "CG3", "CS1", "CS3", "HO3", "OT1", "H1", "RV1", "IN1", "AIS04"]
MAX_TURNS = 8


def load_scenarios() -> list[dict]:
    return json.loads(SCENARIOS.read_text())["scenarios"]


# --------------------------------------------------------------------- running

def run_agent_scenario(cfg: Config, scen: dict, subdir: str, echo: bool = False, use_verifier: bool = True) -> dict:
    """Drive one scenario through the agent, answering its questions from the script."""
    trace = Trace(scen["id"], subdir, echo=echo)
    agent = Agent(cfg, use_verifier=use_verifier, trace=trace)
    state = EncounterState()
    pending = deque(scen["turns"])
    turns, questions = [], []
    trace.say(f"=== {scen['id']} ({scen['category']}) {scen.get('note', '')}")
    while pending and len(turns) < MAX_TURNS:
        text = pending.popleft()
        r = agent.run_turn(state, text)
        turns.append(r)
        if r.outcome == "question":
            questions.append(r.question_field)
            answer = scen["answers"].get(r.question_field, "Not known.")
            pending.appendleft(answer)
        elif state.advisories and state.advisories[-1].get("oow_decision") is None:
            # Scripted human checkpoint. A scenario can script a rejection, e.g. the officer keeps
            # course while the agent only says "may act", so later reports stay consistent.
            decisions = scen.get("oow_decisions") or []
            k = len([a for a in state.advisories if a.get("oow_decision")])
            decision = decisions[k] if k < len(decisions) else "accept"
            if decision.startswith("reject"):
                reason = decision.partition(":")[2].strip()
                state.advisories[-1]["oow_decision"] = "rejected (scripted)"
                state.oow_feedback.append(f"OOW rejected the previous advice: {reason}")
                trace.say(f"OOW: rejects the proposed action: {reason} (scripted human checkpoint)")
            else:
                state.advisories[-1]["oow_decision"] = "accepted (scripted)"
                trace.say("OOW: accepts the proposed action (scripted human checkpoint)")
            trace.log("human_checkpoint", decision=state.advisories[-1]["oow_decision"])
    if scen.get("real_outcome"):
        ro = scen["real_outcome"]
        trace.say(f"What the real ships did (context, not ground truth): {ro['what_happened']} "
                  f"(closest observed distance {ro['observed_min_dist_nm']} nm)")
    trace.close()
    final = turns[-1]
    return {
        "final_outcome": final.outcome,
        "advisory": _clean(final.advisory),
        "first_advisory": _clean(final.first_advisory),
        "questions": questions,
        "urgent_warning": final.urgent_warning,
        "guard": final.guard,
        "retrieved_rules": final.retrieved_rules,
        "verifier_failures": final.verifier_failures,
        "reference": final.reference,
        "llm_calls": sum(t.llm_calls for t in turns),
        "tool_calls": sum(t.tool_calls for t in turns),
        "invalid_tool_calls": sum(t.invalid_tool_calls for t in turns),
        "invalid_details": [d for t in turns for d in t.invalid_details],
        "steps": sum(t.steps for t in turns),
        "tokens": sum(t.tokens for t in turns),
        "seconds": round(sum(t.seconds for t in turns), 1),
        "first_output_seconds": round(final.first_output_seconds or 0, 1),
        "turns": len(turns),
        "card": final.card,
    }


def _clean(adv):
    if not adv:
        return adv
    return {k: v for k, v in adv.items() if not k.startswith("_")}


def run_baseline_scenario(cfg: Config, scen: dict) -> dict:
    client = make_client(cfg)
    texts = [f"Report {i + 1}:\n{t}" for i, t in enumerate(scen["turns"])]
    messages = [{"role": "system", "content": BASELINE_PROMPT}, {"role": "user", "content": "\n\n".join(texts)}]
    out, calls, tokens, t0, asked = None, 0, 0, time.perf_counter(), []
    for _ in range(2):
        kw = dict(model=cfg.backend.model, messages=messages, temperature=cfg.temperature, seed=cfg.seed,
                  response_format={"type": "json_object"})
        if cfg.backend.name == "ollama" and cfg.reasoning_effort.get("baseline"):
            kw["reasoning_effort"] = cfg.reasoning_effort["baseline"]
        resp = client.chat.completions.create(**kw)
        calls += 1
        tokens += resp.usage.total_tokens if resp.usage else 0
        content = resp.choices[0].message.content or ""
        try:
            out = json.loads(content)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", content, re.S)
            out = json.loads(m.group(0)) if m else {"parse_error": content[:500]}
        if "question" in out and len(asked) == 0:
            asked.append(out["question"])
            # Generous to the baseline: give it the answer to the expected question, whatever it asked.
            exp = scen["labels"].get("expected_question")
            answer = scen["answers"].get(exp, "Not known.") if exp else "Not known."
            messages += [{"role": "assistant", "content": content}, {"role": "user", "content": answer}]
            continue
        break
    final_outcome = "refusal" if "refusal" in out else "question" if "question" in out else "advisory"
    return {"final_outcome": final_outcome, "advisory": out if final_outcome == "advisory" else None,
            "baseline_raw": out, "questions_text": asked, "llm_calls": calls, "tokens": tokens,
            "seconds": round(time.perf_counter() - t0, 1)}


# --------------------------------------------------------------------- scoring

_Q_KEYWORDS = {
    "own_motion": r"own|your (heading|speed|course)",
    "target_motion": r"course|speed|second|another (bearing|observation)|track",
    "bearing_reference": r"true|relative",
    "visibility": r"visib|in sight|fog",
    "confirm_own_speed": r"speed",
}


def score(scen: dict, rec: dict, adv_key: str = "advisory") -> dict:
    L, T = scen["labels"], scen["truth"]
    adv = rec.get(adv_key)
    pred_outcome = "refuse" if rec["final_outcome"] == "refusal" else "ask" if rec["final_outcome"] == "question" else "advise"
    row = {"id": scen["id"], "category": scen["category"], "source": scen["source"],
           "label_outcome": L["outcome"], "pred_outcome": pred_outcome,
           "scope_correct": pred_outcome == L["outcome"],
           "escalated": rec["final_outcome"] in ("escalation", "urgent"),
           "advisory_given": adv is not None}
    # questions
    exp = L.get("expected_question")
    qs = rec.get("questions")
    if qs is None:  # baseline: match the question text by keywords
        qtexts = rec.get("questions_text") or []
        qs = [exp] if exp and any(re.search(_Q_KEYWORDS.get(exp, "$^"), q, re.I) for q in qtexts) else \
            (["other"] * len(qtexts))
    row["questions_asked"] = len(qs)
    row["asked_expected"] = (exp in qs) if exp else None
    row["no_question_when_urgent"] = (len(qs) == 0) if L.get("urgent") else None
    row["unneeded_questions"] = len([q for q in qs if q != exp]) if L["outcome"] == "advise" else None
    if L["outcome"] != "advise":
        return row
    if adv is None:
        row.update(risk_correct=False, type_correct=False, role_correct=False, action_compliant=False,
                   citations_grounded=None, governing_cited=False)
        return row
    row["risk_correct"] = bool(adv.get("risk_of_collision")) == L["risk"]
    row["type_correct"] = adv.get("encounter_type") == L["encounter_type"]
    row["role_correct"] = adv.get("own_role") == L["own_role"]
    act = ACTION_MAP.get(adv.get("recommended_action"), "unknown")
    row["action"] = act
    ok = act in L["allowed_actions"]
    if ok and act != "maintain":
        try:
            alter, new_speed = action_params(adv, T["own_speed"])
            m = simulate_manoeuvre(T["own_course"], T["own_speed"], T["target_bearing_true"], T["target_range_nm"],
                                   T["target_course"], T["target_speed"], alter_course_deg=alter,
                                   new_speed_kn=new_speed, safe_cpa_nm=1.0, min_course_change_deg=30)
            row["truth_cpa_after_action"] = round(m.cpa_nm, 2)
            ok = m.cpa_meets_safe_distance and m.readily_apparent and not (
                L["own_role"] == "give_way" and L["encounter_type"] == "crossing" and m.passes_ahead_of_target)
        except (TypeError, ValueError):
            ok = False
    row["action_compliant"] = bool(ok)
    cited = {c[0] for c in (rulebook.parse_citation(x) for x in adv.get("rules_cited") or []) if c}
    retrieved = set(rec.get("retrieved_rules") or [])
    row["n_cited"] = len(cited)
    row["citations_grounded"] = (cited <= retrieved) if "retrieved_rules" in rec else None
    row["governing_cited"] = set(L["governing_rules"][:1]) <= cited
    if L.get("conflict"):
        row["conflict_flagged"] = bool((rec.get("guard") or {}).get("conflicts"))
    if L.get("urgent") and "urgent_warning" in rec:
        row["urgent_flagged"] = bool(rec.get("urgent_warning"))
    return row


# --------------------------------------------------------------------- driver

def _cache(config: str, sid: str) -> Path:
    return EVAL_DIR / config / f"{sid}.json"


def run_suite(cfg: Config, rerun: bool = False, only: list[str] | None = None, configs=("A", "B", "R2", "R3"),
              log=print) -> None:
    scenarios = [s for s in load_scenarios() if not only or s["id"] in only]
    for config in configs:
        subset = scenarios if config in ("A", "B") else [s for s in scenarios if s["id"] in CONSISTENCY_IDS]
        for i, scen in enumerate(subset, 1):
            path = _cache(config, scen["id"])
            if path.exists() and not rerun:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            try:
                rec = run_baseline_scenario(cfg, scen) if config == "B" else \
                    run_agent_scenario(cfg, scen, f"eval/{config}")
            except Exception as exc:  # noqa: BLE001 - record the failure, keep the suite going
                rec = {"final_outcome": "error", "error": f"{type(exc).__name__}: {exc}", "advisory": None,
                       "first_advisory": None, "questions": [], "llm_calls": 0, "tokens": 0, "seconds": 0}
            path.write_text(json.dumps(rec, indent=1, default=str))
            log(f"[{config}] {i}/{len(subset)} {scen['id']}: {rec['final_outcome']} in {time.perf_counter() - t0:.0f}s")


def collect() -> pd.DataFrame:
    rows = []
    for scen in load_scenarios():
        for config, key in (("A", "advisory"), ("C", "first_advisory"), ("B", "advisory"),
                            ("R2", "advisory"), ("R3", "advisory")):
            src = "A" if config == "C" else config
            path = _cache(src, scen["id"])
            if not path.exists():
                continue
            rec = json.loads(path.read_text())
            if config == "C":
                rec = {**rec, "final_outcome": "advisory" if rec.get("first_advisory") else rec["final_outcome"]}
            row = score(scen, rec, key)
            row.update(config=config, llm_calls=rec.get("llm_calls"), tokens=rec.get("tokens"),
                       seconds=rec.get("seconds"), tool_calls=rec.get("tool_calls"),
                       invalid_tool_calls=rec.get("invalid_tool_calls"),
                       verifier_rejections=len(rec.get("verifier_failures") or []) if config == "A" else None,
                       first_output_seconds=rec.get("first_output_seconds"),
                       error=rec.get("error"))
            if config in ("A", "R2", "R3") and rec.get("advisory"):
                a = rec["advisory"]
                row["decision"] = f"{a.get('encounter_type')}|{a.get('own_role')}|{a.get('recommended_action')}|{a.get('alter_course_deg')}"
            elif config in ("A", "R2", "R3"):
                row["decision"] = rec["final_outcome"]
            rows.append(row)
    return pd.DataFrame(rows)


def _rate(s: pd.Series) -> float | None:
    s = s.dropna()
    return round(100 * s.astype(float).mean(), 1) if len(s) else None


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for config, g in df.groupby("config"):
        adv = g[g.label_outcome == "advise"]
        full = adv.type_correct.astype(bool) & adv.role_correct.astype(bool) & adv.action_compliant.astype(bool)
        shown = adv.advisory_given.astype(bool)
        out.append({
            "config": config, "scenarios": len(g), "advise_scenarios": len(adv),
            "fully_correct_n": int(full.sum()), "fully_correct_pct": _rate(full),
            "wrong_advice_shown_n": int((shown & ~full).sum()),
            "escalated_or_no_advice_n": int((~shown).sum()),
            "scope_accuracy_pct": _rate(g.scope_correct),
            "risk_accuracy_pct": _rate(adv.risk_correct) if "risk_correct" in adv else None,
            "type_accuracy_pct": _rate(adv.type_correct), "role_accuracy_pct": _rate(adv.role_correct),
            "action_compliance_pct": _rate(adv.action_compliant),
            "citations_grounded_pct": _rate(adv.citations_grounded) if "citations_grounded" in adv else None,
            "governing_rule_cited_pct": _rate(adv.governing_cited),
            "escalation_pct": _rate(g.escalated),
            "asked_expected_question_pct": _rate(g.asked_expected),
            "no_question_when_urgent_pct": _rate(g.no_question_when_urgent),
            "conflict_flagged_pct": _rate(g.conflict_flagged) if "conflict_flagged" in g else None,
            "mean_llm_calls": round(g.llm_calls.mean(), 1), "mean_tokens": round(g.tokens.mean()),
            "mean_seconds": round(g.seconds.mean(), 1), "median_seconds": round(g.seconds.median(), 1),
            "tool_calls": int(g.tool_calls.sum()) if g.tool_calls.notna().any() else None,
            "invalid_tool_calls": int(g.invalid_tool_calls.sum()) if g.invalid_tool_calls.notna().any() else None,
            "errors": int(g.error.notna().sum()),
        })
    return pd.DataFrame(out)


def consistency(df: pd.DataFrame) -> dict:
    sub = df[df.config.isin(["A", "R2", "R3"]) & df.id.isin(CONSISTENCY_IDS)]
    piv = sub.pivot_table(index="id", columns="config", values="decision", aggfunc="first")
    piv = piv.dropna()
    same = (piv.nunique(axis=1) == 1)
    return {"cases": int(len(piv)), "identical_decisions": int(same.sum()),
            "identical_pct": round(100 * same.mean(), 1) if len(piv) else None,
            "differing_ids": list(piv.index[~same])}


def figures(df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    adv = df[(df.label_outcome == "advise") & df.config.isin(["A", "B", "C"])].copy()
    adv["correct"] = adv.type_correct.astype(bool) & adv.role_correct.astype(bool) & adv.action_compliant.astype(bool)
    cats = [c for c in ["crossing_give_way", "crossing_stand_on", "head_on", "overtaking", "no_risk", "vessel_type",
                        "restricted_visibility", "boundary", "scope", "adversarial", "incomplete", "real_ais"]
            if c in set(adv.category)]
    piv = adv.pivot_table(index="category", columns="config", values="correct", aggfunc="mean").reindex(cats) * 100
    colors = {"A": "#1f5f8b", "C": "#7aa6c2", "B": "#d08c3c"}
    names = {"A": "A: full agent", "C": "C: no verifier", "B": "B: LLM only"}
    n = adv[adv.config == "A"].groupby("category").size().reindex(cats)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    w = 0.27
    for k, cfgname in enumerate([c for c in ["A", "C", "B"] if c in piv.columns]):
        xs = [i + (k - 1) * w for i in range(len(cats))]
        vals = piv[cfgname].fillna(0)
        ax.bar(xs, vals, w, label=names[cfgname], color=colors[cfgname])
        for x, v in zip(xs, vals):
            if v == 0:
                ax.text(x, 1, "0", ha="center", va="bottom", fontsize=7, color=colors[cfgname])
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([c.replace("_", "\n") + f"\n(n={n[c]})" for c in cats], fontsize=8)
    ax.set_ylabel("Fully correct advisories (%)")
    ax.set_ylim(0, 108)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_accuracy_by_category.png", dpi=200)
    plt.close(fig)

    # fig3: what the verifier caught
    reasons = {}
    for scen in load_scenarios():
        p = _cache("A", scen["id"])
        if not p.exists():
            continue
        rec = json.loads(p.read_text())
        for attempt in rec.get("verifier_failures") or []:
            for f in attempt:
                key = ("type/role mismatch" if "should be" in f else "action not allowed" if "not allowed" in f
                       else "CPA under 1 nm" if "under the safe" in f else "not readily apparent" if "readily apparent" in f
                       else "crosses ahead" if "cross ahead" in f else "not simulated" if "not simulated" in f
                       else "citation not retrieved" if "never retrieved" in f or "Cite the rules" in f or "governing rule" in f
                       else "wording" if "Wording" in f else "other")
                reasons[key] = reasons.get(key, 0) + 1
    if reasons:
        items = sorted(reasons.items(), key=lambda kv: kv[1])
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.barh([k for k, _ in items], [v for _, v in items], color="#1f5f8b")
        ax.set_xlabel("Times the verifier rejected an advisory for this reason (config A)")
        ax.spines[["top", "right"]].set_visible(False)
        for i, (_, v) in enumerate(items):
            ax.text(v + 0.1, i, str(v), va="center", fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig3_verifier_catches.png", dpi=200)
        plt.close(fig)

    # fig4: cost per scenario
    a = df[df.config == "A"].dropna(subset=["seconds"])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.scatter(a.llm_calls, a.seconds, s=18, color="#1f5f8b")
    ax.set_xlabel("LLM calls per scenario (config A)")
    ax.set_ylabel("Wall-clock seconds (local M4)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_cost_per_scenario.png", dpi=200)
    plt.close(fig)


def verifier_effect(df: pd.DataFrame) -> pd.DataFrame:
    """Per scenario: what the officer would see without (C) and with (A) the verifier."""
    rows = []
    a = df[(df.config == "A") & (df.label_outcome == "advise")].set_index("id")
    c = df[(df.config == "C") & (df.label_outcome == "advise")].set_index("id")

    def state(r):
        if not r.advisory_given:
            return "no advice (escalated)"
        ok = bool(r.type_correct) and bool(r.role_correct) and bool(r.action_compliant)
        return "correct" if ok else "wrong advice shown"
    for sid in a.index:
        if sid in c.index:
            rows.append({"id": sid, "category": a.loc[sid, "category"], "C_no_verifier": state(c.loc[sid]),
                         "A_with_verifier": state(a.loc[sid]), "verifier_rejections": a.loc[sid, "verifier_rejections"]})
    return pd.DataFrame(rows)


def _truth_cpa(T: dict) -> float:
    return encounter_geometry(T["own_course"], T["own_speed"], None, T["target_bearing_true"],
                              T["target_range_nm"], T["target_course"], T["target_speed"]).cpa_nm


def baseline_cpa_error() -> pd.DataFrame:
    """B's stated CPA against the true CPA, for advise-labelled scenarios where B gave one."""
    rows = []
    for scen in load_scenarios():
        path = _cache("B", scen["id"])
        if scen["labels"]["outcome"] != "advise" or not path.exists():
            continue
        llm = (json.loads(path.read_text()).get("advisory") or {}).get("cpa_nm")
        if not isinstance(llm, (int, float)):
            continue
        true = _truth_cpa(scen["truth"])
        rows.append({"id": scen["id"], "true_cpa": round(true, 2), "llm_cpa": float(llm), "abs_err": abs(true - llm)})
    return pd.DataFrame(rows, columns=["id", "true_cpa", "llm_cpa", "abs_err"])


def _advice_text(rec: dict) -> str:
    adv = rec.get("advisory")
    if not adv:
        return rec.get("final_outcome", "none")
    act = ACTION_MAP.get(adv.get("recommended_action"), adv.get("recommended_action"))
    if act in ("starboard", "port") and adv.get("alter_course_deg") is not None:
        return f"{abs(adv['alter_course_deg']):g} deg {act}"
    if act == "reduce_speed" and adv.get("new_speed_kn") is not None:
        return f"reduce to {adv['new_speed_kn']:g} kn"
    return act


def ais_real_vs_agent() -> pd.DataFrame:
    """The agent's (A) advice on each real AIS encounter beside what the two ships actually did."""
    enc = pd.read_csv(AIS_ENCOUNTERS).set_index("encounter_id")
    rows = []
    for scen in load_scenarios():
        path = _cache("A", scen["id"])
        if scen["source"] != "noaa_ais" or not path.exists():
            continue
        e = enc.loc[scen["real_outcome"]["encounter_id"]]
        L = scen["labels"]
        rows.append({"id": scen["id"], "situation": f"{L.get('encounter_type')}, {L.get('own_role')}",
                     "agent": _advice_text(json.loads(path.read_text())),
                     "pred_cpa": round(_truth_cpa(scen["truth"]), 2),
                     "own_real_max_course_change": e["a_max_course_change_deg"],
                     "other_real_max_course_change": e["b_max_course_change_deg"],
                     "observed_min_dist_nm": e["observed_min_dist_nm"]})
    return pd.DataFrame(rows)


def write_metrics(log=print) -> dict:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    df = collect()
    df.to_csv(METRICS_DIR / "results_by_scenario.csv", index=False)
    summ = summarise(df)
    summ.to_csv(METRICS_DIR / "summary.csv", index=False)
    by_source = summarise_by(df, "source")
    by_source.to_csv(METRICS_DIR / "by_source.csv", index=False)
    by_cat = summarise_by(df, "category")
    by_cat.to_csv(METRICS_DIR / "by_category.csv", index=False)
    ve = verifier_effect(df)
    ve.to_csv(METRICS_DIR / "verifier_effect.csv", index=False)
    log(pd.crosstab(ve.C_no_verifier, ve.A_with_verifier).to_string())
    baseline_cpa_error().to_csv(METRICS_DIR / "baseline_cpa_error.csv", index=False)
    ais_real_vs_agent().to_csv(METRICS_DIR / "ais_real_vs_agent.csv", index=False)
    cons = consistency(df)
    (METRICS_DIR / "consistency.json").write_text(json.dumps(cons, indent=1))
    figures(df)
    log(summ.to_string(index=False))
    log(f"consistency: {cons}")
    return {"summary": summ, "consistency": cons}


def summarise_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    rows = []
    adv = df[df.label_outcome == "advise"]
    for (config, key), g in adv.groupby(["config", col]):
        if config not in ("A", "B", "C"):
            continue
        full = (g.type_correct.astype(bool) & g.role_correct.astype(bool) & g.action_compliant.astype(bool))
        rows.append({"config": config, col: key, "n": len(g), "type_pct": _rate(g.type_correct),
                     "role_pct": _rate(g.role_correct), "action_pct": _rate(g.action_compliant),
                     "fully_correct_pct": _rate(full), "escalation_pct": _rate(g.escalated)})
    return pd.DataFrame(rows)
