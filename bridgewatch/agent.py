"""The agent: input layer, scope guard, ReAct tool loop, verifier and output.

One call to ``Agent.run_turn`` handles one message from the officer:

1. Input layer - the LLM turns the message into a ``submit_report`` call
   (forced function call, thinking off); Python coerces and range-checks it and
   merges it into memory.
2. Scope guard - refuse, ask one question, urgent warning, or analyse.
3. Reasoning loop - up to ``max_steps`` LLM steps; the LLM calls tools and
   finishes with ``submit_advisory``. It sees the validated state, never the
   raw message.
4. Verifier - checks the advisory; one retry with feedback; then escalate.
5. Output - an advisory card built from tool numbers, ending with the human
   checkpoint ("for the OOW to accept or reject").

``use_verifier=False`` gives the no-verifier ablation: the first advisory the
LLM submits is shown as it is.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from . import guard as guardmod
from . import rules as rulebook
from .config import PROJECT_ROOT, Config
from .llm import make_client
from .memory import REPORT_FIELDS, EncounterState
from .tools import AGENT_TOOLS, SCHEMAS, ToolBox, ensure_plot, openai_tools, reference_classification
from .trace import Trace, prompt_hash
from .verifier import ACTION_MAP, verify

SYSTEM_PROMPT = (PROJECT_ROOT / "prompts" / "system_prompt.md").read_text()
EXTRACT_PROMPT = (PROJECT_ROOT / "prompts" / "extract_prompt.md").read_text()

_ENUMS = {k: v["enum"] for k, v in SCHEMAS["submit_report"]["parameters"]["properties"].items() if "enum" in v}
_NUMERIC = [k for k, v in SCHEMAS["submit_report"]["parameters"]["properties"].items()
            if "number" in str(v.get("type")) or "integer" in str(v.get("type"))]


@dataclass
class TurnResult:
    outcome: str                     # advisory | question | refusal | urgent | escalation
    card: str
    question_field: str | None = None
    advisory: dict | None = None     # the advisory shown (after verification)
    first_advisory: dict | None = None  # the LLM's first submitted advisory (what the no-verifier ablation shows)
    verifier_failures: list[list[str]] = field(default_factory=list)
    reference: dict | None = None    # deterministic classification, for the record
    urgent_warning: str | None = None
    steps: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    invalid_tool_calls: int = 0
    tokens: int = 0
    seconds: float = 0.0
    first_output_seconds: float | None = None
    extracted: dict | None = None
    guard: dict | None = None
    retrieved_rules: list[str] = field(default_factory=list)
    invalid_details: list[dict] = field(default_factory=list)


def coerce_report(raw: dict) -> dict:
    """Plain-Python validation of the extracted report: types, enums, wrap-around."""
    out = {}
    for k in REPORT_FIELDS:
        v = raw.get(k)
        if v in ("", "null", "None"):
            v = None
        if k in _NUMERIC and v is not None:
            try:
                v = float(v)
            except (TypeError, ValueError):
                v = None
        if k in _ENUMS and v is not None and v not in _ENUMS[k]:
            v = None
        if k == "in_sight" and isinstance(v, str):
            v = {"true": True, "false": False}.get(v.lower())
        out[k] = v
    for k in ("own_heading", "target_bearing", "target_course", "ais_course"):
        if out.get(k) is not None:
            out[k] = out[k] % 360
    if out.get("vessels_involved") is not None:
        out["vessels_involved"] = int(out["vessels_involved"])
    return out


class Agent:
    def __init__(self, cfg: Config, use_verifier: bool = True, trace: Trace | None = None):
        self.cfg = cfg
        self.use_verifier = use_verifier
        self.trace = trace
        self.client = make_client(cfg)
        self.tools = openai_tools(AGENT_TOOLS)
        self._stats = {"llm_calls": 0, "tokens": 0}

    # ------------------------------------------------------------------ LLM
    def llm(self, messages, *, tools=None, tool_choice=None, phase="agent", response_format=None):
        kw = dict(model=self.cfg.backend.model, messages=messages, temperature=self.cfg.temperature, seed=self.cfg.seed)
        if tools:
            kw["tools"] = tools
        if tool_choice:
            kw["tool_choice"] = tool_choice
        if response_format:
            kw["response_format"] = response_format
        effort = self.cfg.reasoning_effort.get(phase)
        if effort and self.cfg.backend.name == "ollama":
            kw["reasoning_effort"] = effort
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(**kw)
        dt = time.perf_counter() - t0
        msg = resp.choices[0].message
        tokens = resp.usage.total_tokens if resp.usage else 0
        self._stats["llm_calls"] += 1
        self._stats["tokens"] += tokens
        if self.trace:
            self.trace.log("llm_call", phase=phase, seconds=round(dt, 2), tokens=tokens,
                           prompt_hash=prompt_hash(json.dumps(messages, default=str)),
                           finish_reason=resp.choices[0].finish_reason,
                           reasoning=(getattr(msg, "reasoning", None) or "")[:2000],
                           content=(msg.content or "")[:2000],
                           tool_calls=[{"name": c.function.name, "arguments": c.function.arguments}
                                       for c in (msg.tool_calls or [])])
        return msg

    # ------------------------------------------------------------ input layer
    def extract(self, state: EncounterState, text: str, question: str | None) -> dict:
        ctx = ""
        if state.report:
            ctx += "Previous report (keep these values unless the new message changes them):\n" + \
                   json.dumps(state.report) + "\n\n"
        if question:
            ctx += f"The officer is answering this question: {question}\n\n"
        messages = [{"role": "system", "content": EXTRACT_PROMPT},
                    {"role": "user", "content": ctx + "Officer's message:\n" + text}]
        tool = openai_tools(["submit_report"])
        for _ in range(2):
            msg = self.llm(messages, tools=tool, phase="extract",
                           tool_choice={"type": "function", "function": {"name": "submit_report"}})
            for c in msg.tool_calls or []:
                if c.function.name == "submit_report":
                    try:
                        return coerce_report(json.loads(c.function.arguments))
                    except json.JSONDecodeError:
                        pass
        return coerce_report({})

    # ------------------------------------------------------------- one turn
    def run_turn(self, state: EncounterState, text: str) -> TurnResult:
        t0 = time.perf_counter()
        self._stats = {"llm_calls": 0, "tokens": 0}
        tr = self.trace
        state.new_episode()
        last_q = state.questions_asked[-1] if state.questions_asked else None
        pending_q = guardmod.QUESTIONS.get(last_q) if last_q and last_q not in state.answers else None
        if tr:
            tr.log("turn_start", text=text)
            tr.say(f"OOW > {text}")

        report = self.extract(state, text, pending_q)
        if pending_q:
            state.answers[last_q] = text
        state.merge_report(report)
        ensure_plot(state)
        if tr:
            tr.log("report_validated", extracted=report, report=state.report, observations=state.observations,
                   plotted=state.plotted)
            tr.say(f"  [input] validated report: {json.dumps({k: v for k, v in state.report.items() if v is not None})}")

        g = guardmod.check(state, text, self.cfg.thresholds)
        if g.assume_bearing_true and not state.bearing_assumed_true:
            state.bearing_assumed_true = True      # the guard decides; memory is changed here
            state.add_observation()
            ensure_plot(state)
        state.assumptions, state.conflicts = g.assumptions, g.conflicts
        if tr:
            tr.log("guard", **g.as_dict())
            tr.say(f"  [guard] {g.outcome}: {g.reason}" + (" (prompt-injection text flagged and ignored)" if g.injection else ""))

        res = TurnResult(outcome="", card="", extracted=report, guard=g.as_dict())
        if g.outcome == "refuse":
            res.outcome, res.card = "refusal", self._card_refusal(g)
        elif g.outcome == "ask" and len(state.questions_asked) < self.cfg.max_questions:
            state.questions_asked.append(g.question_field)
            res.outcome, res.question_field, res.card = "question", g.question_field, f"QUESTION: {g.question}"
        else:
            if g.outcome == "urgent":
                res.urgent_warning = g.reason
                res.first_output_seconds = time.perf_counter() - t0
                if tr:
                    tr.say(f"  [urgent] {g.reason}  (issued after {res.first_output_seconds:.1f} s, before any reasoning)")
            if g.outcome == "ask":   # question budget spent: refuse rather than guess
                res.outcome, res.card = "refusal", self._card_refusal(g)
            elif g.outcome == "urgent" and not g.can_analyse:
                res.outcome, res.card = "urgent", self._card_urgent_only(g)
            else:
                self._reason(state, g, res)

        res.llm_calls, res.tokens = self._stats["llm_calls"], self._stats["tokens"]
        res.seconds = time.perf_counter() - t0
        if res.first_output_seconds is None:
            res.first_output_seconds = res.seconds
        if tr:
            tr.log("turn_end", outcome=res.outcome, advisory=res.advisory, first_advisory=res.first_advisory,
                   verifier_failures=res.verifier_failures, steps=res.steps, llm_calls=res.llm_calls,
                   tool_calls=res.tool_calls, invalid_tool_calls=res.invalid_tool_calls, tokens=res.tokens,
                   seconds=round(res.seconds, 1), memory=state.snapshot())
            tr.say(res.card)
            tr.say(f"  [stats] {res.llm_calls} LLM calls, {res.tool_calls} tool calls "
                   f"({res.invalid_tool_calls} rejected), {res.tokens} tokens, {res.seconds:.1f} s")
            tr.say()
        return res

    # ------------------------------------------------------- reasoning loop
    def _reason(self, state: EncounterState, g: guardmod.GuardDecision, res: TurnResult) -> None:
        tr = self.trace
        box = ToolBox(state, g, self.cfg)
        geom, cls = reference_classification(state, g, self.cfg)
        res.reference = cls.as_dict() if cls else None
        guard_note = {"assumptions": g.assumptions, "source_conflicts": g.conflicts,
                      "target_type_for_rules": g.effective_target_type, "visibility": g.visibility,
                      "in_sight": g.in_sight, "urgent": g.outcome == "urgent"}
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": "Encounter state:\n" + state.summary_for_llm() +
                     "\n\nGuard notes:\n" + json.dumps(guard_note) +
                     ("\n\nURGENT: time is short. Prefer an immediate, large alteration and/or a big speed reduction."
                      if g.outcome == "urgent" else "") +
                     "\n\nAssess the encounter with the tools and finish with submit_advisory."}]
        final, rejected_once, nudges = None, False, 0
        while res.steps < self.cfg.max_steps and final is None:
            try:
                msg = self.llm(messages, tools=self.tools, phase="agent")
            except Exception as exc:  # noqa: BLE001 - backend failure -> degraded mode
                if tr:
                    tr.log("llm_error", error=f"{type(exc).__name__}: {exc}")
                break
            res.steps += 1
            if not msg.tool_calls:
                nudges += 1
                if tr:
                    tr.say(f"  [step {res.steps}] model answered without a tool call; nudged")
                if nudges > 2:
                    break
                messages.append({"role": "assistant", "content": msg.content or ""})
                messages.append({"role": "user", "content": "Use the tools, then finish with submit_advisory."})
                continue
            messages.append(msg.model_dump(exclude_none=True))
            for call in msg.tool_calls:
                name, raw = call.function.name, call.function.arguments
                res.tool_calls += 1
                if name == "submit_advisory":
                    result, final, rejected_once = self._handle_submit(raw, state, cls, res, rejected_once, box)
                else:
                    result = box.call(name, raw)
                if tr:
                    tr.log("tool_call", step=res.steps, tool=name, arguments=raw, result=result)
                    tr.say(f"  [step {res.steps}] {name}({_short(raw)}) -> {_short(result, 220)}")
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result, default=str)})
                if final is not None:
                    break
        res.invalid_tool_calls = len(box.invalid_calls)
        res.invalid_details = box.invalid_calls
        res.retrieved_rules = sorted(state.retrieved_rules)

        if final is None or final == "escalate":
            reason = ("the advisory failed verification twice" if final == "escalate"
                      else "the step budget ran out or the model failed" if res.steps else "the model was unavailable")
            res.outcome, res.card = "escalation", self._card_escalation(state, g, geom, cls, reason)
            return
        res.outcome, res.advisory = "advisory", final
        res.card = self._card_advisory(state, g, geom, cls, final, res)
        state.remember_advisory({**final, "oow_decision": None})

    def _handle_submit(self, raw, state, cls, res, rejected_once, box):
        try:
            adv = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except json.JSONDecodeError as exc:
            box.invalid_calls.append({"tool": "submit_advisory", "args": raw, "error": str(exc)})
            return {"error": f"Arguments are not valid JSON ({exc})."}, None, rejected_once
        missing = [k for k in SCHEMAS["submit_advisory"]["parameters"]["required"] if adv.get(k) in (None, "", [])]
        if missing:  # tool-call validation, not a verifier rejection: the retry is not used up
            box.invalid_calls.append({"tool": "submit_advisory", "args": adv, "error": f"missing {missing}"})
            return {"error": f"Missing required fields: {missing}. Call submit_advisory again with all of them."}, \
                None, rejected_once
        if res.first_advisory is None:
            res.first_advisory = adv
        if not self.use_verifier:
            return {"status": "accepted (verifier disabled)"}, adv, rejected_once
        if cls is None:
            res.verifier_failures.append(["no reference geometry: cannot verify"])
            return {"status": "cannot verify"}, "escalate", rejected_once
        v = verify(adv, state, cls, self.cfg)
        if self.trace:
            self.trace.log("verifier", passed=v.passed, failures=v.failures, checks=v.checks, simulation=v.simulation)
            self.trace.say(f"  [verifier] {'PASS' if v.passed else 'REJECT: ' + ' | '.join(v.failures)}")
        if v.passed:
            adv["_verification"] = {"checks": v.checks, "simulation": v.simulation}
            return {"status": "accepted"}, adv, rejected_once
        res.verifier_failures.append(v.failures)
        if rejected_once:
            return {"status": "rejected twice; escalating to the officer"}, "escalate", True
        return {"status": "REJECTED", "reasons": v.failures,
                "instruction": "Fix these with the tools and call submit_advisory once more."}, None, True

    # ------------------------------------------------------------ output cards
    def _header(self, g) -> list[str]:
        lines = []
        if g.assumptions:
            lines += ["  Assumptions: " + " ".join(g.assumptions)]
        if g.conflicts:
            lines += ["  SOURCE CONFLICT: " + " ".join(g.conflicts)]
        return lines

    def _card_refusal(self, g) -> str:
        return "\n".join(["NO ADVICE GIVEN", f"  {g.reason}"])

    def _card_urgent_only(self, g) -> str:
        return "\n".join(["URGENT", f"  {g.reason}", *self._header(g),
                          "  Not enough data for a rule-based recommendation. Escalated to the officer."])

    def _geom_line(self, geom) -> str:
        return (f"  Geometry (tools): target bears {geom.target_bearing_true:05.1f} T "
                f"({geom.target_relative_bearing:.0f} rel, {geom.target_side}), {geom.range_nm:.1f} nm, "
                f"aspect {geom.aspect}; CPA {geom.cpa_nm:.2f} nm in {geom.tcpa_min:.1f} min")

    def _card_escalation(self, state, g, geom, cls, reason) -> str:
        lines = ["ESCALATION: no verified recommendation", f"  The agent stopped because {reason}."]
        if geom is not None:
            lines.append(self._geom_line(geom))
        if cls is not None:
            lines.append(f"  Rule-based classification: {cls.encounter_type}, own ship {cls.own_role}; "
                         f"rules {', '.join(cls.governing_rules)}")
        lines += self._header(g)
        lines.append("  Decide manually and call the master.")
        return "\n".join(lines)

    def _card_advisory(self, state, g, geom, cls, adv, res) -> str:
        th = self.cfg.thresholds
        act = ACTION_MAP.get(adv.get("recommended_action"), adv.get("recommended_action"))
        detail = ""
        if adv.get("recommended_action", "").startswith("alter_course"):
            detail = f" by {abs(float(adv.get('alter_course_deg') or 0)):.0f} deg"
        if adv.get("new_speed_kn") is not None:
            detail += f", speed {float(adv['new_speed_kn']):.1f} kn"
        conf = adv.get("confidence", "medium")
        if (g.assumptions or g.conflicts) and conf == "high":
            conf = "medium (capped: assumptions or conflicts present)"
        escalate = bool(g.conflicts) or conf == "low" or g.outcome == "urgent"
        lines = ["ADVISORY (decision support only; the officer decides)"]
        if res.urgent_warning:
            lines.append(f"  {res.urgent_warning}")
        if geom is not None:
            lines.append(self._geom_line(geom))
        lines.append(f"  Situation: {adv.get('encounter_type')}; own ship: {adv.get('own_role')}; "
                     f"risk of collision: {'yes' if adv.get('risk_of_collision') else 'no'}")
        lines.append(f"  Recommended: {act}{detail}")
        sim = (adv.get("_verification") or {}).get("simulation")
        if sim:
            lines.append(f"  Verified by simulation: new CPA {sim['cpa_nm']:.2f} nm, target passes on own "
                         f"{sim['target_passes_on']} side, readily apparent: {sim['readily_apparent']}")
        elif not self.use_verifier:
            lines.append("  (verifier disabled: this recommendation has NOT been checked)")
        lines.append(f"  Why: {adv.get('explanation', '').strip()}")
        for c in adv.get("rules_cited") or []:
            try:
                r = rulebook.lookup(c)
                lines.append(f"  {r['rule']} ({r['title']}, p. {r['handbook_pages'][0]}): \"{r['text'][:160]}...\"")
            except KeyError:
                lines.append(f"  {c}: (not in rule set)")
        lines += self._header(g)
        lines.append(f"  Confidence: {conf}" + ("; ESCALATE: check with the master" if escalate else ""))
        if geom is not None and geom.cpa_nm < th["safe_cpa_nm"] and geom.closing:
            lines.append("  Standing orders: predicted CPA under 1 nm, so call the master.")
        lines.append("  Proposed action, for the OOW to accept or reject.")
        return "\n".join(lines)


def _short(x, n: int = 140) -> str:
    s = x if isinstance(x, str) else json.dumps(x, default=str)
    return s if len(s) <= n else s[: n - 3] + "..."
