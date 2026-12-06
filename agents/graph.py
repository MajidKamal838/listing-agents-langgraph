"""Multi-agent listing pipeline built with LangGraph.

    START → planner → (fan out) writer × N in parallel → judge ─┬─► finalize → END
                ▲                                               │
                └─────────── revise with judge feedback ◄───────┘

- planner:  decides the target buyer and N different marketing angles
- writer:   one per angle, run in parallel; self-corrects against rule checks
- judge:    rule checks + LLM score, picks the best draft, or sends the
            planner feedback for another round
- failures: every node catches model errors, records them in state and
            degrades gracefully instead of crashing the whole run
"""
import operator
import os
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

try:  # Send moved between LangGraph versions
    from langgraph.types import Send
except ImportError:  # pragma: no cover
    from langgraph.constants import Send

from .checks import check_listing, normalize_listing
from .llm import LLMError, chat_json

N_ANGLES = int(os.getenv("N_ANGLES", "3"))
MAX_ROUNDS = int(os.getenv("MAX_ROUNDS", "2"))
WRITER_ATTEMPTS = int(os.getenv("WRITER_ATTEMPTS", "3"))
ACCEPT_SCORE = float(os.getenv("ACCEPT_SCORE", "7"))

FALLBACK_ANGLES = ["perfect gift", "handmade craftsmanship", "everyday style",
                   "meaningful symbolism", "minimalist look"]


class State(TypedDict, total=False):
    product: dict
    plan: dict
    round: int
    feedback: str
    drafts: Annotated[list, operator.add]     # parallel writers append here
    failures: Annotated[list, operator.add]   # every node can log failures
    best: dict | None
    result: dict


# ---------------------------------------------------------------- planner
def planner(state: State) -> dict:
    rnd = state.get("round", 0) + 1
    product = state["product"]
    feedback = state.get("feedback", "")
    prompt = (
        f"You plan marketplace listings for a handmade jewelry shop.\n"
        f"Product facts: {product}\n"
        + (f"Feedback from the last round: {feedback}\n" if feedback else "")
        + f'Return JSON: {{"audience": "...", "angles": [{N_ANGLES} short, different '
        f'marketing angles], "keywords": [8 search keywords buyers would type]}}'
    )
    try:
        plan = chat_json(prompt, temperature=0.8)
        angles = [str(a) for a in plan.get("angles", []) if str(a).strip()][:N_ANGLES]
        if len(angles) < N_ANGLES:
            raise LLMError(f"planner returned {len(angles)} angles, expected {N_ANGLES}")
        plan["angles"] = angles
        plan.setdefault("keywords", [])
        return {"plan": plan, "round": rnd}
    except LLMError as e:
        fallback = {"audience": "gift shoppers and jewelry lovers",
                    "angles": FALLBACK_ANGLES[:N_ANGLES], "keywords": []}
        return {"plan": fallback, "round": rnd,
                "failures": [{"node": "planner", "round": rnd, "error": str(e),
                              "action": "used fallback plan"}]}


def fan_out(state: State) -> list[Send]:
    """One writer per angle. LangGraph runs these in parallel."""
    return [
        Send("writer", {"product": state["product"], "plan": state["plan"],
                        "angle": angle, "round": state["round"],
                        "feedback": state.get("feedback", "")})
        for angle in state["plan"]["angles"]
    ]


# ----------------------------------------------------------------- writer
def writer(task: dict) -> dict:
    product, angle, rnd = task["product"], task["angle"], task["round"]
    base = (
        f"Write an Etsy listing for this handmade product.\n"
        f"Facts (do not invent other facts or prices): {product}\n"
        f"Marketing angle: {angle}\n"
        f"Audience: {task['plan'].get('audience', '')}\n"
        f"Try to use these keywords: {task['plan'].get('keywords', [])}\n"
        + (f"Judge feedback from last round: {task['feedback']}\n" if task["feedback"] else "")
        + 'Rules: title under 140 characters; description at least 60 words and mentions the '
        'material; exactly 13 tags, each under 20 characters, no duplicates.\n'
        'Return JSON: {"title": "...", "description": "...", "tags": ["..."]}'
    )
    prompt, last_error, listing, problems = base, "", None, []
    for attempt in range(1, WRITER_ATTEMPTS + 1):
        try:
            listing = normalize_listing(chat_json(prompt))
        except LLMError as e:
            last_error = str(e)
            continue
        problems = check_listing(listing, product)
        if not problems:
            break
        # Self-correction: show the writer exactly what was wrong.
        prompt = base + f"\nYour previous answer had these problems, fix them: {problems}"

    if listing is None:
        return {"failures": [{"node": "writer", "round": rnd, "angle": angle,
                              "error": last_error, "action": "dropped this angle"}]}
    return {"drafts": [{"round": rnd, "angle": angle, "listing": listing,
                        "problems": problems, "attempts": attempt}]}


# ------------------------------------------------------------------ judge
def judge(state: State) -> dict:
    rnd = state["round"]
    drafts = [d for d in state.get("drafts", []) if d["round"] == rnd]
    if not drafts:
        return {"best": None, "feedback": "All writers failed last round. Keep it simple.",
                "failures": [{"node": "judge", "round": rnd, "error": "no drafts to judge",
                              "action": "asked planner to retry"}]}

    failures, scored = [], []
    for d in drafts:
        rule_score = max(0.0, 10.0 - 2.0 * len(d["problems"]))
        try:
            verdict = chat_json(
                "You judge marketplace listings for a handmade jewelry shop. Score 1-10 on: "
                "clear, appealing to buyers, accurate to the facts, good search keywords.\n"
                f"Facts: {state['product']}\nListing: {d['listing']}\n"
                'Return JSON: {"score": <1-10>, "reason": "one sentence"}',
                temperature=0.0,
            )
            llm_score = float(verdict.get("score", 0))
            reason = str(verdict.get("reason", ""))
        except (LLMError, ValueError, TypeError) as e:
            failures.append({"node": "judge", "round": rnd, "angle": d["angle"],
                             "error": str(e), "action": "used rule score only"})
            llm_score, reason = rule_score, "LLM judge unavailable; rule checks only"
        # Rule-breaking drafts can't win just by sounding nice.
        final = round(min(llm_score, rule_score), 2)
        scored.append({**d, "score": final, "reason": reason})

    # Rank: drafts that pass every rule first, then by score.
    rank = lambda d: (not d["problems"], d["score"])  # noqa: E731
    best = max(scored, key=rank)
    previous = state.get("best")
    if previous and rank(previous) >= rank(best):
        best = previous  # a later round must not throw away a better earlier draft
    feedback = (f"Best so far scored {best['score']}/10 ({best['angle']}). "
                f"Judge said: {best['reason']} Remaining problems: {best['problems'] or 'none'}")
    return {"best": best, "feedback": feedback, "failures": failures}


def after_judge(state: State) -> str:
    best = state.get("best")
    good_enough = best is not None and not best["problems"] and best["score"] >= ACCEPT_SCORE
    if good_enough or state["round"] >= MAX_ROUNDS:
        return "finalize"
    return "planner"


# --------------------------------------------------------------- finalize
def finalize(state: State) -> dict:
    best = state.get("best")
    if best is None:
        status = "failed"
    elif best["problems"] or best["score"] < ACCEPT_SCORE:
        status = "needs_human_review"
    else:
        status = "approved"
    return {"result": {"status": status, "rounds": state["round"], "best": best,
                       "failures": state.get("failures", [])}}


def build_graph():
    g = StateGraph(State)
    g.add_node("planner", planner)
    g.add_node("writer", writer)
    g.add_node("judge", judge)
    g.add_node("finalize", finalize)

    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", fan_out, ["writer"])
    g.add_edge("writer", "judge")  # judge waits for all parallel writers
    g.add_conditional_edges("judge", after_judge, ["planner", "finalize"])
    g.add_edge("finalize", END)
    return g.compile()
