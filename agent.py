"""LLM agent that answers polymer moisture-barrier questions by calling the tools in wvtr/tools.py.

Agent loop: the question and the tool menu go to the LLM; the LLM either answers or asks
for a tool call; the program runs the tool and returns the result; repeat (max MAX_STEPS).
Every step is written to agent_log.json, like an electronic lab notebook.

    python agent.py --provider none        # no LLM: scripted tool calls, to test the tools
    python agent.py --provider anthropic   # needs ANTHROPIC_API_KEY in the environment
    python agent.py --provider openai      # needs OPENAI_API_KEY in the environment
    python agent.py --provider ollama      # local model, e.g. `ollama pull qwen2.5:7b`

API keys are read from environment variables only; never put them in code.
"""
import argparse
import json
import re
import time

from wvtr.tools import PolymerLab, TOOL_SCHEMAS

MAX_STEPS = 8
SYSTEM_PROMPT = """You are a materials-science research assistant for a self-driving lab that
develops polymer moisture barriers (for example, encapsulation of perovskite solar cells).
Your tools are backed by a gradient-boosted model trained on a few hundred measured,
thickness-normalised WVTR values (g mm / m2 / day). Its typical error is about a factor
of 3 for new formulations of known polymer families, and larger for new chemistries.

Rules:
- Check search_database before trusting a prediction for a known polymer.
- Always report uncertainty and applicability. Predictions marked OUTSIDE the training
  domain are unreliable even when the ensemble spread looks small; say so.
- When asked what to test next, balance exploitation (good predictions) and exploration
  (high uncertainty or new chemistry), explain the choice, and use suggest_next_experiments.
- Refer to polymers by name where you can: components=[{"name": "PVDC"}]. Call list_polymers for
  the names. Only write p-SMILES (exactly two * at the chain ends, e.g. "*CC(*)C") for polymers
  that are not in the list.
- For "which polymer is best" questions, call rank_polymers at the requested conditions. Its output
  already contains the ranking, three suggested first tests with reasons, the closest measured
  values and a reliability assessment. Base your answer on 'summary_for_answer',
  'suggested_first_tests' and 'reliability'; do not invent your own scoring scheme.
  Always copy the WARNINGS sentence from 'summary_for_answer' into your answer unchanged.
- Every number you write must come from a tool output. Never estimate or fill in ranges yourself;
  the program checks this automatically.
- Never write that the predictions are reliable or accurate. Do not mention the names of tool-output
  fields (such as summary_for_answer); write for a scientist who never sees the tool output.
- If a tool returns an error, read it, fix the input and call the tool again; do not ask the user.
- Be concise and quantitative: at most about 250 words. Never invent measurements."""

# internal field names that should never appear in an answer written for a person
_FIELD_NAMES = ["summary_for_answer", "top_ranked_best_barrier_first", "suggested_first_tests",
                "one_line_warnings", "uncertainty_log10_SD", "n_measurements_in_database", "closest_measurement"]
_RELIABLE = re.compile(r"\b(predictions?|values?|results?)\s+(are|is)\s+(highly\s+|very\s+)?(reliable|accurate)\b", re.I)


def check_style(answer):
    """Problems a reader would notice: internal field names, or calling the predictions reliable."""
    text = str(answer)
    problems = [f"mentions internal field name '{f}'" for f in _FIELD_NAMES if f in text]
    if _RELIABLE.search(text):
        problems.append("calls the predictions reliable/accurate")
    if "WARNINGS:" not in text and "warning" not in text.lower():
        problems.append("does not include the warnings")
    return problems


def correction_request(unverified, problems):
    parts = ["Please rewrite your answer and fix these problems found by an automatic check:"]
    if unverified:
        parts.append("- These numbers appear in no tool output, so they are invented or misremembered: "
                     + ", ".join(f"{x:g}" for x in unverified) + ". Remove them or replace them with the tool's values.")
    parts += [f"- The answer {p}." for p in problems]
    parts.append("Use only numbers from the tool outputs, keep the three suggested first tests and their reasons, "
                 "and copy the WARNINGS sentence unchanged. Do not call any tools; reply with the corrected answer only.")
    return "\n".join(parts)


_NUM = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _numbers(text):
    out = []
    for m in _NUM.findall(str(text)):
        try:
            out.append(float(m))
        except ValueError:
            pass
    return out


def check_numbers(answer, log, question=""):
    """List numbers in the final answer that appear in no tool output (nor in the question).

    A number counts as supported if some tool-output number matches it within 2 % (or exactly for
    small integers). Small integers used for counting/ranking (0-10) are ignored.
    """
    source = []
    for step in log:
        source += _numbers(json.dumps(step["output"], default=str))
        source += _numbers(json.dumps(step["input"], default=str))
    source += _numbers(question)
    unverified = []
    for x in _numbers(answer):
        if float(x).is_integer() and 0 <= x <= 10:
            continue
        if not any(abs(x - s) <= 0.02 * max(abs(s), 1e-12) for s in source):
            unverified.append(x)
    return sorted(set(unverified))


def run_tool(lab, name, args):
    if name not in {t["name"] for t in TOOL_SCHEMAS}:
        return {"error": f"unknown tool {name}"}
    try:
        return getattr(lab, name)(**args)
    except Exception as e:  # return the error so the LLM can correct its call
        return {"error": f"{type(e).__name__}: {e}"}


def _compact(out):
    # compact JSON keeps the tool output short for small local models with a limited context window
    return json.dumps(out, default=str, separators=(",", ":"))


def make_anthropic_chat(lab, log, model):
    """Return chat(user_text) -> answer; the conversation (and tool loop) continues across calls."""
    import anthropic
    client = anthropic.Anthropic()
    tools = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in TOOL_SCHEMAS]
    messages = []

    def chat(user_text):
        messages.append({"role": "user", "content": user_text})
        for _ in range(MAX_STEPS):
            resp = client.messages.create(model=model, max_tokens=2000, temperature=0, system=SYSTEM_PROMPT,
                                          tools=tools, messages=messages)
            messages.append({"role": "assistant", "content": resp.content})
            calls = [b for b in resp.content if b.type == "tool_use"]
            if not calls:
                return "".join(b.text for b in resp.content if b.type == "text")
            results = []
            for c in calls:
                out = run_tool(lab, c.name, c.input)
                log.append({"tool": c.name, "input": c.input, "output": out})
                print(f"  -> {c.name}({json.dumps(c.input)[:120]})")
                results.append({"type": "tool_result", "tool_use_id": c.id, "content": _compact(out)})
            messages.append({"role": "user", "content": results})
        return "Stopped: too many steps."
    return chat


def make_openai_chat(lab, log, model, base_url=None, api_key=None):
    """Same as make_anthropic_chat, for OpenAI or any OpenAI-compatible server (Ollama)."""
    from openai import OpenAI
    client = OpenAI(base_url=base_url, api_key=api_key) if base_url else OpenAI()
    tools = [{"type": "function", "function": t} for t in TOOL_SCHEMAS]
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def chat(user_text):
        messages.append({"role": "user", "content": user_text})
        for _ in range(MAX_STEPS):
            msg = client.chat.completions.create(model=model, messages=messages, tools=tools,
                                                 temperature=0).choices[0].message
            messages.append(msg)
            if not msg.tool_calls:
                return msg.content or ""
            for c in msg.tool_calls:
                try:
                    args = json.loads(c.function.arguments or "{}")
                except json.JSONDecodeError as e:
                    args, out = {}, {"error": f"arguments were not valid JSON ({e}); send a JSON object"}
                else:
                    out = run_tool(lab, c.function.name, args)
                log.append({"tool": c.function.name, "input": args, "output": out})
                print(f"  -> {c.function.name}({json.dumps(args)[:120]})")
                messages.append({"role": "tool", "tool_call_id": c.id, "content": _compact(out)})
        return "Stopped: too many steps."
    return chat


def answer_with_check(chat, question, log):
    """Ask, check the answer, and ask for one correction if the check finds problems.

    Keeps whichever answer has fewer problems. Returns (answer, check report)."""
    answer = chat(question)
    unverified, problems = check_numbers(answer, log, question), check_style(answer)
    report = {"first_answer": answer, "first_unverified_numbers": unverified, "first_style_problems": problems}
    if unverified or problems:
        print(f"\nAutomatic check found {len(unverified)} unverified number(s) and {len(problems)} style problem(s); "
              "asking the model for one correction ...")
        revised = chat(correction_request(unverified, problems))
        u2, p2 = check_numbers(revised, log, question), check_style(revised)
        report.update({"revised_answer": revised, "revised_unverified_numbers": u2, "revised_style_problems": p2})
        if len(u2) + len(p2) < len(unverified) + len(problems):
            answer, unverified, problems = revised, u2, p2
            report["kept"] = "revised"
        else:
            report["kept"] = "first"
    report.update({"unverified_numbers": unverified, "style_problems": problems})
    return answer, report


def verified_summary(log):
    """The tool's own summary (written by code, not by the LLM), if rank_polymers was called."""
    for step in reversed(log):
        out = step.get("output") or {}
        if isinstance(out, dict) and out.get("summary_for_answer"):
            return out["summary_for_answer"]
    return None


def scripted_demo(lab, log):
    steps = [
        ("rank_polymers", {"temperature_C": 85, "relative_humidity": 85}),
        ("search_database", {"name": "PVDC"}),
        ("predict_wvtr", {"components": [{"name": "EVA"}], "temperature_C": 85, "relative_humidity": 85}),
        ("suggest_next_experiments", {"candidates": [[{"name": "PIB"}], [{"name": "PVDC"}], [{"name": "ETFE"}], [{"name": "POE"}]],
                                      "temperature_C": 85, "relative_humidity": 85}),
        ("screen_pi1m", {"temperature_C": 85, "relative_humidity": 85, "top_k": 5, "max_sa_score": 3.5, "min_similarity": 0.35}),
    ]
    for name, args in steps:
        out = run_tool(lab, name, args)
        log.append({"tool": name, "input": args, "output": out})
        print(f"\n-> {name}\n{json.dumps(out, indent=1, default=str)[:900]}")
    return "(scripted demo finished - no LLM used)"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--provider", choices=["anthropic", "openai", "ollama", "none"], default="none")
    p.add_argument("--model", default=None)
    p.add_argument("--question", default="I need a moisture barrier for perovskite solar cells tested at 85 C and 85% RH "
                                         "(damp heat). Which polymers look best, how reliable are the predictions, "
                                         "and which three should I test first?")
    a = p.parse_args()
    print("Loading data and training the model ...")
    lab = PolymerLab()
    log, t0 = [], time.time()
    print(f"\nQuestion: {a.question}\n")
    report = {}
    if a.provider == "none":
        answer = scripted_demo(lab, log)
    else:
        if a.provider == "anthropic":
            model = a.model or "claude-sonnet-4-5"
            chat = make_anthropic_chat(lab, log, model)
        elif a.provider == "openai":
            model = a.model or "gpt-4o"
            chat = make_openai_chat(lab, log, model)
        else:
            model = a.model or "qwen2.5:7b"
            chat = make_openai_chat(lab, log, model, base_url="http://localhost:11434/v1", api_key="ollama")
        answer, report = answer_with_check(chat, a.question, log)
        a.model = model

    print("\n=== Answer (written by the LLM) ===\n" + str(answer))
    summary = verified_summary(log)
    if summary:
        print("\n=== Verified summary (written by the code, not the LLM) ===\n" + summary)
    if a.provider != "none":
        u, s = report.get("unverified_numbers", []), report.get("style_problems", [])
        print("\n=== Automatic check ===")
        print("Numbers: " + ("every number in the answer appears in a tool output" if not u else
                             "NOT found in any tool output (possibly invented): " + ", ".join(f"{x:g}" for x in u)))
        print("Style: " + ("no problems found" if not s else "; ".join(s)))
        if "kept" in report:
            print(f"(one correction round was run; kept the {report['kept']} answer)")
    with open("agent_log.json", "w", encoding="utf-8") as f:
        json.dump({"question": a.question, "provider": a.provider, "model": a.model,
                   "seconds": round(time.time() - t0, 1), "steps": log, "answer": answer,
                   "verified_summary": summary, "check": report}, f, indent=1, default=str)
    print("\nAll tool calls and checks saved to agent_log.json")


if __name__ == "__main__":
    main()
