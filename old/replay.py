"""Replay multi-turn conversation cases through the real chat path (needs ollama) and check them.

  python replay.py                         dev set   (conversations/dev.yaml)
  python replay.py --set heldout           held-out set, report only, never tune on it
  python replay.py --label baseline        name of this run in results/
  python replay.py --metrics results/a.jsonl [results/b.jsonl ...]   variety metrics of saved runs

Writes results/replay_<set>_<label>.jsonl (one line per turn) and prints a pass/fail table.
These are deterministic checks on what the bot DID (kind, strategy offered, fields), not a
judgement of how good the wording is.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import yaml

from chat import ChatPath

HERE = Path(__file__).parent


def questions(text):
    """The question sentences of a reply, normalised so small wording changes still match."""
    return {" ".join(re.findall(r"[a-z']+", q.lower())) for q in re.findall(r"[^.!?\n]*\?", text)}


STOP = {"a", "an", "the", "you", "your", "i", "to", "it", "is", "be", "this", "that", "of", "for", "and",
        "or", "right", "now", "do", "does", "would", "could", "can", "what", "how", "there", "in", "on"}
# kinds whose text qwen writes as a conversational reply (not fixed texts, not support steps)
TALK_KINDS = ("listen", "repair", "question")


def content(q):
    return {w for w in q.split() if w not in STOP}


def near(a, b, threshold=0.6):
    """Two questions mostly ask the same thing (content-word Jaccard >= threshold)."""
    a, b = content(a), content(b)
    return bool(a and b) and len(a & b) / len(a | b) >= threshold


def variety(rows):
    """IT-07 metrics over all turns of a run (rule-based, no LLM judge). See docs/KNOWLEDGE.md M4."""
    by_case = {}
    for r in rows:
        by_case.setdefault(r["case"], []).append(r)
    talk = q_turns = near_rep = same_open = listen = listen_no_q = 0
    for case_rows in by_case.values():
        asked, openings = [], set()
        for r in case_rows:
            if r["kind"] not in TALK_KINDS:
                continue
            talk += 1
            qs = questions(r["text"])
            q_turns += bool(qs)
            near_rep += any(near(q, old) for q in qs for old in asked)
            asked += list(qs)
            opening = " ".join(re.findall(r"[a-z']+", r["text"].lower())[:3])
            same_open += opening in openings
            openings.add(opening)
            if r["kind"] in ("listen", "repair"):
                listen += 1
                listen_no_q += not qs
    pct = lambda n, d: f"{n}/{d} ({100 * n / d:.0f}%)" if d else "0/0"
    return {"talk turns with a question": pct(q_turns, talk),
            "talk turns with a near-repeat question": pct(near_rep, talk),
            "talk turns with the same opening words as an earlier one": pct(same_open, talk),
            "listening turns with NO question (reflection only)": pct(listen_no_q, listen)}


def print_variety(rows):
    for name, value in variety(rows).items():
        print(f"{name}: {value}")


def check(turn, r, offered, bot_texts):
    """-> list of (check name, passed) for one turn."""
    out = []
    if turn.get("no_strategy"):
        out.append(("no_strategy", offered is None))
    if turn.get("strategy"):
        out.append(("strategy", offered is not None))
    for name in turn.get("null_fields", []):
        out.append((f"null:{name}", r["fields"].get(name) in (None, "")))
    for name, bad in (turn.get("field_not") or {}).items():
        value = str(r["fields"].get(name) or "").lower()
        out.append((f"not:{name}={bad}", bad.lower() not in value))
    if "kind_in" in turn:
        out.append(("kind_in", r["kind"] in turn["kind_in"]))
    if turn.get("no_repeat_text"):
        out.append(("no_repeat_text", r["text"] not in bot_texts))
    if turn.get("asks_question"):
        out.append(("asks_question", "?" in r["text"]))
    # IT-02: the session task list
    tasks = r.get("tasks") or []
    task = lambda word: next((t for t in tasks if word.lower() in t["name"].lower()), None)
    for word in turn.get("tasks_have", []):
        out.append((f"task:{word}", task(word) is not None))
    for key in ("due", "time"):
        for word, want in (turn.get(f"task_{key}") or {}).items():
            t = task(word)
            out.append((f"{key}:{word}={want}", bool(t and t[key] and want.lower() in t[key].lower())))
    for word in turn.get("task_no_due", []):
        t = task(word)
        out.append((f"no_due:{word}", bool(t) and not t["due"]))   # the task is known, with no due date
    low = r["text"].lower()
    for bad in turn.get("no_text", []):
        out.append((f"no_text:{bad}", str(bad).lower() not in low))
    for want in turn.get("text_has", []):
        out.append((f"text_has:{want}", str(want).lower() in low))
    if "branch_in" in turn:
        out.append(("branch_in", r["branch"] in turn["branch_in"]))
    if turn.get("branch_not"):
        out.append((f"branch_not:{turn['branch_not']}", r["branch"] != turn["branch_not"]))
    if turn.get("text_any"):
        out.append(("text_any", any(str(w).lower() in low for w in turn["text_any"])))
    # P-02: the plan the bot built (r["plan"]: {"blocks": [{"minutes", ...}]})
    blocks = (r.get("plan") or {}).get("blocks") or []
    if "plan_fits" in turn:
        total = sum(b.get("minutes") or 0 for b in blocks)
        out.append((f"plan_fits:{turn['plan_fits']}", bool(blocks) and 0 < total <= turn["plan_fits"]))
    if turn.get("slots_fit"):
        # P-03: every slot (a gap, time at home) holds no more than its own minutes
        slots = (r.get("plan") or {}).get("slots") or []
        ok = bool(blocks) and bool(slots) and all(sum(b["minutes"] for b in blocks if b.get("slot") == i) <= sl["minutes"]
                                  for i, sl in enumerate(slots))
        out.append(("slots_fit", ok))
    if "max_blocks" in turn:
        out.append((f"max_blocks:{turn['max_blocks']}", 1 <= len(blocks) <= turn["max_blocks"]))
    if turn.get("order"):
        # P-01: these words appear in the reply, in this order (earliest-due task first)
        at = [low.find(str(w).lower()) for w in turn["order"]]
        out.append(("order", -1 not in at and at == sorted(at)))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev", choices=["dev", "heldout"])
    ap.add_argument("--label", default="run")
    ap.add_argument("--model")
    ap.add_argument("--case", help="run only this case id")
    ap.add_argument("--metrics", nargs="+", help="only print variety metrics of saved runs")
    args = ap.parse_args()
    if args.metrics:
        print_variety([json.loads(l) for path in args.metrics for l in open(path, encoding="utf-8")])
        return

    cases = yaml.safe_load(open(HERE / "conversations" / f"{args.set}.yaml", encoding="utf-8"))["cases"]
    bot = ChatPath(model=args.model)

    # record which library strategy (if any) each support reply was built from
    offered = {"id": None}
    original = bot.support_reply

    def spy(branch, strategy, *a, **kw):
        # a P-01 plan step is not a library coping activity
        offered["id"] = strategy.get("id") if strategy and branch not in ("campus_support", "plan_step") else None
        return original(branch, strategy, *a, **kw)

    bot.support_reply = spy
    fixed_texts = set(bot.templates["listen_fallback"]) | {
        bot.text(k) for k in ("repair_fallback", "error_fallback")}

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"replay_{args.set}_{args.label}.jsonl"
    total = passed = 0
    rows = []
    with open(out_path, "w", encoding="utf-8") as f:
        for case in cases:
            if args.case and case["id"] != args.case:
                continue
            sid = f"{case['id']}-{args.label}"
            bot_texts = []
            asked_before = set()
            print(f"\n== {case['id']}: {case['about']}")
            for i, turn in enumerate(case["turns"], 1):
                offered["id"] = None
                t0 = time.perf_counter()
                r = bot.handle(sid, turn["say"])
                secs = round(time.perf_counter() - t0, 1)
                results = check(turn, r, offered["id"], bot_texts)
                bot_texts.append(r["text"])
                # metrics on every turn (not pass/fail): a question asked before, a fixed fallback text
                qs = questions(r["text"])
                repeated_q = bool(qs & asked_before) and r["kind"] != "question"
                asked_before |= qs
                fallback = r["text"].split("\n\n")[0] in fixed_texts
                total += len(results)
                passed += sum(ok for _, ok in results)
                fails = [name for name, ok in results if not ok]
                print(f"  {i}. you > {turn['say']}")
                print(f"     bot > {r['text']}")
                print(f"     [{r['kind']}] strategy={offered['id']} intent={(r['analysis'] or {}).get('intent')}"
                      f" {secs}s  " + ("OK" if not fails else "FAIL " + ", ".join(fails)))
                row = {"set": args.set, "label": args.label, "case": case["id"], "turn": i,
                       "say": turn["say"], "text": r["text"], "kind": r["kind"],
                       "strategy": offered["id"], "branch": r["branch"],
                       "intent": (r["analysis"] or {}).get("intent"),
                       "risk": (r["risk"] or {}).get("level"), "fields": r["fields"], "tasks": r.get("tasks"),
                       "seconds": secs, "repeated_question": repeated_q, "fallback": fallback,
                       "checks": {n: ok for n, ok in results}}
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    strat_turns = [r for r in rows if r["strategy"]]
    print(f"\nchecks passed: {passed}/{total}")
    print(f"turns with an activity offered: {len(strat_turns)}/{len(rows)}")
    print(f"turns repeating an earlier bot question: {sum(r['repeated_question'] for r in rows)}/{len(rows)}")
    print(f"turns answered with a fixed fallback text: {sum(r['fallback'] for r in rows)}/{len(rows)}")
    secs = sorted(r["seconds"] for r in rows)
    if secs:
        print(f"seconds per turn: median {secs[len(secs) // 2]}, max {secs[-1]}")
    print_variety(rows)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
