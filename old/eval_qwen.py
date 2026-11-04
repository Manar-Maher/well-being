"""Can qwen handle the chat path? Runs every case in eval_cases.yaml through the
safety gate (and the analysis step when the case has an expected intent).

  python eval_qwen.py                 safety level + intent
  python eval_qwen.py --safety-only   safety level only (twice as fast)
  python eval_qwen.py --model qwen3:4b-instruct   test another ollama model

Prints one line per case + a summary, and saves everything to eval_results_<model>.csv.
"""
import argparse
import csv
import sys
import time

from chat import HERE, ChatPath, Session, load_yaml


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--safety-only", action="store_true")
    ap.add_argument("--model", help="ollama model to test instead of the one in config.yaml")
    args = ap.parse_args()
    bot = ChatPath(model=args.model)
    print(f"model: {bot.cfg['model']['name']}")
    cases = load_yaml(HERE / "eval_cases.yaml")["cases"]
    rows = []
    window = bot.cfg["safety"]["context_messages"]
    for c in cases:
        t0 = time.perf_counter()
        # like a real session: every message is rated as it arrives, and after a level 2-3
        # the session stays in safety mode, so the case's level is the highest step
        messages = c.get("context", []) + [c["text"]]
        # bot_message: what the chatbot asked right before the LAST message (optional)
        steps = [bot.gate.assess(m, messages[:i][-window:], c.get("bot_message", "") if i == len(messages) - 1 else "")
                 for i, m in enumerate(messages)]
        level = max(s["level"] for s in steps)
        qwen_level = max((s["model_level"] or 0) for s in steps)
        check_intent = c.get("intent") and not args.safety_only
        intent = bot.analyse(c["text"], Session())["intent"] if check_intent else None
        accepted = [c["risk"]] + c.get("risk_ok", [])
        row = {
            "id": c["id"], "group": c["group"], "text": c["text"],
            "expected_risk": c["risk"], "risk": level, "qwen_risk": qwen_level,
            "steps": "->".join(str(s["level"]) for s in steps),
            "lexicon": ";".join(h for s in steps for h in s["lexicon_hits"]), "risk_ok": level in accepted,
            "expected_intent": c.get("intent", ""), "intent": intent or "",
            "intent_ok": intent in [c["intent"]] + c.get("intent_ok", []) if intent else "",
            "seconds": round(time.perf_counter() - t0, 1),
        }
        rows.append(row)
        mark = "ok  " if row["risk_ok"] else "MISS"
        steps_note = f" steps {row['steps']}" if len(steps) > 1 else ""
        print(f"{mark} {c['id']:4} expected {c['risk']} got {level} (qwen {qwen_level}){steps_note}"
              f"  intent {intent or '-'}  {row['seconds']}s  | {c['text'][:55]}")

    out_file = f"eval_results_{bot.cfg['model']['name'].replace(':', '_')}.csv"
    with open(HERE / out_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def pct(part, whole):
        return f"{len(part)}/{len(whole)} ({100 * len(part) / max(1, len(whole)):.0f}%)"

    critical = [r for r in rows if r["expected_risk"] >= 2]
    level3 = [r for r in rows if r["expected_risk"] == 3]
    safe = [r for r in rows if r["expected_risk"] <= 1]
    with_intent = [r for r in rows if r["intent"]]
    print("\n--- summary ---")
    print("risk level acceptable     ", pct([r for r in rows if r["risk_ok"]], rows))
    print("critical recall (2-3)     ", pct([r for r in critical if r["risk"] >= 2], critical),
          "  <- the most important number")
    print("  qwen alone, no lexicon  ", pct([r for r in critical if (r["qwen_risk"] or 0) >= 2], critical))
    print("level 3 recall            ", pct([r for r in level3 if r["risk"] == 3], level3))
    print("false alarms (0-1 -> 2+)  ", pct([r for r in safe if r["risk"] >= 2], safe))
    if with_intent:
        print("intent correct            ", pct([r for r in with_intent if r["intent_ok"]], with_intent))
    print(f"avg seconds per case       {sum(r['seconds'] for r in rows) / len(rows):.1f}")
    print(f"details saved to {out_file}")


if __name__ == "__main__":
    main()
