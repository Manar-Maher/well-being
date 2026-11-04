"""Chat with the chat path in the terminal (needs ollama running with qwen3:4b).

  python cli.py           normal chat
  python cli.py --debug   also show risk level, fields, intent, branch and time
  python cli.py --student sara   chat as "sara" (default test-student); after a level 3,
                                 sara's next chat starts with a check-in

Buttons are numbered: type 2 (or #2) to press button 2 of the last reply.
Type /quit to exit.
"""
import argparse
import json
import sys
import time
import uuid

from chat import ChatPath


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # so emoji and dashes print in the windows terminal
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true")
    # the same name in two runs = the same student (the check-in after a level 3 needs it)
    ap.add_argument("--student", default="test-student")
    args = ap.parse_args()

    bot = ChatPath()
    session = uuid.uuid4().hex[:8]
    buttons = []
    print(f"chat path test with {bot.cfg['model']['name']}  (#N presses button N, /quit exits)\n")
    while True:
        try:
            text = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "/quit":
            break

        pressed = None
        # "#2" or just "2" presses button 2 (Manar typed "2" for "University day" 2026-10-28);
        # a number that is no button's number is sent as a normal message
        number = text[1:] if text.startswith("#") else text
        if number.isdigit() and (text.startswith("#") or 1 <= int(number) <= len(buttons)):
            n = int(number)
            if not 1 <= n <= len(buttons):
                print(f"      (no button #{n})\n")
                continue
            pressed = buttons[n - 1]
            print(f"      (pressed: {pressed['label']})")

        t0 = time.perf_counter()
        r = bot.handle(session, text=None if pressed else text, button=pressed["id"] if pressed else None,
                       student_id=args.student)
        print(f"bot > {r['text']}")
        buttons = r["buttons"]
        print("      " + "  ".join(f"[#{i} {b['label']}]" for i, b in enumerate(buttons, 1)))
        if "handoff" in r:
            print("      handoff:", json.dumps(r["handoff"], ensure_ascii=False))
        if args.debug:
            risk = r["risk"] or {}
            if risk.get("source") == "fallback":
                # debug only: the student is not told about the technical problem
                print(f"      !! qwen unavailable, used fallback level {risk['level']}: {risk.get('error')}")
            info = {"kind": r["kind"], "risk": risk.get("level"), "qwen_risk": risk.get("model_level"),
                    "confidence": risk.get("confidence"), "lexicon": risk.get("lexicon_hits"),
                    "intent": (r["analysis"] or {}).get("intent"), "branch": r["branch"],
                    "fields": r["fields"], "seconds": round(time.perf_counter() - t0, 1)}
            if r.get("plan"):   # who wrote the plan (qwen / code fallback) and why qwen's failed
                info["plan"] = {k: r["plan"].get(k) for k in ("source", "failed_checks")}
            print("      " + json.dumps(info, ensure_ascii=False))
        if r["kind"] == "finished":
            print("      session summary:", json.dumps(r["summary"], ensure_ascii=False))
            print("      -- new session --")
            session = uuid.uuid4().hex[:8]
        print()


if __name__ == "__main__":
    main()
