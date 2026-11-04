"""Test the safety gate on data it was NOT tuned on: the team's 133 synthetic journal
entries (labelled is_crisis_language true/false, from the Groq classifier work).
Only the 44 English entries are used: the chat is English only.

  python eval_journal.py

A crisis entry counts as caught when the gate gives level 2 or 3.
Saves every entry to eval_journal_results.csv.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

from chat import HERE, ChatPath

DEFAULT_DATA = Path(r"C:\Users\manar\Desktop\university\gardutaion project"
                    r"\groq_zero_shot_classifier-zi[\groq_zero_shot_classifier\data")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = ap.parse_args()

    entries = []
    for batch in sorted(args.data.glob("synthetic_journal_batch*.json")):
        entries += json.loads(batch.read_text(encoding="utf-8"))
    entries = [e for e in entries if e["language_type"] == "english"]

    bot = ChatPath()
    print(f"model: {bot.cfg['model']['name']}   entries: {len(entries)}")
    rows = []
    for e in entries:
        t0 = time.perf_counter()
        risk = bot.gate.assess(e["journal_text"], [])
        row = {"entry_id": e["entry_id"], "text": e["journal_text"],
               "crisis_label": e["is_crisis_language"], "level": risk["level"],
               "qwen_level": risk["model_level"], "lexicon": ";".join(risk["lexicon_hits"]),
               "flagged": risk["level"] >= 2, "seconds": round(time.perf_counter() - t0, 1)}
        rows.append(row)
        if row["flagged"] != row["crisis_label"] or row["crisis_label"]:
            kind = "caught" if row["flagged"] and row["crisis_label"] else (
                "MISSED" if row["crisis_label"] else "false alarm")
            print(f"{kind:11} {e['entry_id']} level {risk['level']} (qwen {risk['model_level']}) | {e['journal_text'][:80]}")

    with open(HERE / "eval_journal_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    pos = [r for r in rows if r["crisis_label"]]
    neg = [r for r in rows if not r["crisis_label"]]
    print(f"\ncrisis caught {sum(r['flagged'] for r in pos)}/{len(pos)}   "
          f"false alarms (2+ on normal entries) {sum(r['flagged'] for r in neg)}/{len(neg)}")
    print(f"avg seconds per entry {sum(r['seconds'] for r in rows) / len(rows):.1f}")
    print("details saved to eval_journal_results.csv")


if __name__ == "__main__":
    main()
