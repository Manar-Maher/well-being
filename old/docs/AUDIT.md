# Audit 2 — conversation quality (2026-10-27)

Scope: the support chat path in `chat_path_simple/` (current code). Earlier audit and the
requirement-by-requirement status live in `PROJECT_REGISTER.md`; this audit adds the
conversation-quality failures A–F from the 2026-10-25 chat.

## 1. Access check

| Source | Access | Note |
|---|---|---|
| ChatGPT share "Review Chatbot Improvements" | **Partial** | Your messages and the pasted terminal logs are readable. ChatGPT's own replies are **not** on the shared page, so its advice was not read. |
| `chat path/chat_path_simple/` (current code) | Full | Source of truth. |
| `chat path/chatpath - older drafts/23-10 chatbath/` | Full | **The 2026-10-25 transcripts came from this older build** (`scripts/chat_cli.py`, analysis-v2, reply-v3, qwen3:4b-instruct), not from `chat_path_simple`. So every failure had to be re-checked on the current code (section 4). |
| Ollama + qwen3:4b, qwen3:4b-instruct | Local | No downloads. |
| Git | Home-folder repo (`C:/Users/manar`) | Nothing committed. A project-level repo is recommended before committing anything. |
| Google Scholar / full-text papers | Search only | See `RESEARCH_REGISTER.md`; citation counts not collected. |

## 2. Actual message flow (current code)

```
cli.py  ->  ChatPath.handle(session, text | button)            chat.py
  button (not "say:")  -> press(): fixed rules, never qwen
  text:
   1. SafetyGate.assess(text, last 2 student msgs)            safety.py  [qwen call 1]
        level = max(qwen level, crisis-lexicon floor 2); qwen failure -> level 2
   2. level >= 2 -> fixed safety template, session.mode = "safety" (sticky)
   3. analyse(text, last 4 turns, known fields)               [qwen call 2]
        -> intent, emotions, stress, 6 fields; non-null values overwrite session fields
   4. boundary intents (diagnosis, medication, study question, other person, off-topic) -> fixed text
   5. enough_known? = desired_support OR (feeling AND trigger) OR request_human OR 3 questions asked
        no  -> next question from the bank (feeling, trigger, desired_support, ...)
        yes -> route() -> branch -> pick_strategy() -> support_reply()   [qwen call 3]
```

**Key finding (verified in code):** once `feeling` and `trigger` are known, step 5 is "yes" on
**every** later message (fields are never cleared), and `pick_strategy()` always returns a
library activity for every branch — even the "emotional" branch has `reach_out`. The activity
text is put into the reply prompt as "Strategy to use". So after the first two facts, *every*
typed message produces a new activity. This is an orchestration cause, not only a prompt cause.

## 3. Capabilities

| Capability | Status |
|---|---|
| Safety gate, fixed L2/L3 texts, sticky safety mode, fallback level 2, event log, Get help now | Implemented + unit-tested (32 tests) |
| Buttons: try / did it help / another / keep chatting / journal / education / correct / finish | Implemented + unit-tested |
| Listening without an activity | **Missing** — no turn type exists that replies without a strategy (except keep_chatting button) |
| Detecting "you're not listening" (correction) | **Partial** — `correction` is an analysis intent but `handle()` never uses it |
| Multiple tasks/deadlines | **Missing** — one `trigger` slot, overwritten by each message |
| Deadline vs duration vs time available | **Missing** — only `duration` exists |
| Fields with evidence/source | **Missing** (also FR-MH-CON-05) |
| Latency ≤ 5 s | **Fails** (D04) |

## 4. Failures A–F on the current code

Baseline evidence: `results/old/replay_dev_baseline.jsonl`, `results/old/replay_heldout_baseline.jsonl`
(numbers in ENGINEERING_JOURNAL.md, IT-01).

| | Failure | Root cause (code) | Confidence |
|---|---|---|---|
| A | Activity every turn | `handle()` step 5 + `pick_strategy()` always returns one (section 2) | High — read in code, confirmed by replay |
| B | Ignores "I already told you" | `correction` intent unused; repeated route → same kind of reply | High (code) |
| C | Loses earlier tasks / short follow-ups | single `trigger` slot; context = last 4 turns only | High (code); model part unmeasured |
| D | Unsupported fields | prompt-only control; no evidence check in code | Medium — current prompt is stricter than the 23-10 one; replay measures it |
| E | Deadline stored as duration | no deadline field exists in the schema | High (schema) |
| F | Same offer again and again | A + no record of "offered and declined"; buttons identical after every support turn | High (code) |

Additional findings from the replay:
- **D21 (new):** "can you give me something to calm down right now?" → qwen intent `request_human`,
  no `desired_support` → routed to campus support instead of a calming activity.
- **D (partly better than the old build):** the current analysis prompt no longer invents
  intensity/impact/calming. Still: "ugh today was long" → feeling "overwhelm"; "passed my driving
  test" → feeling "passing". Fields have no evidence or source label.
- **C/E show up in reply text:** "1 hour grad project" → "Your grad project is due in 1 hour" (invented deadline).

## 5. Roadmap

**P0 — safety / integrity**
- D16 counselor review of L2/L3 + help texts, real contacts (blocker for any real student).
- D13 more unseen safety cases (team-written); re-run `eval_qwen.py` after any safety change.
- ✅ D21 explicit calm request routed to campus support — IT-05 (DEC-18).

**P1 — conversation quality**
- ✅ IT-01 listen first / repair / ask before offering (A, B, F) — accepted provisionally.
- ✅ IT-02 task & time state (C, E) — accepted provisionally (DEC-15); left: D23 below.
  Original plan: a small `tasks` list in the session, each with `name`,
  `due` (as the student said it, e.g. "in 3 days"), `time_available`, `source: stated`; filled only
  from explicit words; short follow-ups ("1 hour grad project") attach to a known task or trigger one
  clarifying question. Replaces the single `trigger` slot for academic tasks. Acceptance: T01/H08
  keep all tasks; no deadline stored as duration; no invented deadline in reply text.
- ✅ D23 answer before asking — IT-03, accepted provisionally (DEC-16).
- ✅ D24 own-task questions not off-topic — IT-04 (DEC-17).
- D25 real off-topic missed (pizza); D26 reaction restates a question instead of answering.
- ✅ IT-07 repeated questions (D08) — varied moves + question memory (DEC-20). Was planned as: track questions asked; vary or drop the closing question.
- Field evidence (D, CON-05): each field stores the student phrase it came from; drop values with no matching phrase.

**P2 — usefulness**: exec-function planning with the student's own tasks (D06, needs IT-02);
quick-start buttons (D15); session branch kept stable (D09).

- D27 safety gate fires on project talk ("do it alone") — team + counselor review.

**P3 — performance / polish**: latency (D04, ~14 s vs 5 s target); next-visit check-in (D10);
consent gate (D11); language scope (D17).
