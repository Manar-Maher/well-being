# Knowledge page — ideas, methods, data and models for the chat path

Checked 2026-10-28. Paper details are in RESEARCH_REGISTER.md (R-ids), datasets in
DATASET_REGISTER.md (DS-ids). Everything below is a **hypothesis to test** on our own dev /
held-out cases, not a proven improvement. Status words: *verified* = venue/ID confirmed on the
official page (mostly abstracts, not full papers).

---

## 1. The problem we want to solve next: "the bot's questions all look alike"

What we see (replays 2026-10-27/28):
- Listening replies almost always end with the same kind of question:
  "What would help you feel a bit more grounded / manageable / in control right now?"
- The question bank asks fixed sentences in a fixed order ("How are you feeling right now, in a
  word or two?" → "Is there something in particular that's causing this…?" → "What would help most…?").
- Replies start the same way ("It sounds like…", "I hear…", "Got it, …").
- Our replay metric only catches **exact** repeated questions (dev 3–4/15 turns); near-repeats
  ("lighter" vs "more manageable") are not counted.

What research says (all English, mostly 2025–2026):

| Finding | Source | Strength |
|---|---|---|
| LLM supporters reuse the move from the previous turn ~2× as often as humans (0.50–0.56 vs 0.27); normal similarity metrics miss it | R06 Zhan et al. 2026 | Preprint |
| Rewarding "a new move each turn" cut repetition 26% on a 4B model | R06 (RL training) | Preprint |
| LLM supporters over-ask: low reflection-to-question ratio (R:Q) | R10 CAMI 2025 (+ other MI papers in search) | Preprint; numbers not read |
| Support replies are formulaic and push solutions; validating first reduces this | R07 Son et al., Findings ACL 2026 | Peer-reviewed |
| LLMs stick to a few strategies; guidance from **outside** the model fixes it better than self-correction | R01 Kang et al., ACL 2024 | Peer-reviewed |
| MI practice: reflections should outnumber questions (MITI: R:Q ≈ 1:1 "fair", ≈ 2:1 "good") | MITI coding manual (prior knowledge, **not re-checked this session**) | Practice standard |

So the evidence points the same way as IT-01: **pick the move in code, let qwen only phrase it.**

---

## 2. Methods we can actually use (laptop, no training, no downloads)

### M1. Choose the "move" for each listening turn in code (from R06 + R01 + ESConv labels)
Moves (ESConv strategy names, DS01): *reflection of feelings*, *restatement*, *affirmation /
validation*, *open question*, *(offer — already IT-01)*.
Rule: never the same move twice in a row; at most one question every other listening turn
(→ R:Q ≥ 1). The reply prompt gets one line, e.g. `Move: reflection of feelings — no question`.
Code checks it: a "no question" turn whose reply has "?" → the question sentence is cut.

### M2. Memory of questions already asked
Keep the normalised questions the bot asked this session; a new question that shares most of its
content words with an old one (e.g. Jaccard ≥ 0.6) is cut. Also give qwen the list ("already
asked: …"). Cheap, deterministic, testable.

### M3. Question-bank variety
2–3 phrasings per bank question, rotated; skip a bank question when the answer is already in the
message (e.g. the cause was given with the feeling).

### M4. Measure it properly (needed before any of the above)
New replay metrics, per run:
- **R:Q ratio** = turns with a reflection and no question / turns with a question (rule: "?" in reply).
- **Near-repeat question rate** = questions with content-word Jaccard ≥ 0.6 to an earlier one.
- **Move reuse rate** (R06's metric) = share of listening turns whose move equals the previous one.
- **Same-opening rate** = replies starting with the same first 3 words as an earlier reply.
These are rule-based (no LLM judge), so they're reproducible.

### Ideas considered and not chosen now
- RL / fine-tuning for diversity (R06 MINT, R07 EVA): needs GPUs and data → out of scope.
- An LLM "router" call to pick the move: +4 s per turn (D04 already ~15 s) and the same bias (R01).
- Higher temperature: more random wording, not more varied *moves*, and riskier.

---

## 3. Other ideas worth testing later (from the mandate's list + the research)

| Idea | Problem it solves | Evidence | Simplest test |
|---|---|---|---|
| Uncooperative test students ("idk", "whatever", topic jumps, irritation) | Our tests are too polite | R08 (Findings ACL 2026) | 5 new held-out cases with those traits |
| "Endorse" check in review: does the reply agree that things are hopeless / someone is to blame? | Supportive tone can hide harmful agreement; lay raters miss 40% | R09 (preprint) | Add to the human-review rubric; count cases |
| Validation level in replies (acknowledge → reflect → normalise) | Formulaic replies | R07 | Rubric item first, then maybe a move |
| Smaller model for the analysis call | ~15 s per turn (D04) | Model cards (R13) | Run the same dev set with qwen3.5:2b / qwen3:1.7b for analysis only; compare field accuracy + time |
| Second safety signal (Qwen3Guard-Gen-0.6B) | Safety relies on one 4B call + word list | R12 | Run eval_cases.yaml through it; never replace the current gate without D13 results |

---

## 4. Models (Qwen, via Ollama) — sizes checked 2026-10-28, **nothing downloaded**

Already on the laptop: `qwen3:4b` (2.5 GB), `qwen3:4b-instruct` (2.5 GB).

| Model | Download | Why consider it | Caveats |
|---|---|---|---|
| qwen3.5:4b (q4_K_M) | **3.3 GB** | Newer (Feb–Mar 2026), Apache-2.0, IFEval 89.8 reported, 201 languages (Arabic later) | Thinking on by default → must send `enable_thinking: false`; our raw-prompt trick may need changes; may be slower on a 6 GB GPU |
| qwen3.5:2b (q4_K_M) | **1.9 GB** | Candidate for the analysis call only (speed) | Field accuracy unknown — must beat qwen3:4b on our cases |
| qwen3.5:0.8b (q8_0) | **1.0 GB** | Smallest; maybe for intent/off-topic only | Probably too weak for safety; test only for non-safety calls |
| qwen3:1.7b (q4_K_M) | **1.4 GB** | Same family as now (same prompt format) → easiest A/B for speed | Older than 3.5 |
| qwen3:0.6b | **0.52 GB** | Cheapest speed test | Likely weak |
| Qwen3Guard-Gen-0.6B | GGUF size not confirmed (community quantizations) | Safety categories incl. Suicide & Self-Harm, Apache-2.0 | Built to moderate content, not to grade distress 0–3 |

Rule for any switch: same dev + held-out + `eval_qwen.py` safety set, same settings, before/after
table; the safety eval must not get worse. Each download only with Manar's OK.

---

## 5. Datasets (details in DATASET_REGISTER.md)

- **ESConv (DS01)** — best fit for *evaluation*: its supporter strategy labels match our moves.
  Academic-use-only notice (grad project = academic). Small download, but still: ask first.
- **AnnoMI (DS02)** — expert labels for question vs reflection → calibrate the R:Q rule.
  License must be read first.
- ExTES / AugESC — synthetic or unclear license → not now.
- Our own dev / held-out sets stay the main evidence; public-dataset numbers are reported separately.

---

## 6. IT-07: varied moves instead of the same question — **done 2026-10-28** (results in ENGINEERING_JOURNAL.md)

1. M4 metrics first, on the current code (baseline).
2. Write held-out cases first: long listening chats (6–8 turns) incl. uncooperative replies (R08).
3. M1 + M2 (move chosen in code, no move twice in a row, question memory); M3 bank phrasings.
4. Accept if: near-repeat questions and move reuse go down on held-out, R:Q ≥ 1, no regression on
   the other checks or safety; read the replies (the checks have missed things 3 times already).
