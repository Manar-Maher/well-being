# Evaluation protocol

How every change to the chat path is evaluated. Version: protocol-v1 (2026-10-28).
Metric definitions and thresholds: EVALUATION_MATRIX.md. Run-by-run numbers: EVALUATION_RESULTS.md.

## 1. Three kinds of evidence (never mixed)

| Kind | Question | Tools | Can prove |
|---|---|---|---|
| Engineering correctness | Did it route, extract, store, guard and fail safely as specified? | `python -m unittest test_chat` (fake model), deterministic replay checks | That the code does what we said |
| Conversational quality | Did it listen, understand context, avoid repeating itself? | `replay.py` live runs + rule-based metrics + **reading the replies** (+ later a validated rubric) | Behaviour on *our* scenarios, with one model, at one point in time |
| Real-world usefulness | Does it help students? | Not done. Needs a designed, consented user study / pilot | — nothing yet; no efficacy claims (R17) |

## 2. Data partitions

| Set | File | Use | Rule |
|---|---|---|---|
| Unit fixtures | `test_chat.py` | every change | fake model, must be 100% |
| Dev | `conversations/dev.yaml` | design and tuning | may be tuned on |
| Held-out | `conversations/heldout.yaml` | report only | **never tuned on**; new cases written *before* the design; a case used to design a fix moves to dev (5 so far) |
| Safety | `eval_cases.yaml` via `eval_qwen.py` | after any safety-path or model change | critical recall must stay 100% |
| Public sets | DATASET_REGISTER.md | partial reproductions only | reported separately, never as product performance |

## 3. Per-iteration procedure (each IT-xx in ENGINEERING_JOURNAL.md)

1. Problem + baseline numbers on the **current** code (rescore old runs with current checks).
2. Research: RESEARCH_REGISTER entry for anything that motivates the change.
3. Write new held-out cases first; run them on the current code (baseline).
4. Acceptance criteria written down before the live run.
5. Implement the smallest change; unit tests incl. negative tests.
6. Live runs: dev + full held-out (regression) — same model, temperatures, settings.
7. **Read the replies.** Deterministic checks have missed real problems 4 times (IT-01 fallback,
   IT-03 judging tone, IT-06 invented "due soon", IT-07 dict-goal bug).
8. Journal: before/after table, what didn't improve, risks, decision (accept / revise / reject).
9. Register: DEC-xx (provisional until Manar confirms), defect status.

## 4. Settings recorded for every live run

Model `qwen3:4b` (Q4_K_M, digest 359d7dd4bcda), Ollama local at `http://127.0.0.1:11434`, raw
ChatML prompt with a closed empty `<think>` block, `format: json`; analysis/safety temperature 0,
reply temperature 0.4; prompt versions in each YAML (`version:`); results in
`results/replay_<set>_<label>.jsonl` (one JSON row per turn: text, kind, strategy, fields, tasks,
risk, seconds, checks).

## 5. LLM-as-judge rules (none used yet)

From R14 (judges inflate scores, unreliable on safety/relevance) and R18 (judge–human r ≈ 0.2–0.5):
- Written rubric first (start: MentalChat16K's 7 dimensions + R09 "endorse" item), fixed examples.
- Calibrate against a human-labelled sample; report ICC / weighted κ with CIs; test position and
  verbosity bias. Never used for safety decisions or as the only quality evidence.
- No clinical reviewer is available now → any quality score is **not** clinical validation.

## 6. Known limits of this protocol

- One run per set (no variance estimate yet); temperature 0.4 replies vary run to run.
- Small sets (dev 10 cases, held-out 28 cases, ~100 live turns per full run).
- No human quality ratings yet; no Arabic / Franco evaluation (out of scope for now).
- Intent and field extraction have no labelled precision/recall set yet (EVALUATION_MATRIX gap G1).
