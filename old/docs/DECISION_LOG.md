# Decision log

To keep **one** source of truth, decisions are recorded in `PROJECT_REGISTER.md` §2 (DEC-01 …),
each with its evidence and status (provisional until Manar confirms). This file is the index for
the research-driven iterations.

| Decision | Iteration | What | Evidence | Status |
|---|---|---|---|---|
| DEC-07 | eval 2026-10-18 | Keep `qwen3:4b`, not `qwen3:4b-instruct` | crisis recall 9/9 vs 7/9 | provisional |
| DEC-14 | IT-01 | Listen first; activity only on request; ask permission | R01, W01, replay 21/25 → 2/25 | accepted |
| DEC-15 | IT-02 | Task list `{name, due, time}`; hours rule; clarify once | R02, held-out 16/38 → 37/38 | accepted |
| DEC-16 | IT-03 | Neutral reaction before bank question; good news skips bank | replay | accepted |
| DEC-17 | IT-04 | Own-task questions are not off-topic (rule) | replay 3/4 → 0/4 | accepted |
| DEC-18 | IT-05 | Calm words + no person words → calming | unit tests (not reproducible live) | accepted |
| DEC-19 | IT-06 | Questions get an answer line | dev 35/35 | accepted |
| DEC-20 | IT-07 | Rule-chosen moves, question memory, offer every 3 turns | R06, R10, long held-out near-repeat 23% → 0% | **provisional** |
| DEC-21 | IT-08 | Ollama via 127.0.0.1 (localhost cost 2 s per call); analysis prompt stays v2 (compact v3 and trimmed v2b both **rejected**: fewer held-out checks passed); listen-path questions get an answer | speed.py 15.3 → 9.0 s; ablation v2 117/119 vs v2b 112/119 | **provisional** |
| DEC-22 | phase gate | Start the planning phase (offline development) with D16/D27/D13 as open, documented blockers for real-student use | readiness check in EVALUATION_RESULTS | **provisional** |
