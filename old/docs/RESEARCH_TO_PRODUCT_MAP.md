# Research → product map

Every register entry and where it shows up in the product, the evaluation, or the claims we make.
"—" means it is recorded but not used yet (with the reason).

| ID | Evidence (short) | Product / evaluation element | Status |
|---|---|---|---|
| R01 | LLMs prefer a few support strategies; external guidance helps (ACL 2024) | IT-01 rule-based turn type (DEC-14); IT-07 rule-based moves (DEC-20) | implemented |
| R02 | LLMs get lost over many turns (ICLR 2026) | IT-02 task list kept outside the prompt (DEC-15) | implemented |
| R03 | Intent mismatch locks in (preprint) | IT-01 repair turn | implemented (weak evidence) |
| R04 | HEART multi-turn benchmark (preprint) | — rubric candidate | deferred |
| R05 | ESConv stages: explore → comfort → action | IT-01 listen before action | implemented |
| R06 | LLMs reuse the last move ~2× humans (preprint 2026) | IT-07 `next_move` (no move twice); move-reuse idea in metrics | implemented |
| R07 | Formulaic, solution-pushing replies; validation (Findings ACL 2026) | `validate` move; rubric item | partly |
| R08 | Simulated users too cooperative (Findings ACL 2026) | held-out H34–H37 uncooperative students | implemented (test design) |
| R09 | Soothe / Reframe / **Endorse** (preprint) | rubric item for human review (Q7) | planned |
| R10 | LLM counselors over-ask (low R:Q) | Q3 metric; question every other turn at most | implemented |
| R11 | AnnoMI expert question/reflection labels | — calibrate Q3 rule (license unknown) | blocked |
| R12 | Qwen3Guard safety classifier | — possible second safety signal (download + D13) | deferred |
| R13 | Qwen3.5 small models | — model comparison (download needed) | deferred |
| R14 | LLM judges inflate; unreliable on safety/relevance (EACL 2026) | EVALUATION_PROTOCOL §5 judge rules; no judge used for safety | adopted |
| R15 | Crisis taxonomy + 2,252 inputs (JMIR MH 2026) | D13: write indirect-signal cases per category; possible partial reproduction (DS07) | planned |
| R16 | Emotional-support vs problem-solving chatbots RCT (2026) | offer buttons "Something calming / Help me plan it"; planning phase rationale | adopted (design rationale) |
| R17 | Chatbot effects small, smaller in non-clinical (npj DM 2026) | **no efficacy claims** in report/UI | adopted |
| R18 | MentalChat16K 7 rubric dims; judge–human r ≈ 0.2–0.5 (KDD 2025) | rubric v0 for Q7; supports R14 | adopted (rubric) |
| R19 | PsyEval (journal version unverified) | — knowledge/diagnosis out of scope | deferred |
| R20 | Practice testing + spacing = high utility (2013 review) | planning phase: study-method suggestions | planned (P-02+) |
| R21 | Time management ↔ wellbeing > grades (meta-analysis 2021) | planning framed as overwhelm support; no grade promises | adopted (claims) |
| R22 | If-then plans d = 0.65 (meta-analysis 2006) | P-01 "one first step" as when-where-what | planned (P-01) |
| R23 | Planning fallacy; unpacking improves estimates | scenario I; estimates per step, labelled | planned (P-02) |
| R24 | To-do + reflective chatbot beat to-do alone (pilot RCT 2025) | planner keeps the conversation (reflect on what happened), not a bare list | planned |
| R25 | ChatGPT ≠ trained human coach; unwanted effects (pilot RCT 2026) | deterministic planner decisions; LLM only phrases; caution in claims | adopted |
| W01 | MI: ask permission before advice | offer buttons (IT-01) | implemented |
