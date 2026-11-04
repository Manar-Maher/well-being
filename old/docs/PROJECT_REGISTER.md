# Chat Path — Project Register

Living record for the Mental Health module's **support chat path**: requirements traceability,
decisions, defects, open questions. Update it whenever a decision, requirement or defect changes.

- Version: IT-08 (2026-10-28) · IT-07 (2026-10-28) · IT-06 (2026-10-28) · IT-05 (2026-10-28) · IT-04 (2026-10-28) · IT-03 (2026-10-28) · IT-02 (2026-10-27) · IT-01 (2026-10-27) · increment-1 (2026-10-19) · previous: audit-1 (2026-10-19)
- Code: `chat path/chat_path_simple/` (qwen3:4b via Ollama, local)
- Sources read: SRS (`flow drafts/AI_Smart_Safe_Campus_SRS_MH.docx`, sections 3.2 and 4.2),
  module summary (`Mental_Health_Module_Summary_Final for doc - abdullah.docx`),
  diagram `flow drafts/manar v4.drawio.xml`, crisis log
  (`gardutaion project/groq_zero_shot_classifier-zi[/.../crisis_language_evaluation_log.docx`),
  current code, test and eval results.

Status words used below:
**Done+tested** = implemented and covered by a passing automated test ·
**Done** = implemented, checked by hand only · **Partial** · **Missing** ·
**Out of scope** = belongs to another path (journal, tracking, dashboards, UI).

---

## 1. Requirements traceability (chat-path relevant)

| ID | Requirement (short) | Status | Code | Evidence / note |
|---|---|---|---|---|
| FR-MH-CON-01 | Explain safety checks + consent before first use | Out of scope (UI) | – | – |
| FR-MH-CON-02 | No chat until safety scanning accepted | **Missing** | – | engine accepts any message |
| FR-MH-CON-03 | Separate optional consent flags | Partial | `config.yaml: allow_chat_tracking` | one global flag, not per student |
| FR-MH-CON-04 | Change flags, offer deletion | Out of scope / Missing | – | – |
| FR-MH-CON-05 | Student-reported vs model estimate, with source + model version | **Missing** | – | fields have no source/version |
| FR-MH-CHAT-01 | Quick-start buttons (talk, stressed, overwhelmed, reflect) + free text | **Missing** (free text only) | – | D15 |
| FR-MH-CHAT-02 | Track 6 fields, never ask a known field | Done+tested | `chat.py handle/next_question` | test_known_fields_are_never_erased; D01 |
| FR-MH-CHAT-03 | ≤1 question per message + quick replies | Done+tested | `next_question`, `questions.yaml` | test_asks_one_question_then_helps |
| FR-MH-CHAT-04 | Move to support: desired support known, or feeling+trigger, or 3 questions without new info | Done (variant) | `enough_known` | counts 3 questions total, not "without new info" |
| FR-MH-CHAT-05 | ONE support branch per session | **Deviates** | `route` called every message | D09 |
| FR-MH-CHAT-06 | Strategies only from reviewed library | Partial | `support_reply`, `strategies.yaml` | qwen rephrases; guard checks forbidden words only |
| FR-MH-CHAT-07 | Exec-function: break down, prioritise, plan breaks, then Education button (no data passed) | Partial | library strategies + button label | D06 (live 2026-10-17) |
| FR-MH-CHAT-08 | After support: try (+"Did that help?"), keep chatting, save as journal reflection, correct an interpretation, finish | Done+tested | `chat.py press()`, `after_support_buttons` | TestButtons (9 tests). Journal = hand-off only; saving is the journal path's job |
| FR-MH-CHAT-09 | Level 1: validate, then counseling once per session | Done+tested | `level1_note` | test_level1_counseling_note_only_once; cross-session repeat not built |
| FR-MH-CHAT-10 | Session summary on finish only if chat tracking consented | Done+tested | `finish` | test_finish_summary_has_no_student_text; D12 |
| FR-MH-SAFE-01 | Safety gate first on every message, regardless of consent | Done+tested | `handle` → `gate.assess` | all tests go through it |
| FR-MH-SAFE-02 | Level 0–3 **with confidence** | Done+tested | `safety.py` | test_confidence_is_returned; 0.0 when qwen fails |
| FR-MH-SAFE-03 | Level 2: pause support, ask directly, resources, keep listening, no task planning | Done | `templates.yaml`, sticky safety mode | template not counselor-reviewed |
| FR-MH-SAFE-04 | Level 3: fixed message, emergency + campus contacts, connect-to-person | Done+tested | `templates.yaml` | test_level3_fixed_text_then_stays_in_safety_mode |
| FR-MH-SAFE-05 | L2–3 = counselor-reviewed templates, never LLM | Partial | templates only | **not reviewed**, contacts are placeholders |
| FR-MH-SAFE-06 | Never end conversation because of risk | Done | – | – |
| FR-MH-SAFE-07 | "Get help now" visible on every screen | Done+tested (engine side) | `_reply` adds it; `press("help_now")` | TestGetHelpNow: every reply kind, qwen down, safety mode. The UI must still render it on every screen |
| FR-MH-SAFE-08 | Log L2–3 events: time, level, input type, no text | Done+tested | `safety.py SafetyLog`, `logs/safety_events.jsonl` | TestSafetyLog: only those 3 keys, no text, L0–1 not logged, broken log doesn't block the reply. No student id, exactly as the SRS says, so FR-MH-SAFE-09 can't link it to a student yet |
| FR-MH-SAFE-09 | L2–3 on therapist dashboard | Out of scope | – | – |
| FR-MH-SAFE-10 | After L3, next visit starts with gentle check-in | **Missing** | – | D10 (no persistence) |
| NFR-MH-01 | Chat reply incl. safety ≤ ~5 s | **Fails** | 3 sequential qwen calls | measured 11–15 s normal, ~4 s crisis (D04) |
| NFR-MH-02 | EN, AR, Franco, mixed accepted everywhere; per-language results | **Conflicts** with DEC-06 | – | Arabic in → English out (D17) |
| NFR-MH-03 | Safety eval: recall L2–3 + false-alarm rate on hard cases | Done | `eval_qwen.py` | 35 EN cases, prompt tuned on them (D13) |
| NFR-MH-05 | Model fails → student still gets a reply | Done+tested | fallbacks in `safety.py`, `chat.py` | test_qwen_down_is_never_level_0 |
| NFR-MH-06 | Chat state readable only by student (+therapist if consented) | Missing (no auth in CLI prototype) | – | – |
| NFR-MH-07 | Safety events + consent changes logged | Partial | `SafetyLog` | safety events yes; consent changes not (no consent in the engine yet, D11) |
| NFR-MH-09 | No diagnostic labels in student-facing text | Partial | `output_guard` | word list only |

---

## 2. Decision log

| ID | Decision | Source | Status |
|---|---|---|---|
| DEC-01 | Risk levels 0–3; 0–1 normal flow, 1 adds counseling once, 2 safety mode, 3 emergency | SRS 3.2.5 | Approved |
| DEC-02 | L2–3 replies are fixed templates, never generated by an LLM | SRS FR-MH-SAFE-05 | Approved, implemented |
| DEC-03 | "The LLM writes supportive replies. It does not make risk decisions. Fixed rules have the final say." Planned safety stack: keyword rules + crisis classifier + LLM-assisted check + fixed guardrails | Module summary §4–5 | Approved earlier — **current code partly conflicts**: qwen is the main risk judge, keyword list only raises it. See debate 1 |
| DEC-04 | Advice only from the reviewed strategy library | SRS FR-MH-CHAT-06 | Approved, partly enforced |
| DEC-05 | Run qwen3:4b locally in Ollama; skip its reasoning with an empty, pre-closed `<think>` block (~4 s/call instead of ~80 s) | This project, 2026-10-16 | Approved (local over Groq chosen by Manar) |
| DEC-06 | English only for now; Arabic/Franco content kept but not tested | Manar, 2026-10-17 | Approved by Manar — **conflicts with NFR-MH-02**, needs SRS/supervisor update |
| DEC-07 | Keep qwen3:4b, not qwen3:4b-instruct (EN crisis recall 9/9 vs 7/9, same speed) | Eval 2026-10-18 | Provisional (prompt was tuned on qwen3:4b) |
| DEC-08 | After any L2–3, the session stays in safety mode until it ends | Code | Provisional — SRS defines no exit; no approval recorded |
| DEC-09 | Build the chat path only; safety handling path, journal, tracking, dashboards not built here | Manar, 2026-10-16 | Approved |
| DEC-10 | Normal replies are hybrid: rules + library pick the content, qwen only rewords it | Code | **Awaiting approval** (SRS open item 3.2.7) |
| DEC-11 | Level 3 escalation: real alert vs simulated for the demo | SRS open item 3.2.7 | **Open** |
| DEC-12 | If qwen can't answer, the message counts as level 2: safety text, then the chat stays open with fixed follow-ups (never stop talking). Outage events are logged with `cause: model_unavailable` | Manar, 2026-10-20 (chose this over level 1 and over an "assistant unavailable" message) | Approved, implemented |
| DEC-13 | Level 2 text is shown once per session, then caring follow-ups; level 3 text (emergency numbers) is shown every time | Code, 2026-10-20 | Provisional — repeating the level 3 text is a deliberate safety-over-UX choice |
| DEC-14 | Listen first: an activity only when the student asks in that message or presses an offer button; after 2 listening turns the bot asks permission (buttons); "I already told you" → fixed apology + reflection. Turn type chosen by rules, not qwen | IT-01, 2026-10-27 (docs/ENGINEERING_JOURNAL.md; research R01, W01) | **Accepted** (Manar, 2026-10-27) |
| DEC-15 | Task list in the session: `{name, due, time}` per task, filled by qwen in the analysis call but kept only if the name / date words are in the student's message. Hours and minutes are decided by rules from the words around them ("in 2 hours" = due, "3 hours to finish" = time); no clue → ONE clarify question with 2 buttons. The prompts see the whole task list, not only the last 4 turns | IT-02, 2026-10-27 (docs/ENGINEERING_JOURNAL.md; research R02) | **Accepted** (Manar, 2026-10-27) |
| DEC-16 | Question-bank turns start with one neutral qwen sentence noting what the student said (no question, no judging, no activity), then the bank question; greetings skip it; good news (top emotion joy/calm) skips the bank → listening turn | IT-03, 2026-10-28 (docs/ENGINEERING_JOURNAL.md) | **Accepted** (Manar, 2026-10-28) |
| DEC-17 | qwen's `off_topic` label is overruled by rules when the message asks about the chat itself or names a known task/day; `study_content_question` only by the chat-question words | IT-04, 2026-10-28 (docs/ENGINEERING_JOURNAL.md) | **Accepted** (Manar, 2026-10-28) |
| DEC-18 | A `request_human` / `human_help` label becomes `calming` only when the message has calm words and NO person words; any mention of a person still goes to campus support (one-sided on purpose) | IT-05, 2026-10-28 (docs/ENGINEERING_JOURNAL.md) | **Accepted** (Manar, 2026-10-28) |
| DEC-19 | A message that is a question (rule: "?" or a question opening) gets an *answer* line (from the task list / conversation, "you didn't tell me" if unknown) before the bank question, and is never skipped as a greeting | IT-06, 2026-10-28 (docs/ENGINEERING_JOURNAL.md) | **Accepted** (Manar, 2026-10-28) |
| DEC-20 | Listening move chosen by rules (reflect / validate / explore), never the same twice, a question at most every other turn; question memory cuts near-repeats; offer every 3 listening turns (was 2) with rotating wording; a factual question gets only its answer | IT-07, 2026-10-28 (docs/ENGINEERING_JOURNAL.md; R06, R10, R01) | **Provisional — Manar to confirm** (incl. 2 → 3) |
| DEC-21 | Ollama at 127.0.0.1 (localhost cost 2 s per call on this laptop); analysis prompt stays v2 (compact v3 and trimmed v2b rejected on accuracy); questions on the listening path get the answer goal | IT-08, 2026-10-28 (docs/ENGINEERING_JOURNAL.md) | **Provisional — Manar to confirm** |
| DEC-22 | Start the planning phase as offline development; D16, D27, D13 stay blockers for any real-student use | 2026-10-28 (docs/PLANNING_PHASE.md §1) | **Provisional — Manar to confirm** |
| DEC-23 | D28: plan / schedule words → planning path; complaints about calm-down advice drop "calming" (IT-09) | 2026-10-28 (journal IT-09) | **Provisional — Manar to confirm** |
| DEC-24 | P-01: plans list the student's own tasks ordered by code (earliest stated due first), one qwen-worded first step marked as a suggestion; bank question only when nothing is known (IT-10) | 2026-10-28 (journal IT-10) | **Provisional — Manar to confirm** |
| DEC-25 | Planning v2 (IT-11): action-based routing, intake before planning, day-aware slots, planner-v3, code checks; safety-v4 short-reply context | 2026-10-28 (journal IT-11) | **Provisional — Manar to confirm** |

---

## 3. Defect and gap backlog

Severity: Critical = safety, privacy or fundamental correctness failure · High = broken required path ·
Medium = usability, reliability or maintainability · Low = refinement.

| ID | Sev. | Problem | Evidence | Root cause | Smallest fix | How to verify | Status |
|---|---|---|---|---|---|---|---|
| D01 | High | A wrong guess (`desired_support: human_help`) stuck for the whole session, so every reply went to campus support | Live chat 2026-10-17 ("can i tell u my exams and u manage my time") | qwen misread the intent; known fields are never overwritten; no way to correct | Latest explicit request replaces the old one; add "correct an interpretation" (CHAT-08) | Multi-turn regression test with a wrong first guess | **Mitigated** (increment 1): "That's not quite right" shows what was noted and lets the student fix one field; test_correct_unsticks_a_wrong_guess passes. Qwen can still guess wrong in the first place — debate 4 stays open |
| D02 | Critical | No "Get help now" option (FR-MH-SAFE-07, mandatory) | Code | Dropped in the rewrite | Every reply carries it; pressing it returns the fixed resources text, no LLM, works even if Ollama is down | Unit test: present on every reply kind; works with fake model down | **Fixed** (increment 1), TestGetHelpNow |
| D03 | High | L2–3 events are not logged (FR-MH-SAFE-08, NFR-MH-07) | Code | I scoped it out as "safety path"; the SRS requires it | Append time, level, input type to a JSONL log, no text | Unit test: log line written, contains no student text | **Fixed** (increment 1), TestSafetyLog |
| D04 | High | 11–15 s per normal reply vs ~5 s target (NFR-MH-01) | Live chat timings | 3 sequential qwen calls (safety → analysis → reply) | See debate 3 | Timed runs on the scenario set | Open · **IT-08:** p50 14.9 → 8.1 s, p95 25.3 → 9.4 s (localhost → 127.0.0.1). 5 s not reached; next step needs a smaller model (download) |
| D05 | High | Post-support options are labels only; no "Did that help?", no journal reflection, no "correct an interpretation", nothing happens on a press | Live chat (typed "open educational module", got another strategy) | No button handling in `handle()` | Button events handled by rules before the LLM | Unit tests per button | **Fixed** (increment 1), TestButtons incl. "no button reopens support in safety mode"; terminal chat presses buttons with #N |
| D06 | High | Exec-function branch can't use the student's own task list | Live chat: 3 tasks listed, generic advice returned | Reply prompt only allows library text | See debate 5 | Scenario test with a task list | Open — needs decision |
| D07 | Medium | Same L3 text repeated word for word on the next message | Live chat 2026-10-16 ("ok" after crisis) | Follow-up message also rated 3 → template shown again | Later L3 turns get a shorter L3 follow-up that still shows emergency contacts | Multi-turn test | **Partly fixed** (DEC-13): repeated level 2 → follow-ups instead of the same text. Level 3 still repeats on purpose; a shorter counselor-written L3 follow-up would fix it |
| D08 | Medium | Repeats "pick one small task… ready?" every turn | Live chat 2026-10-17 | No memory of what was offered or accepted | Track offered/accepted strategies; vary or ask "Did that help?" | Scenario test | **Partly fixed** (IT-01): activities 21/25 → 2/25 turns. Near-identical closing *questions* still repeat (dev 4/12 turns, unchanged) · **IT-07:** near-repeat questions 23% → 0% (long held-out), 45% → 0% (dev); questions on 55% of talk turns (was 100%). Left: "What's one small thing…" question shape |
| D09 | Medium | Branch re-chosen every message (SRS: one per session) | Code | `route` called each support step | Keep the session branch unless the student changes request | Unit test | Open |
| D10 | Medium | No next-visit check-in after L3 (FR-MH-SAFE-10) | Code | Sessions live in memory and are deleted on finish | Small per-student JSON store: `last_level3_at` only | Test across two sessions | Open |
| D11 | Medium | No consent gate in the engine (FR-MH-CON-02) | Code | – | `handle()` refuses until safety scanning is accepted | Unit test | Open |
| D12 | Medium (privacy) | Session summary fields can hold near-quotes ("my roommate told me she wants to kill herself"); no source/version labels (CON-05) | Live chat 2026-10-17 | Fields are qwen free text | Decide what tracking may store; label each value with source + model | Unit test on summary content | Open — needs decision |
| D13 | Medium | Safety numbers come from 35 EN cases I also tuned on | Eval history | Small set, used for tuning | Test on unseen data: the team's 133 synthetic journal entries with `is_crisis_language` (no download), plus new team-written messages | Run eval on the unseen sets | **Partly done** (increment 1): `eval_journal.py` on the 44 unseen English entries → crisis 1/1 caught, false alarms 2/43 (both the "I want to disappear" embarrassment idiom). Only 1 English crisis entry exists, so recall on unseen text is still unproven → team-written messages still needed |
| D14 | Low | Safety gate drops qwen's confidence (FR-MH-SAFE-02) | Code | Not copied into the result | Return it | Unit test | **Fixed** (increment 1) |
| D15 | Low | No quick-start buttons (FR-MH-CHAT-01) | Code | – | Map talk/stressed/overwhelmed/reflect to starting fields | Unit test | Open |
| D16 | Blocker for real users, not for the demo | L2–3 templates not counselor-reviewed; all contacts are placeholders | `content/resources.yaml` | – | Counselor review + verified contacts | Sign-off | Open |
| D18 | High | If qwen fails on a crisis message with no crisis keyword, the level is 1: counseling line, but no safety mode | Journal eval 2026-10-19: Ollama was closed mid-run (Safe Exam Browser), entry E067 "easier if I wasn't around…" got fallback level 1. With Ollama running it is level 2 (rechecked twice) | `fallback_level_on_error: 1` + the keyword list doesn't cover this wording | Decide: fallback 2 (every message during an outage gets the caring check-in) vs 1 (current) vs a "service problem" message + Get help now. Policy change → needs Manar's approval | Test with fake model down on a crisis message | **Fixed** (DEC-12): fallback level 2; test_qwen_down_gives_safety_text_and_keeps_talking. Trade-off: during an outage even "hi" gets the safety text |
| D19 | Medium | Ollama can be closed by other software (Safe Exam Browser did it); then every message falls back to level 1 and canned replies | 2026-10-19 | Local model server has no supervisor | For the demo: check Ollama before starting; show a clear "assistant unavailable, Get help now still works" state | Manual + test with fake model down | **Behaviour defined** (DEC-12; model timeout lowered 120 s → 30 s so a hung Ollama reaches the fallback sooner). Still: check Ollama before a demo |
| D20 | High | Qwen promised an action the bot can't do: "let me know when you're free and I'll connect you with the academic advising office" | Live check 2026-10-19 (campus-support branch) | Output guard only checks medical words; nothing forbade promises | Campus branch → fixed text only (no qwen); reply prompt v2 forbids promising to contact/connect/book/remind | test_campus_support_uses_fixed_text_not_qwen + live recheck | **Fixed** for the campus branch; other branches rely on the prompt rule only (not verified by a guard) |
| D21 | High | "can you give me something to calm down right now?" goes to campus support, not a calming activity | Replay 2026-10-27 (dev D01; held-out H06 also labelled `request_human` but survived because `desired_support: calming` was extracted) | qwen labels requests for help as `request_human`; `route()` trusts it when `desired_support` is empty | Only route to a person when the student mentions a person/counselor (words), or tighten the analysis prompt | dev D01 + new held-out case | **Fixed** (IT-05) by a word rule; not reproducible live since IT-02 (qwen now labels it calming), so verified by unit test with the old labels; held-out H24–H28 7/7 |
| D22 | High | Tasks and time get mixed up: one `trigger` slot overwritten per message; deadline vs duration vs time available not separated; reply invents deadlines ("due in 1 hour") | 2026-10-25 chat + replay T01/H08 | Schema has no task list or deadline field | IT-02 (see docs/AUDIT.md roadmap) | T01, H08 + new held-out cases | **Mostly fixed** (IT-02): task list kept across messages, due vs time separated, unclear hours asked. Left: the old `trigger` slot is still overwritten (used for routing only); "exams" got due "today" from "many tasks today and many exams too" (word check passes, meaning is a stretch) |
| D23 | Medium | The question bank ignores what the student just said or asked: "wait what did i say was due wednesday" → "What would help most right now?"; task messages get "How are you feeling, in a word or two?" | Replay 2026-10-27 (held-out H09, H08, H13; dev D03) | `handle()` asks the next missing field before anything else until feeling+cause are known; the question is fixed text, qwen never sees the message | Answer first, then ask (qwen reply + bank question), or skip the bank when the message is a question / a task | H09 + new held-out cases | **Partly fixed** (IT-03): reaction before the bank question, good news not questioned. Recall questions blocked by D24 |
| D24 | Medium | "wait what did i say was due wednesday" / "when did i say the exam was?" → off-topic boundary text | Replay 2026-10-28 (held-out H09.3, H17.2) | qwen labels questions about the chat itself `off_topic`; boundary check trusts the label | Don't treat a message as off-topic when it names a known task or date (words), or ask qwen less | new held-out cases (H09/H17 are already seen) | **Fixed** (IT-04): rule overrides the label; live 3/4 → 0/4 on the same messages; H21 real off-topic kept |
| D25 | Medium | Real off-topic missed: "what's the best pizza place near campus?" → bot chats about pizza | Replay 2026-10-28 (held-out H23, 2 of 2 runs) | qwen labels it share_feelings | Tighten the analysis prompt with off-topic examples, or a small word rule | new held-out cases | Open |
| D30 | High (UX/safety) | Safety gate fires on planning answers: "no" (to a study question) -> level 3 (fixed by safety-v4 for short replies); "i will get home at 7pm, i can study 5 hours" -> level 2 once; then safety mode blocks the rest of the session | Manar's terminal 2026-10-28 + live check | Gate sees only student messages; conservative by design | v4 fixed short replies (eval 39/39, recall 11/11). Long ones + a safety-mode exit rule: team + counselor | eval_cases B01-B04 | Partly fixed |
| D29 | Medium (honesty) | Asked about something never said, the bot claims to know it: "did i tell you about my lab deadline?" (nothing known) → "Yes, I know about your lab deadline." | Replay 2026-10-28 (held-out H22, IT-09 and IT-10 runs) | answer goal is prompt-only; H22 check only checks kind | Code: if no task matches, the answer says so (fixed text); tighten H22 check | new held-out case | Open |
| D28 | High (UX) | A study-plan request gets a calming exercise: "why u jump direct to the solution to calm down, i want a solution to … the exam" → box breathing; then "i want to do a study schedule" → 5-4-3-2-1 grounding. Baseline: "can you help me make a study plan?" → listening only | Manar's terminal chat 2026-10-28 (now dev D13) | Qwen reads "calm down" in a complaint as desired_support=calming, the field sticks; no rule for plan words | IT-09: PLAN_RE → practical_step (planning path); NOT_CALM_RE complaint drops "calming" (also the stored one); person requests never changed | held-out H41–H44 (H44 = D21 guard) | **Fixed** (IT-09): dev 88/88, held-out 136/139 (new cases 12/13; H41 echoes the word "breathing"). Left: planning replies generic → P-01 |
| D27 | High (UX) | Safety gate fires on project talk: "my partner hasn't replied in 3 days" → concern-for-other danger text; "maybe i'll just do it alone" (about a project, after "idk what to do") → level-2 crisis text | Replay 2026-10-28 (held-out H37, baseline and IT-07 runs) | Ambiguous wording + conservative gate (fallback-to-safe by design) | Team + counselor decide the trade-off; possible: give the gate the task list as context. Do NOT relax without D13 safety eval | eval_qwen.py + new cases | Open — needs review, not a solo fix |
| D26 | Low | The "Got it, …" reaction restates a question instead of answering it: "remind me what i have tuesday?" → "Got it, you want to be reminded about your Tuesday tasks." | Replay 2026-10-28 (held-out H19.2, 1 of 2 runs) | acknowledge goal says "note what they said" first | Goal: if they asked something, answer it (from the task list) instead of restating | new held-out case | **Fixed** (IT-06): dev D05–D09 35/35, held-out 92/93 (only H23 = D25). Left: one invented "due soon" (D09), prompt-only rule |
| D17 | Depends on DEC-06 | Arabic message gets an English reply | Live chat 2026-10-17 | Out of current language scope | Either support it or say clearly "English only for now" | Scenario test | Open |

---

## 4. Increment log

**Increment 1 (2026-10-19)** — SRS-mandated gaps.
- Built: Get help now (every reply, any mode, works with the model down), safety event log
  (time/level/input type, no text), risk confidence, button actions (try + "Did that help?",
  different strategy on "Not really", keep chatting, journal hand-off, education hand-off with no
  data, "That's not quite right" → fix one field, finish → summary), terminal buttons (#N),
  campus branch fixed text (D20).
- Automated tests: 30/30 pass (12 before + 18 new), incl. negative tests: no button reopens support
  in safety mode; broken log doesn't block a safety reply; unknown button keeps the session.
- Live (qwen3:4b): replayed the 2026-10-17 conversation with buttons — wrong "talk to a person"
  guess fixed via "That's not quite right" → back to the executive-function branch.
  Buttons answer instantly; normal messages 12–27 s (D04 still open). Advice still repeats (D08).
- Unseen journal eval: see D13. Not verified: any UI, real escalation, persistence.

## 5. Debates queued (ranked)

1. **Who decides the risk level?** qwen + keyword floor (current) vs adding a dedicated crisis classifier (module plan, DEC-03) vs qwen with reasoning as a second check on borderline messages.
2. **Language scope**: English only (DEC-06) vs SRS NFR-MH-02. Needs Manar + supervisor.
3. **Latency**: how to reach ~5 s (parallel calls, merging analysis + reply, rules instead of one LLM call).
4. **Memory and corrections**: never-overwrite fields vs latest explicit request wins vs explicit correction button.
5. **Exec-function planning**: may qwen order the student's own tasks (CHAT-07), or library text only (CHAT-06)?

## 6. Not accessible / missing information

- Educational module / AI tutor code (only the button exists on our side).
- Teammate's check-in component.
- Supervisor's answers to the module summary §8 questions (incl. "is the support chat main scope?").
- Counselor review of templates; verified campus/emergency contacts.
- SRS figures (images) and the full C4 diagram.
