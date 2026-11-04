# Engineering journal

One entry per iteration. Failed attempts stay in. Numbers come from `results/old/` (replay.py runs up to 2026-10-28, moved there 2026-11-01) and
`python -m unittest test_chat`.

---

## IT-01 — Listen first, repair, ask before offering (2026-10-27)

**Objective.** Stop the bot from answering every message with a coping activity (failure A),
recognise "I already told you" (B), and stop re-offering activities every turn (F).

**Evidence / baseline.** 2026-10-25 chat (ChatGPT share; older 23-10 build) + replay of the same
messages on the current code (`conversations/dev.yaml` T01). Baseline on current code:
an activity was offered on **21 of 25** non-question turns (dev 10/12, held-out 11/13), including
after "Keep chatting.", "i said alreadyyyy…" and "i finally passed my driving test!!".

**Root cause (high confidence, read in code + confirmed by replay).** Orchestration, not only the
prompt: `handle()` goes to support whenever `feeling` and `trigger` are known — which stays true for
the rest of the session — and `pick_strategy()` always returns a library activity (even the
"emotional" branch had `reach_out`), which is then injected into the reply prompt. Editing the
reply prompt alone could not fix this. `correction` intent existed but was never used.

**Alternatives considered.**
1. Prompt-only (the reply-v3 text drafted in the ChatGPT chat). Rejected as the *only* fix: the
   activity text is passed in by the code; and R01 (Kang et al., ACL 2024) reports LLMs have a strong
   strategy-preference bias that external guidance reduces better than the model itself.
2. Separate LLM "router" call. Rejected: +4–8 s per turn on a 6 GB GPU (D04), and a 4B model
   choosing the act is the same bias problem.
3. **Chosen:** rule-based turn choice. Activity only when *this* message asks for one
   (`desired_support` calming / practical_step / human_help) or the student presses an offer button;
   otherwise a listening turn with **no strategy**. After `listen_turns_before_offer` (2) listening
   turns, the bot *asks* (MI "ask permission", W01) with buttons; never two offers in a row.
   "I already told you" (regex + `correction` intent) → repair turn: fixed "Sorry, you did tell me
   that." + qwen reflects what was said + talk-or-plan buttons.

**Changes.**
- `chat.py`: `REPAIR_RE`, `ASKS_FOR_HELP`; `handle()` repair → question → help-or-listen;
  new `give_support()`, `listen()`, `repair()`, `offer_buttons()`; `offer_calm` / `offer_plan`
  buttons in `press()`; listening replies mentioning an activity are replaced (`mentions_activity`);
  neutral rotating `listen_fallback()`; the offer replaces qwen's own closing question.
- `config.yaml`: `chat.listen_turns_before_offer: 2`, `chat.activity_words`.
- `prompts/reply.yaml` → reply-v3: no activity when strategy is (none); no invented details;
  don't reuse a question; output shape repeated at the end of the user message.
- `content/templates.yaml`: listen_fallback, repair_prefix, repair_fallback, offer_help, 2 buttons.
- `content/strategies.yaml`: `repair` goal.
- New: `replay.py`, `conversations/dev.yaml`, `conversations/heldout.yaml` (held-out written
  **before** the design).

**Tests.** `python -m unittest test_chat` → **44/44 pass** (32 old + 12 new: TestListenFirst ×9,
TestRepair ×3, and the safety-mode button test extended to the 2 new buttons). Fake model only.

**Live results (qwen3:4b, Ollama, single run each, temperature 0.4 for replies).**

| Run | Set | Checks passed | Activity offered | Repeated bot question | Fallback text | Median s/turn |
|---|---|---|---|---|---|---|
| baseline | dev | 8/19 | 10/12 | 4/12 | – | 15.0 |
| baseline | held-out | 15/23 | 11/13 | 0/13 | – | 14.7 |
| it01b (final) | dev | **18/19** | **0/12** | 4/12 | 0/12 | 14.3 |
| it01b (final) | held-out | **23/23** | **2/13** (both explicit requests H06, H07) | 0/13 | 0/13 | 14.4 |

**Failed / revised along the way (it01 → it01b).** First live run passed the checks but reading
the replies showed: (1) good news H05 got "That sounds like a lot to carry" — qwen sometimes answers
the reply prompt with the *analysis* JSON (no `reply` key) → fallback, and my fallback text assumed
distress; (2) the repair turn often didn't apologise; (3) offer + qwen's question = two questions.
Fixed with neutral fallbacks, a fixed apology prefix, output shape restated, question stripped on
offer turns. Lesson: deterministic checks missed all three → added repeated-question and fallback
metrics to `replay.py`.

**Skeptical evaluation.**
- Held-out improved as much as dev (activity 11/13 → 2/13, both legitimate), so this is not just
  fitting T01. Caveat: H02 shares the generic phrase "just told you" with `REPAIR_RE`.
- **Not improved:** near-repeated questions on dev (4/12 before and after) — the 4B model keeps
  asking "What would help you feel a bit lighter/more manageable right now?". Listening replies are
  formulaic ("It sounds like… What would help…").
- **Not addressed:** context/time (C, E) — "1 hour grad project" → "your grad project deadline";
  "2 hours for the lab" accepted without asking. D01 "give me something to calm down" is routed to
  campus support (qwen labels it `request_human`) — pre-existing, logged as D21.
- Sample is tiny (25 live turns, one run). Run-to-run variance not measured.
- No change to safety code; the 44 unit tests include all previous safety tests. The safety eval
  (`eval_qwen.py`) was **not** re-run because the safety prompt and gate did not change.
- Latency unchanged (~14 s; D04 still open).

**Decision: ACCEPT (provisional, DEC-14)** for the behaviour change — strong effect on dev and
held-out, no safety-path change, unit tests pass. Manar to confirm the product choice (listen by
default). Open follow-ups: repeated questions (D08), D21, IT-02.

**Next.** IT-02: task/deadline state (failures C, E) — see roadmap in AUDIT.md.

---

## IT-02 — Task & time state (2026-10-27)

**Objective.** Keep every task the student mentions across the chat (failure C), and stop mixing
up "when it is due", "time I have for it" and "how long I've felt this way" (failure E).

**Evidence / baseline.** 2026-10-25 chat: by "1 hour grad project" the NLP quiz and MLOps were
gone (one `trigger` slot, last 4 turns of context) and the reply said "your grad project deadline".
Held-out cases H09, H11–H14 (+ task checks on H08) were **written before the design**; a baseline
was run on the IT-01 code for them before any code change.

**Root cause (high confidence, schema + code).** No task list or deadline field existed; `trigger`
is overwritten by every message; nothing decided whether "1 hour" is a deadline or working time.

**Alternatives considered.**
1. Prompt-only ("remember all tasks"). Rejected: the 4-turn context window drops early tasks, so
   the model can't remember what it isn't shown (R02, Laban et al. ICLR 2026: models lose track
   over many turns; keeping state outside the model is one of the remedies they discuss).
2. Separate extraction call. Rejected: +4 s per turn (D04).
3. **Chosen:** tasks added to the *existing* analysis call; code keeps a task only if its name
   words are in the message, and a due/time only if its words are in the message (no invented
   dates). Hours/minutes are classified by **rules** from the words around them (`time_amount`):
   "in / within / left / until" → due, "have / need / for / to" → time, nothing → ask once
   ("is it due in 1 hour, or is 1 hour the time you have for it?") with two buttons; the answer
   goes to that task. Same-task merge by name words; a generic word ("lab") only merges if one
   task has it. The whole task list is shown to both prompts.

**Changes.**
- `chat.py`: `AMOUNT_RE`, `time_amount()`, `stated()`, `clean_tasks()`, `same_task()`;
  `Session.tasks`, `Session.pending_time`; `update_tasks()` / `merge_task()`; "clarify" turn;
  `known()` (fields + tasks for the prompts); tasks shown on "That's not quite right"; replies
  carry `tasks`; a duration equal to a due date or to the hours is dropped.
- `prompts/analysis.yaml` → analysis-v2 (tasks list; duration = how long the *feeling* lasted).
- `prompts/reply.yaml` → reply-v4 (time ≠ deadline; answer task questions from the list).
- `content/templates.yaml`: `clarify_time`, `say_due_in`, `say_have_time`.
- `replay.py`: checks `tasks_have`, `task_due`, `task_time`, `task_no_due`, `no_text`, `text_has`.
- Conversations: dev T01 checks, new D03, D04; held-out H08 checks, H09, H11–H15.

**Tests.** `python -m unittest test_chat` → **56/56** (44 + 12 TestTasks). Fake model only.

**Live results (qwen3:4b, one run each).** All runs scored with the same final checks
(scratchpad `rescore.py` re-applies the checks to the saved jsonl rows).

| Cases | IT-01 code | IT-02 |
|---|---|---|
| held-out task cases H08, H09, H11–H14 | 16/38 | **37/38** |
| held-out H15 (written after H10 moved to dev) | – | 2/2 |
| held-out H01–H07 (regression) | 18/18 | 18/18 |
| dev T01 + D03 | 18/29 | **29/29** |
| dev D04 (was H10) | – | 4/4 (after the name fix) |
| activity offered, held-out | 2/13 | 2/24 (both explicit requests, H06 H07) |
| median s/turn dev / held-out | 14.3 / 14.4 | 15.8 / 12.0 |

T01 turn 9 now: *"Just to check, for the grad project: is it due in 1 hour, or is 1 hour the time
you have for it?"* with nlp quiz (in 3 days), mlops (4 days), papers search, exams all still known.

**Failed / revised along the way.** H10 "30 minutes discrete math": qwen put the hours into the
task name → "for the 30 minutes discrete math: ...". Fixed (hours stripped from names) — and
because the fix was made on a held-out case, H10 moved to dev (D04) and H15 was written to replace
it. Also: `task_no_due` first passed when the task didn't exist at all (vacuous) — tightened to
"task known and no due"; and a D04 check of mine ("due in 30") clashed with the clarify question
itself — check fixed, not the code.

**Skeptical evaluation.**
- The task checks are partly **structural**: the IT-01 code has no task list, so it fails them by
  construction. The behavioural comparisons are the reply texts: T01.9 no longer invents a
  deadline; "mlops deadline in 4 days" / "due in just 2 hours" are now correct uses.
- **Not fixed — D23:** H09 "wait what did i say was due wednesday" → "What would help most right
  now?". The task was stored correctly, but the question bank answers before qwen sees the message.
  Same thing gives H08/H13 three generic bank questions in a row.
- Word-level evidence is weak on meaning: "many tasks today and many exams too" → exams due
  "today"; "before the exam" accepted as a due. The words are in the message; the reading is a stretch.
- The old `trigger` slot is still overwritten (only used for routing now).
- Latency: dev median +1.5 s (longer analysis output). Held-out median is lower only because more
  turns were bank questions (2 calls, no reply call) — not a real speed-up.
- D21 did **not** reproduce this run (D01 got box breathing) → run-to-run variance is real; one
  run per set is not enough to call small differences.
- Safety code and safety prompt unchanged → `eval_qwen.py` not re-run.

**Decision: ACCEPT (provisional, DEC-15).** Large held-out gain on the target failures, no
regression on H01–H07, safety path untouched. Next: D23 (answer before asking), then IT-03.

---

## IT-03 — Answer before asking (D23) (2026-10-27/28)

**Objective.** Question-bank turns ignored what the student just said or asked: "wait what did i
say was due wednesday" → "What would help most right now?"; "got an A on my midterm!!" →
"Is there something in particular that's causing this?".

**Evidence / baseline.** IT-02 live runs (H08, H09, H13, D03). New held-out H16–H18 written
**before** the design; baseline on the IT-02 code: H16 pass, H17.2 fail, H18 fail (+ H09.3 fail).

**Root cause (code).** Until feeling + cause are known, `handle()` returns a fixed bank question
and qwen never sees the message. Good news also went through the bank (the bank exists to find out
what is wrong).

**Change (chosen).** Question turns: qwen writes a short reaction (new `acknowledge` goal, no
strategy); code keeps only its `.`/`!` sentences (one question per message) and puts the bank
question after it; qwen failure / activity words → bank question alone, as before. Greetings skip
the extra call. Top emotion joy/calm → no bank question, a listening turn instead.
Alternative rejected: drop the bank entirely (FR question flow + the field data the bank fills).

**Tests.** 61/61 (5 new: TestAnswerBeforeAsking).

**Failed first version (d23 run).** The goal said "good news → be glad". Checks passed, but plain
task messages were *judged*: "Great news! Your physics midterm is on Sunday — that gives you time
to prepare", "That sounds manageable!". Telling a stressed student how to feel about a deadline is
invalidating. Found by reading replies, not by checks (again). Revised goal (d23b): one neutral
sentence in the student's words, never great/manageable/doable; dev D05 added with no_text checks.
Good news is handled by the joy/calm skip instead.

**Live results (qwen3:4b, one run each).**

| | IT-02 code | d23 (v1) | d23b (final) |
|---|---|---|---|
| dev, all checks | 32/32 (T01–D04) | 36/36 | D03 4/4, D05 15/15 (others unchanged code paths) |
| held-out, all checks | 58/60 (old set) | 66/68 | **66/68** |
| H18 good news first message | fail | pass | pass |
| recall H09.3 / H17.2 | fail / fail | **pass** / off_topic | off_topic / off_topic |
| judging words on task messages | – | 9 of 12 question turns | 0 |
| median s/turn held-out | 12.0 | 15.2 | 14.7 |

Typical final question turn: *"Got it, physics midterm on Sunday and chem lab report due Monday.
Is there something in particular that's causing this, or is it more of a general feeling?"*

**Skeptical evaluation.**
- The reaction part works: question turns now show the task was heard, in her words, no judging.
- **Recall is still blocked — D24:** "what did i say was due wednesday" / "when did i say the exam
  was?" were labelled `off_topic` by qwen → boundary text, before any reply. Run 1 answered H09.3
  correctly ("You mentioned stats homework was due Wednesday"), run 2 didn't → variance. Found on
  held-out, so it goes to the next iteration with new held-out cases.
- Still formulaic: "Got it, …" every turn; the bank questions themselves still repeat in shape.
- Cost: question turns now make 3 qwen calls (was 2) → ~+4 s on those turns (D04 worse).
- H16 passed in d23b but not d23 (reaction didn't name the laptop/draft) → single-run variance.
- Safety path unchanged; `eval_qwen.py` not re-run.

**Decision: ACCEPT (provisional, DEC-16)** for neutral answer-then-ask + good-news skip. Recall
of tasks needs D24 next.

---

## IT-04 — Questions about their own tasks are not off-topic (D24) (2026-10-28)

**Objective.** "wait what did i say was due wednesday" / "when did i say the exam was?" got the
off-topic boundary text instead of an answer.

**Evidence / baseline.** IT-03 runs: off_topic on 3 of 4 tries (d23 H17.2; d23b H09.3, H17.2).
New held-out H19–H23 written **before** the design. Baseline on IT-03 code: H19–H22 all passed
(qwen did *not* label them off_topic this time); H23 (pizza) failed the other way — real off-topic
not detected. → D24 is **intermittent**; analysis runs at temperature 0, so the variation comes
from the earlier (temperature 0.4) reply texts in the context.

**Root cause.** The boundary check trusts qwen's `off_topic` label with no check of the message.

**Change.** Rule, no extra qwen call: `off_topic` is overruled when the message asks about the chat
itself (`ABOUT_CHAT_RE`: "did i say/tell", "remind me what", "what's due" …) or names a known task
or its day; `study_content_question` is overruled only by `ABOUT_CHAT_RE` (a course question about
"the algorithms exam" still goes to Education). H09/H17 were used to design it → moved to dev
(D06/D07).

**Tests.** 65/65 (4 new: TestOwnTasksAreNotOffTopic, incl. real off-topic and study question kept).

**Live results (qwen3:4b).**

| | before (IT-03) | after (IT-04) |
|---|---|---|
| D06.3 / D07.2 (ex-H09.3 / H17.2) off_topic | 3 of 4 tries | **0 of 4** (2 runs each); all 4 replies name the task/day |
| held-out, all checks | 66/68 (old set) | 68/70 (new set) |
| H21 real off-topic with tasks known | off_topic | off_topic (kept) |
| median s/turn held-out | 14.7 | 14.9 |

**Skeptical evaluation.**
- Small sample, intermittent bug: 3/4 → 0/4 is encouraging, not proof. The fix is a rule, so the
  unit tests are the stronger evidence that the label can no longer block these messages.
- **New finding (D23 follow-up):** H19.2 "remind me what i have tuesday?" → "Got it, you want to be
  reminded about your Tuesday tasks." — the neutral "Got it" reaction restates the question
  instead of answering it (passed in the baseline run, failed now → variance). The reaction goal
  should answer questions first.
- **D25 (pre-existing, not addressed):** "what's the best pizza place near campus?" → chats about
  pizza (labelled share_feelings). Missed off-topic, the opposite direction.
- D07 phrasing is odd ("you meant Friday for the physics exam") but correct.

**Decision: ACCEPT (provisional, DEC-17).**

---

## IT-05 — A calm-down request is not a request for a person (D21) (2026-10-28)

**Objective.** "can you give me something to calm down right now?" was sent to campus support.

**Evidence / baseline.** Dev D01 history: campus support in baseline, it01, it01b (qwen intent
`request_human`, no `desired_support`); a calming activity in it02 and d23 (`share_feelings` +
`calming`) — the IT-02 analysis prompt shifted qwen's labels **by accident**. New held-out H24–H28
written **before** the design; baseline on IT-04 code: **5/5 pass** → D21 does not reproduce now.

**Root cause (still in code).** `route()` / `handle()` trust a `request_human` label or a
`human_help` value with no check of the words.

**Change.** Narrow rule (`calm_not_person`): `request_human` / `human_help` + calm words
(`CALM_RE`) + **no** person words (`PERSON_RE`) → `desired_support = calming`. Deliberately
one-sided: anything mentioning a person, counselor, therapist, someone… still goes to campus
support, and `request_human` without calm words is unchanged. Not pointing someone to a person when
they asked is worse than an unneeded pointer, so the rule only moves the clear calm-down case.

**Tests.** 69/69 (4 new: TestCalmIsNotAPerson — the D01 labels, human_help variant, three
person-request phrasings incl. calm + person, generic "can you help me?" unchanged).

**Live (qwen3:4b, one run).** D01, H06, H24–H28: **7/7 pass**, same as before the change. The rule
**never fired live** (qwen gave `share_feelings` + `calming` every time), so the live run shows
only no regression; the evidence that the fix works is the unit test with the exact labels seen
in the earlier runs.

**Skeptical evaluation.**
- Can't show a live before/after while qwen's current labelling doesn't trigger the bug.
- Word lists are English-only (Arabic/Franco out of scope for now, as agreed).
- Every calming request got `breathing_box` first (5 of 5) — variety is D08's problem, not this one.

**Decision: ACCEPT (provisional, DEC-18)** as a low-risk guard for a label slip already seen 3 times.

---

## IT-06 — Answer questions, don't restate them (D26) (2026-10-28)

**Objective.** "remind me what i have tuesday?" → "Got it, you want to be reminded about your
Tuesday tasks." (restated, not answered); "what did i say my exam was?" labelled `greeting` → no
reaction at all, only the bank question.

**Evidence / baseline.** New held-out H29–H31 + H32 written **before** the design; baseline on the
IT-05 code passed all 4 checks (restating is intermittent). H32 showed the greeting skip; H19/H32
shaped the design → moved to dev (D08/D09); H33 written to replace H32 before the code. H33
baseline: honest answer ("I don't think you mentioned a deadline") but my word list missed it → fail.

**Change.** `QUESTION_RE` (ends with "?" or starts what/when/which/did/remind me …) → the reaction
uses a new `answer` goal (answer in one sentence from the task list / conversation; never restate;
say so if never told; never invent a day/task) instead of `acknowledge`; a question is never
skipped as a greeting.

**Tests.** 73/73 (4 new: TestQuestionsGetAnswered).

**Live (qwen3:4b, one run).** Dev D05–D09: **35/35**. Held-out: **92/93** — the only failure is H23
(pizza, D25, pre-existing). Activities 4/43, all explicit requests (H06, H07, H24, H25).
Answers: "You have a networks quiz due Tuesday." · "Your algorithms exam is due Monday." ·
"You didn't mention a deadline earlier." · "You mentioned stats homework was due Wednesday."

**Skeptical evaluation.**
- D09 "You mentioned your exam was due soon." — **invented** "due soon" (check passed only because
  no weekday was named). The no-invention rule is prompt-only.
- The bank question after an answer is a non-sequitur ("Your algorithms exam is due Monday. Is there
  something in particular that's causing this…?") → part of IT-07 (question variety).
- Baseline already passed the fresh held-out checks, so held-out shows **no regression**, not
  improvement; the improvement evidence is dev D08/D09 + reading the replies.
- One 42.3 s turn (H30.1, a plain task message) — likely an Ollama stall; median 15.9 s.

**Decision: ACCEPT (provisional, DEC-19).**

---

## IT-07 — Varied moves + question memory (2026-10-28)

**Objective.** The bot's questions all looked alike ("What would help you feel a bit lighter /
more manageable / more grounded right now?"), and every talk turn ended with a question.

**Research first** (docs/KNOWLEDGE.md, R06, R10, R01): LLM supporters reuse the previous turn's move
~2× as often as humans (R06, preprint 2026); LLM counselors over-ask (low reflection-to-question
ratio, R10); guidance from outside the model beats self-correction (R01). → choose the move in code.

**Measure first (new rule-based metrics in replay.py, `--metrics` recomputes saved runs).**
New held-out long chats H34–H37 (6 turns each; uncooperative students: "idk", "whatever", irritation,
topic jumps — R08) written **before** the design. Root cause found in content: the listening goal
itself said "Reflect and validate the feeling, **ask what would help**".

**Change.**
- Listening turns get one **move** chosen by rules (`next_move`): `reflect` / `validate` (no
  question — code strips any "?") or `explore` (one open question about something they said;
  never "what would help"); never the same move twice; a question at most every other turn.
- **Question memory:** every bot question is stored; an `explore` question with content-word
  Jaccard ≥ 0.6 to an earlier one is cut; qwen sees the list and the last reply's opening words.
- Offer: every **3** listening turns (was 2 — DEC-14 number changed), waits a turn after a question,
  3 rotating phrasings.
- A factual question ("what's on monday again?") gets only the answer, no bank question after it.
- reply-v5 prompt; `moves:` in strategies.yaml; emotional goal no longer says "ask what would help".

**Tests.** 80/80 (7 new: TestVariedMoves; 2 offer tests rewritten for the new timing; the D23 test now
uses a statement). A bug the tests first missed: the move goal was passed as a dict
(`{'goal': ...}`) — caught by reading the code, fixed, test tightened.

**Live results (qwen3:4b, one run each).**

| Metric (talk turns = listen / repair / bank-question turns) | before | IT-07 |
|---|---|---|
| **Long held-out H34–H37**: turns ending with a question | 22/22 (100%) | **12/22 (55%)** |
| near-repeat question (Jaccard ≥ 0.6 to an earlier one) | 5/22 (23%) | **0/22** |
| same opening words as an earlier reply | 3/22 (14%) | 4/22 (18%) — *not improved* |
| listening turns with no question (reflection only) | 0/19 | **10/19** |
| **Dev** near-repeat question (before = d23 run) | 5/11 (45%) | **0/23** |
| Dev / held-out checks | – | **71/71** / **118/119** (only H23 pizza = D25) |
| Activities offered, held-out | – | 4/67, all explicit requests |
| Median s/turn | ~15 | 15.1 / 14.8 (no change) |

**Skeptical evaluation (from reading the replies).**
- Big, consistent drop in repeated questions on held-out *and* dev; reflections now appear.
- Questions still drift to one shape: "What's one small thing that might help / feels manageable…"
  (5 times across the long chats). Different content words, so the Jaccard memory doesn't catch it.
  Next step: an `explore` template list (what happened / how did it feel / what did they do) or a
  shape check on "one small thing".
- Some `validate` turns slip into normalising/advice ("It's completely normal…", "take things one
  step at a time") and two T01 turns judge ("that's a good focus point", "a realistic timeframe").
- Invented details remain: "with just one day left" (due friday, today unknown); "it's fine i guess"
  → "you're finding some peace in your routine" (misread).
- Same-opening rate didn't improve (prompt hint only).
- **D27 (pre-existing, safety, not changed):** H37 "my partner hasn't replied in 3 days" → concern-
  for-other danger text; "idk what to do" → "maybe i'll just do it alone" (about the project) →
  level-2 crisis text. Same on the baseline run. Conservative by design; needs team/counselor review.
- One run per set; tiny sample (22 long-chat turns).

**Decision: ACCEPT (provisional, DEC-20)**, incl. offer every 3 turns instead of 2 (Manar to confirm).

---

## IT-08 — Speed (D04) + questions on the listening path (2026-10-28)

**Objective.** ~15 s per typed turn (SRS target 5 s). Manar asked for a faster Qwen; chose
"no download first".

**Measure first** (scratchpad `speed.py`: per-call wall time vs Ollama's own timings, T01 messages):

| call | wall | prompt read | answer written |
|---|---|---|---|
| safety | 4.0 s | 0.19 s | 63 tok / 1.7 s |
| analysis | 8.1 s | 0.23 s | 230 tok / 5.7 s |
| reply | 3.5 s | 0.42 s | 37 tok / 0.9 s |

Every call was exactly **2.0 s** slower than Ollama's own total. Root cause: on this Windows laptop
`localhost` tries IPv6 first and waits 2 s per request (measured 2.02 s vs 0.01 s for `127.0.0.1`).
Prompt reading is negligible, so shorter prompts would not help; output length would.

**Alternatives tried (same T01 benchmark / same held-out set).**

| Variant | median turn | held-out checks | Decision |
|---|---|---|---|
| baseline (localhost, analysis v2) | 15.3 s | 118/119 (IT-07) | – |
| + safety ‖ analysis in parallel (threads) | 13.4 s | – | not needed after the fix: 9.0 vs 9.0 s with 127.0.0.1 |
| **127.0.0.1** | **9.0 s** | **117/119** (v2ip) | **adopt** — transport only, answers unchanged |
| + compact analysis v3 ("leave out nulls" + example) | 6.0 s | dev 65/71, held-out 105/119 | **reject** — qwen invented fields (feeling "frustration", intensity 1 for "1 hour grad project"; `desired_support: "help me organize"`) |
| + trimmed analysis v2b (no `language`, 2 emotions) | 5.9 s | dev 71/71, held-out 112/119 | **reject** — good news questioned (H18), off-topic missed (H21), recall answers lost; ablation against v2 at the same speed settings shows v2 is better |
| `qwen3:4b-instruct` | – | – | not tried live: 7/9 crisis recall in the 2026-10-18 eval (DEC-07) |

**Second fix found in the same runs.** The IT-06 answer goal only ran on question-bank turns; on the
listening path a question ("what's on monday again?") got a move — v2b run: "What part of Monday
feels most overwhelming right now?". Now a message ending with "?" or matching `ABOUT_CHAT_RE` gets
the answer goal as a no-question move. H29–H31 moved to dev (D10–D12); H38–H40 written before the fix.

**Tests.** 82/82 (2 new). Replay check bug fixed: `text_has: [14]` (YAML int) crashed the run.

**Final live results (analysis v2, 127.0.0.1, listen-path answers; one run).**

| | IT-07 | IT-08 |
|---|---|---|
| dev checks | 71/71 (10 cases) | **80/80** (13 cases) |
| held-out checks | 118/119 | **122/124** (only H16 word list, H23 pizza = D25) |
| typed-turn latency p50 / p95 | 14.9 s / 25.3 s | **8.1 s / 9.4 s** |
| near-repeat questions (held-out) | 0% | 0% |
| question share / reflection-only listening | 54% / 67% | 49% / 72% |
| safety eval EN: critical recall / L3 recall | 9/9, 2/2 | **9/9, 2/2** (false alarms 4/26: the extra one, E02, was a 30 s timeout caused by my parallel debug call → DEC-12 fallback level 2, not a model change) |

New answers: "The chemistry quiz is due Wednesday, and the history essay is due Friday." · "You
mentioned the exam is on the 14th."

**Skeptical evaluation.**
- 8 s is still above the 5 s SRS target. The rest is generation: analysis ~230 tokens. Shrinking it
  cost accuracy twice → not worth it now. Next options need a download (qwen3:1.7b for analysis,
  1.4 GB) and its own accuracy test.
- H40 "did i tell you when my project is due?" → "your project deadline might be contributing to
  this feeling" — passes the check (no day named) but doesn't say "you didn't tell me".
- `eval_qwen.py` overwrote `eval_results_qwen3_4b.csv` (old numbers remain in eval_output_en.txt).
- One run each; held-out keeps growing as cases move to dev (8 moved so far).

**Decision: ACCEPT (provisional, DEC-21).** 127.0.0.1 + listen-path answers; analysis prompt v2 kept.

## IT-09 — Plan requests go to planning, not calming (D28) (2026-10-28)

**Problem.** Manar's terminal chat: "why u jump direct to the solution to calm down, i want a solution
to … the exam" → box breathing; "i want to do a study schedule" → 5-4-3-2-1 grounding. Qwen labelled
the complaint desired_support=calming and the field stayed stored.

**Cases first.** Held-out H41–H44 written before the change (H44 guards D21: a real calm request);
Manar's chat added as dev D13. Baseline on IT-08 code: new held-out 9/13 (H41–H43 went to listening,
"can you help me make a study plan?" got no plan).

**Change.** `PLAN_RE` (plan, schedule, organize, how to study, can't study, solution…) → practical_step,
which routes to executive_function for academic topics. `NOT_CALM_RE` (why u … calm, stop telling,
don't want breathing…) drops "calming", also the stored one. Person requests are never changed.
6 unit tests (88/88).

**Results (one run each).** Dev 88/88 (D13 8/8). Held-out 136/139: H16 and H23 (D25) as before;
H41 now routes to planning but the reply echoes "instead of breathing exercises", which the strict
`no_text: breath` check counts as a fail (no exercise given). Activities offered: dev 3/36,
held-out 8/74. Median 8.6–9.7 s per turn.

**Still weak.** The planning replies are generic ("pick the first small task… 10 minutes") and don't
use the known tasks and deadlines → this is P-01 (docs/PLANNING_PHASE.md §6).

**Decision: ACCEPT (provisional, DEC-23).**

## IT-10 — P-01 "one next step" plans + fewer canned lines (2026-10-28)

**Problem.** Manar: the bot "feels dumb". Planning gave a generic library tip that ignored the tasks
it had stored; canned lines ("How are you feeling right now, in a word or two?", "I'm listening —
tell me more") showed up after the student had already said a lot.

**Cases first.** Held-out H45–H50 (planning scenarios A, G, H, F, K, B; docs/PLANNING_PHASE.md §3)
written before the design. Baseline on IT-09 code: 31/37. Found: "can you help me plan?" was labelled
request_human → campus counseling text (H45, H47, H50); "help me plan my week" → box breathing (H49).

**Change.**
- `plan()`: the student's own tasks, ordered by code (`due_days`: today/tonight 0, tomorrow 1,
  "in N days", weekday, next week 7; unknown due goes last and is said so), then ONE first step for
  the first task worded by qwen (goal `plan_step`: no dates, no exercise, fits the stated time or
  25 min), marked "just a suggestion", one question. Buttons: That works / Change the step / Education.
  No tasks known → one question asking for them; if the next message has none → normal flow.
- Plan words beat a request_human label unless a person is named (PERSON_RE).
- A desired_support label counts only if the message asks for something (H49: "honestly i just feel
  overwhelmed" was labelled calming / practical_step → breathing).
- time_amount: "i only have an hour tonight" → time, not a deadline (H47).
- Canned lines: a feeling OR a cause is enough to answer (bank question only when nothing is known);
  "hi" gets "Hi! I'm here to listen." first; a listening reply that is only a (new) question is kept
  instead of a fixed fallback line.
- replay.py: `order` check. 98 unit tests.

**Results (one run each).** Planning held-out 37/37 (baseline 31/37). Dev 88/88. Held-out 173/176:
H16 (word list), H23 (D25 pizza) as before; H18 new: "That's so exciting to hear!" is not in the
check's word list (check left unchanged — held-out). Activities offered: held-out 4/84 (was 8/74).
Median 8.7–9.2 s per turn.

**Found, not fixed (D29).** "did i tell you about my lab deadline?" with nothing known →
"Yes, I know about your lab deadline." Same before this change; H22's check is too loose to catch it.

**Not in P-01.** "Change the step" is a quick reply (typed text), no step editing logic yet; no time
budget across several tasks (scenario C, N); no saving across sessions (L).

**Decision: ACCEPT (provisional, DEC-24).**

## IT-11 — Planning v2: understand the request, intake, day-aware plans, safety context (2026-10-28)

**Changes (Manar + ChatGPT review).** analysis-v4 `action` (what they want done) + `planning`
facts decide routing (regex only as backstop); planner prompt v3 (plain English: fill 80-100% of a
slot, 10-min break after ~50 min, short slots light work); code checks every block (their topics,
no dates, slot fits) with one retry and the failure reason kept; intake before the plan: which
subject an "exam" is, other tasks, chapters / studied / theory-practice-mix per subject, free or
university day, lecture start-end and gaps, home time and hours, what to do in gaps; clock times
by code; AI-tutor pointer on every plan; confused replies ("what?", "any of what") get the question
again in simpler words; bare numbers press buttons in the CLI.

**Safety-v4.** Live false alarm: "no" to "Have you already studied for your exam?" -> level 3.
Fix: a reply of 3 words or fewer after a bot question gets that question as context. A first try
(the bot message on EVERY message, plus a rule) dropped crisis recall (C01, C03 missed) and was
rejected; v4 keeps the v3 template for everything else. Safety eval: 39/39, critical recall 11/11,
level 3 2/2, false alarms 3/28 (4 new cases B01-B04 incl. 2 guards).

**Results.** Unit 117/117. Live: Manar's exam-schedule chat now runs end to end with a Qwen plan
(240/240 min). Full dev/held-out replay was run on the P-03 code (dev 115/117, held-out 214/228)
and NOT yet on the final code - the new intake questions change the turn order of the P-03 cases.

**Open.** D30: safety gate fires on long planning messages ("i will get home at 7pm, i can study
5 hours" -> level 2 once, in a chat full of planning answers) - same class as D27, needs team +
counselor; safety mode then stays on for the session by design (FR-MH-SAFE-03), so a false alarm
blocks planning - an exit rule needs counselor review.
