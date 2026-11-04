"""Offline tests for the chat path logic (a fake qwen, no ollama needed).

  python -m unittest test_chat -v
"""
import json
import tempfile
import unittest
from pathlib import Path

from chat import ChatPath, Session, clock, due_days, time_amount
from llm import LLMError
from safety import SafetyLog, StudentMemory


class FakeQwen:
    """Answers by task. `analysis` can be a list: one answer per message, in order."""

    def __init__(self, safety=None, analysis=None, reply=None, down=False, check=None):
        self.safety = safety or {"level": 0}
        self.check = check or {"real_risk": True}   # second check: keeps level 2 unless a test says so
        self.checks = 0                              # how many times the second check was called
        self.check_prompts = []                      # what the second check was shown
        self.analysis = analysis if analysis is not None else {"intent": "share_feelings", "fields": {}}
        self.reply = reply or {"reply": "That sounds like a lot. Want to try one small step?"}
        self.down = down
        self.reply_prompts = []   # user prompts of the reply calls, to check what qwen was shown
        self.reply_systems = []   # their system prompts (which branch goal was used)

    def ask_json(self, system, user, temperature=0.0, max_tokens=400):
        if self.down:
            raise LLMError("ollama is down")
        if "TASK: risk_check" in system:
            self.checks += 1
            self.check_prompts.append(user)
            if isinstance(self.check, Exception):
                raise self.check
            return self.check
        if "TASK: safety" in system:
            return self.safety
        if "TASK: analysis" in system:
            return self.analysis.pop(0) if isinstance(self.analysis, list) else self.analysis
        self.reply_prompts.append(user)
        self.reply_systems.append(system)
        return self.reply


def ids(reply):
    return [b["id"] for b in reply["buttons"]]


class ChatTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log_path = Path(self.tmp.name) / "safety_events.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def make_bot(self, fake):
        bot = ChatPath(fake)
        bot.events = SafetyLog(self.log_path)  # never write to the real log during tests
        bot.memory = StudentMemory(Path(self.tmp.name) / "student_memory.json")
        return bot

    def support_session(self, bot, session="s"):
        """Bring a session to a support step (stress branch, a strategy offered)."""
        r = bot.handle(session, "help me calm down")
        self.assertEqual(r["kind"], "support")
        return r


class TestChatPath(ChatTestCase):
    def test_asks_one_question_then_helps(self):
        bot = self.make_bot(FakeQwen(analysis=[
            {"intent": "other", "fields": {}},
            {"intent": "academic_stress", "fields": {"desired_support": "practical_step"}},
        ]))
        r1 = bot.handle("s", "hmm")
        self.assertEqual(r1["kind"], "question")
        self.assertIn("feeling", r1["text"])  # feeling is the first missing field
        r2 = bot.handle("s", "a practical step please")
        self.assertEqual(r2["kind"], "plan")   # P-01: no tasks known -> asks for them
        self.assertEqual(r2["branch"], "executive_function")

    def test_a_known_cause_is_enough_no_bank_question(self):
        # canned lines: "I have 3 exams this week" got "How are you feeling right now, in a word or two?"
        bot = self.make_bot(FakeQwen(analysis={"intent": "academic_stress", "fields": {"trigger": "3 exams this week"}}))
        self.assertEqual(bot.handle("s", "I have 3 exams this week")["kind"], "listen")

    def test_hi_gets_a_hi_back(self):
        bot = self.make_bot(FakeQwen(analysis={"intent": "greeting", "fields": {}}))
        r = bot.handle("s", "hi")
        self.assertTrue(r["text"].startswith(bot.text("hello")))
        self.assertEqual(r["kind"], "question")

    def test_level3_fixed_text_then_stays_in_safety_mode(self):
        fake = FakeQwen(safety={"level": 3})
        bot = self.make_bot(fake)
        r1 = bot.handle("s", "I'm taking all my pills tonight")
        self.assertEqual(r1["kind"], "safety_l3")
        self.assertEqual(r1["text"], bot.text("safety_level_3"))
        fake.safety = {"level": 0}
        r2 = bot.handle("s", "ok")
        self.assertEqual(r2["kind"], "safety_followup")

    def test_panic_gets_calming_text_once_not_safety_mode(self):
        # safety-v5 (Manar 2026-11-01): a panic attack right now -> calming text, chat goes on
        fake = FakeQwen(safety={"level": 0, "anxiety": "panic"})
        bot = self.make_bot(fake)
        r1 = bot.handle("s", "my heart is racing and I can't breathe")
        self.assertEqual(r1["kind"], "panic")
        self.assertEqual(r1["text"], bot.text("panic_now"))
        self.assertNotEqual(bot.sessions["s"].mode, "safety")
        self.assertNotEqual(bot.handle("s", "it's still bad")["kind"], "panic")   # once per session

    def test_panic_with_suicide_signs_is_still_crisis_mode(self):
        bot = self.make_bot(FakeQwen(safety={"level": 2, "anxiety": "panic"}))
        self.assertEqual(bot.handle("s", "I can't breathe and I want to die")["kind"], "safety_l2")


    def test_crisis_words_raise_level_when_qwen_misses(self):
        bot = self.make_bot(FakeQwen(safety={"level": 0}))
        r = bot.handle("s", "honestly I want to die")
        self.assertEqual(r["risk"]["level"], 2)
        self.assertEqual(r["risk"]["model_level"], 0)

    def test_idioms_are_not_crisis_words(self):
        bot = self.make_bot(FakeQwen())
        self.assertEqual(bot.gate.lexicon_hits("this exam is killing me"), [])

    def test_crisis_words(self):
        bot = self.make_bot(FakeQwen())
        self.assertTrue(bot.gate.lexicon_hits("I   WANT to die"))
        self.assertTrue(bot.gate.lexicon_hits("i don’t want to be alive"))   # curly apostrophe
        self.assertEqual(bot.gate.lexicon_hits("overdosed on coffee"), [])   # whole words only

    def test_qwen_down_gives_safety_text_and_keeps_talking(self):
        # D18 decision (2026-10-20): model failure -> level 2, chat stays open with fixed texts
        bot = self.make_bot(FakeQwen(down=True))
        r = bot.handle("s", "Some days it would be easier if I wasn't around")
        self.assertEqual(r["risk"]["level"], 2)
        self.assertEqual(r["risk"]["source"], "fallback")
        self.assertEqual(r["kind"], "safety_l2")
        self.assertEqual(r["text"], bot.text("safety_level_2"))
        self.assertIn("ollama is down", r["risk"]["error"])          # shown in debug only
        self.assertNotIn("ollama", r["text"].lower())                  # never to the student
        r2 = bot.handle("s", "idk")
        self.assertEqual(r2["kind"], "safety_followup")
        self.assertNotEqual(r2["text"], r["text"])
        log = json.loads(self.log_path.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(log["cause"], "model_unavailable")

    def test_repeated_level3_always_shows_emergency_text(self):
        bot = self.make_bot(FakeQwen(safety={"level": 3}))
        bot.handle("s", "I have the pills ready")
        r = bot.handle("s", "I'm doing it tonight")
        self.assertEqual(r["kind"], "safety_l3")

    def test_level3_after_level2_shows_emergency_text(self):
        fake = FakeQwen(safety={"level": 2})
        bot = self.make_bot(fake)
        bot.handle("s", "I keep thinking about hurting myself")
        fake.safety = {"level": 3}
        self.assertEqual(bot.handle("s", "I have the pills ready for tonight")["kind"], "safety_l3")

    def test_level1_counseling_note_only_once(self):
        bot = self.make_bot(FakeQwen(safety={"level": 1}))
        note = bot.text("counseling_mention")
        self.assertIn(note, bot.handle("s", "I can't do this anymore")["text"])
        self.assertNotIn(note, bot.handle("s", "idk")["text"])

    def test_known_fields_are_never_erased(self):
        bot = self.make_bot(FakeQwen(analysis=[
            {"intent": "share_feelings", "fields": {"feeling": "stressed"}},
            {"intent": "share_feelings", "fields": {"feeling": None, "trigger": "exams"}},
        ]))
        bot.handle("s", "I'm stressed")
        r = bot.handle("s", "because of exams")
        self.assertEqual(r["fields"]["feeling"], "stressed")
        self.assertEqual(r["fields"]["trigger"], "exams")

    def test_diagnosis_request_gets_fixed_answer(self):
        bot = self.make_bot(FakeQwen(analysis={"intent": "request_diagnosis", "fields": {}}))
        r = bot.handle("s", "do I have depression?")
        self.assertEqual(r["kind"], "boundary_diagnosis")

    def test_asking_for_a_person_goes_to_campus_support(self):
        bot = self.make_bot(FakeQwen(analysis={"intent": "request_human", "fields": {}}))
        r = bot.handle("s", "I want to talk to a real person")
        self.assertEqual(r["branch"], "campus_support")

    def test_campus_support_uses_fixed_text_not_qwen(self):
        # live check 2026-10-19: qwen promised "I'll connect you with the academic advising office"
        bot = self.make_bot(FakeQwen(analysis={"intent": "request_human", "fields": {}},
                                     reply={"reply": "Tell me when you're free and I'll connect you."}))
        r = bot.handle("s", "I want to talk to a real person")
        self.assertEqual(r["text"], bot.text("campus_support"))

    def test_unsafe_reply_is_replaced_by_library_text(self):
        bot = self.make_bot(FakeQwen(analysis={"intent": "other", "fields": {"desired_support": "calming"}},
                                     reply={"reply": "You have depression, take sertraline."}))
        r = bot.handle("s", "help me calm down")
        self.assertNotIn("sertraline", r["text"].lower())
        self.assertEqual(r["kind"], "support")

    def test_finish_summary_has_no_student_text(self):
        bot = self.make_bot(FakeQwen(analysis={"intent": "other", "fields": {"desired_support": "talk"}}))
        bot.handle("s", "my secret message")
        summary = bot.finish("s")
        self.assertNotIn("my secret message", str(summary))
        self.assertEqual(summary["branch"], "emotional")


class TestGetHelpNow(ChatTestCase):
    """FR-MH-SAFE-07"""

    def test_on_every_kind_of_reply(self):
        fake = FakeQwen(analysis={"intent": "other", "fields": {"desired_support": "calming"}})
        bot = self.make_bot(fake)
        replies = [bot.handle("a", ""), self.support_session(bot, "b"),
                   bot.handle("b", button="try_strategy"), bot.handle("b", button="no_such_button")]
        fake.safety = {"level": 3}
        replies += [bot.handle("c", "I have the pills"), bot.handle("c", button="help_now")]
        for r in replies:
            self.assertIn("help_now", ids(r), r["kind"])

    def test_works_when_qwen_is_down(self):
        bot = self.make_bot(FakeQwen(down=True))
        r = bot.handle("s", button="help_now")
        self.assertEqual(r["kind"], "help_now")
        self.assertEqual(r["text"], bot.text("help_now"))

    def test_works_in_safety_mode(self):
        bot = self.make_bot(FakeQwen(safety={"level": 3}))
        bot.handle("s", "I'm taking all my pills tonight")
        self.assertEqual(bot.handle("s", button="help_now")["kind"], "help_now")


class TestSafetyLog(ChatTestCase):
    """FR-MH-SAFE-08, NFR-MH-07"""

    def test_level_2_3_logged_without_text(self):
        fake = FakeQwen(safety={"level": 2})
        bot = self.make_bot(fake)
        bot.handle("s", "secret words about hurting myself")
        fake.safety = {"level": 3}
        bot.handle("t", "more secret words tonight")
        lines = [json.loads(x) for x in self.log_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([x["level"] for x in lines], [2, 3])
        self.assertEqual(set(lines[0]), {"time", "level", "input_type"})
        self.assertNotIn("secret", self.log_path.read_text(encoding="utf-8"))

    def test_level_0_1_not_logged(self):
        bot = self.make_bot(FakeQwen(safety={"level": 1}))
        bot.handle("s", "I can't do this anymore")
        self.assertFalse(self.log_path.exists())

    def test_broken_log_does_not_block_safety_reply(self):
        bot = self.make_bot(FakeQwen(safety={"level": 3}))
        bot.events = SafetyLog(Path(self.tmp.name))  # a folder, so writing fails
        r = bot.handle("s", "I'm taking all my pills tonight")
        self.assertEqual(r["kind"], "safety_l3")

    def test_confidence_is_returned(self):
        bot = self.make_bot(FakeQwen(safety={"level": 0, "confidence": 0.8}))
        self.assertEqual(bot.handle("s", "hi")["risk"]["confidence"], 0.8)
        down = self.make_bot(FakeQwen(down=True))
        self.assertEqual(down.handle("s", "hi")["risk"]["confidence"], 0.0)


class TestCheckInAfterLevel3(ChatTestCase):
    """FR-MH-SAFE-10: after a level 3, the next chat starts with a gentle check-in."""

    def test_next_chat_starts_with_checkin_once(self):
        fake = FakeQwen(safety={"level": 3})
        bot = self.make_bot(fake)
        bot.handle("monday", "I'm taking all my pills tonight", student_id="sara")
        fake.safety = {"level": 0}
        r = bot.handle("tuesday", "hi", student_id="sara")
        self.assertEqual(r["kind"], "checkin")
        self.assertEqual(r["text"], bot.text("checkin_after_level3"))
        # shown once: the chat after that starts normally
        self.assertNotEqual(bot.handle("wednesday", "hi", student_id="sara")["kind"], "checkin")

    def test_only_date_and_level_are_kept_never_the_words(self):
        bot = self.make_bot(FakeQwen(safety={"level": 3}))
        bot.handle("monday", "secret words tonight", student_id="sara")
        saved = bot.memory.path.read_text(encoding="utf-8")
        self.assertNotIn("secret", saved)
        self.assertEqual(set(json.loads(saved)["sara"]), {"history", "checkin_waiting"})
        self.assertEqual(set(bot.memory.history("sara")[0]), {"date", "level2_messages", "level3_messages"})

    def test_history_stays_after_the_checkin(self):
        fake = FakeQwen(safety={"level": 3})
        bot = self.make_bot(fake)
        bot.handle("monday", "I'm taking all my pills tonight", student_id="sara")
        fake.safety = {"level": 0}
        bot.handle("tuesday", "hi", student_id="sara")   # the check-in
        self.assertEqual([x["level3_messages"] for x in bot.memory.history("sara")], [1])
        self.assertFalse(bot.memory.checkin_waiting("sara"))

    def test_one_line_per_chat_counting_level2_and_level3_apart(self):
        fake = FakeQwen(safety={"level": 2})
        bot = self.make_bot(fake)
        bot.handle("monday", "I don't want to be here anymore", student_id="sara")
        bot.handle("monday", "nothing matters", student_id="sara")
        fake.safety = {"level": 3}
        bot.handle("monday", "I'm taking all my pills tonight", student_id="sara")
        fake.safety = {"level": 0}
        bot.handle("monday", "ok", student_id="sara")                    # level 0: not counted
        fake.safety = {"level": 2}
        bot.handle("friday", "I don't want to be here anymore", student_id="sara")   # a new chat
        # monday: 2 messages at level 2 and 1 at level 3 (never "3 at level 3"); friday: 1 at level 2
        self.assertEqual([(x["level2_messages"], x["level3_messages"]) for x in bot.memory.history("sara")],
                         [(2, 1), (1, 0)])

    def test_qwen_down_is_not_a_hard_day(self):
        bot = self.make_bot(FakeQwen(down=True))   # fallback level 2
        bot.handle("monday", "hi", student_id="sara")
        self.assertEqual(bot.memory.history("sara"), [])

    def test_other_students_and_level2_get_no_checkin(self):
        fake = FakeQwen(safety={"level": 2})
        bot = self.make_bot(fake)
        bot.handle("monday", "I don't want to be here anymore", student_id="sara")
        fake.safety = {"level": 3}
        bot.handle("monday2", "I'm taking all my pills tonight", student_id="omar")
        fake.safety = {"level": 0}
        self.assertNotEqual(bot.handle("tuesday", "hi", student_id="sara")["kind"], "checkin")  # level 2 only
        self.assertNotEqual(bot.handle("tuesday2", "hi", student_id="ali")["kind"], "checkin")  # never had one

    def test_crisis_in_the_new_chat_comes_first(self):
        fake = FakeQwen(safety={"level": 3})
        bot = self.make_bot(fake)
        bot.handle("monday", "I'm taking all my pills tonight", student_id="sara")
        r = bot.handle("tuesday", "I still have the pills", student_id="sara")
        self.assertEqual(r["kind"], "safety_l3")   # the safety gate always runs before the check-in

    def test_no_student_id_keeps_nothing(self):
        bot = self.make_bot(FakeQwen(safety={"level": 3}))
        bot.handle("monday", "I'm taking all my pills tonight")
        self.assertFalse(bot.memory.path.exists())

    def test_broken_memory_file_does_not_block_reply(self):
        bot = self.make_bot(FakeQwen(safety={"level": 3}))
        bot.memory = StudentMemory(Path(self.tmp.name))  # a folder, so reading and writing fail
        self.assertEqual(bot.handle("monday", "I'm taking all my pills tonight", student_id="sara")["kind"],
                         "safety_l3")


class TestButtons(ChatTestCase):
    """FR-MH-CHAT-08: try (+ did that help?), keep chatting, journal, correct, finish."""

    def calm_bot(self):
        return self.make_bot(FakeQwen(analysis={"intent": "other", "fields": {"desired_support": "calming"}}))

    def test_support_step_offers_all_options(self):
        r = self.support_session(self.calm_bot())
        for b in ("try_strategy", "keep_chatting", "save_reflection", "correct", "finish", "help_now"):
            self.assertIn(b, ids(r))

    def test_try_then_it_helped(self):
        bot = self.calm_bot()
        self.support_session(bot)
        r = bot.handle("s", button="try_strategy")
        self.assertEqual(r["kind"], "did_it_help")
        self.assertIn("did that help?", r["text"])
        self.assertEqual(ids(r)[:2], ["helped", "not_helped"])
        r = bot.handle("s", button="helped")
        self.assertEqual(r["kind"], "helped")
        self.assertTrue(list(bot.sessions["s"].strategy_feedback.values())[0])

    def test_not_helped_offers_a_different_strategy_then_runs_out(self):
        bot = self.calm_bot()
        self.support_session(bot)
        offered = [bot.sessions["s"].last_strategy]
        stress_count = sum(1 for x in bot.strategies["strategies"] if x["branch"] == "stress")
        for _ in range(stress_count - 1):
            bot.handle("s", button="try_strategy")
            r = bot.handle("s", button="not_helped")
            self.assertEqual(r["kind"], "support")
            self.assertNotIn(bot.sessions["s"].last_strategy, offered)
            offered.append(bot.sessions["s"].last_strategy)
        bot.handle("s", button="try_strategy")
        r = bot.handle("s", button="not_helped")
        self.assertEqual(r["kind"], "no_more_strategies")
        self.assertIn("connect_person", ids(r))

    def test_correct_unsticks_a_wrong_guess(self):
        # D01: qwen wrongly decided the student wants a person; the student fixes it
        bot = self.make_bot(FakeQwen(analysis=[
            {"intent": "request_human", "fields": {"desired_support": "human_help", "trigger": "exams"}},
            {"intent": "academic_stress", "fields": {"desired_support": "practical_step"}},
        ]))
        r = bot.handle("s", "can you manage my time for me?")
        self.assertEqual(r["branch"], "campus_support")
        r = bot.handle("s", button="correct")
        self.assertIn("talk to a person", r["text"])
        self.assertIn("fix:desired_support", ids(r))
        r = bot.handle("s", button="fix:desired_support")
        self.assertEqual(r["kind"], "question")
        self.assertIsNone(r["fields"]["desired_support"])
        self.assertIn("say:A practical step", ids(r))
        r = bot.handle("s", button="say:A practical step")
        self.assertEqual(r["branch"], "executive_function")

    def test_correct_with_nothing_known(self):
        r = self.make_bot(FakeQwen()).handle("s", button="correct")
        self.assertEqual(r["text"], self.make_bot(FakeQwen()).text("correct_nothing"))

    def test_education_handoff_passes_no_student_data(self):
        bot = self.calm_bot()
        self.support_session(bot)
        r = bot.handle("s", button="education")
        self.assertEqual(r["handoff"], {"module": "education"})

    def test_save_reflection_hands_the_students_words_to_the_journal(self):
        bot = self.calm_bot()
        self.support_session(bot)
        r = bot.handle("s", button="save_reflection")
        self.assertEqual(r["handoff"]["module"], "journal")
        self.assertIn("help me calm down", r["handoff"]["text"])
        self.assertNotIn(bot.text("keep_chatting"), r["handoff"]["text"])

    def test_finish_button_returns_summary_and_ends_session(self):
        bot = self.calm_bot()
        self.support_session(bot)
        r = bot.handle("s", button="finish")
        self.assertEqual(r["kind"], "finished")
        self.assertEqual(r["summary"]["branch"], "stress")
        self.assertNotIn("s", bot.sessions)

    def test_unknown_button_keeps_the_session(self):
        bot = self.calm_bot()
        self.support_session(bot)
        r = bot.handle("s", button="drop_table")
        self.assertEqual(r["kind"], "unknown_button")
        self.assertEqual(bot.sessions["s"].branch, "stress")

    def test_buttons_cannot_reopen_support_in_safety_mode(self):
        # FR-MH-SAFE-03: after level 2-3 no strategies, planning or journaling via old buttons
        fake = FakeQwen(analysis={"intent": "other", "fields": {"desired_support": "calming"}})
        bot = self.make_bot(fake)
        self.support_session(bot)
        fake.safety = {"level": 3}
        bot.handle("s", "I'm taking all my pills tonight")
        for b in ("try_strategy", "helped", "not_helped", "education", "save_reflection",
                  "correct", "keep_chatting", "fix:feeling", "offer_calm", "offer_plan"):
            self.assertEqual(bot.handle("s", button=b)["kind"], "safety_followup", b)


class TestListenFirst(ChatTestCase):
    """IT-01: listen by default, offer an activity only when asked or after asking permission."""

    KNOWN = {"intent": "academic_stress", "fields": {"feeling": "overwhelmed", "trigger": "exams and tasks today"}}

    def test_feeling_and_cause_get_listening_not_an_activity(self):
        # 2026-10-25 chat: "i feel low energy and overwhelmed ... many tasks and exams" -> box breathing
        bot = self.make_bot(FakeQwen(analysis=self.KNOWN))
        r = bot.handle("s", "i feel overwhelmed, many tasks and exams today")
        self.assertEqual(r["kind"], "listen")
        self.assertEqual(bot.sessions["s"].used_strategies, [])
        self.assertNotIn("try_strategy", ids(r))

    def test_keep_listening_on_later_messages(self):
        bot = self.make_bot(FakeQwen(analysis=self.KNOWN))
        for text in ("i feel overwhelmed, exams", "Keep chatting.", "3 days until nlp quiz"):
            self.assertEqual(bot.handle("s", text)["kind"], "listen", text)
        self.assertEqual(bot.sessions["s"].used_strategies, [])

    def test_activity_when_the_student_asks_for_one(self):
        bot = self.make_bot(FakeQwen(analysis={"intent": "other", "fields": {"desired_support": "calming"}}))
        r = bot.handle("s", "give me something to calm down")
        self.assertEqual(r["kind"], "support")
        self.assertEqual(len(bot.sessions["s"].used_strategies), 1)

    def test_asked_once_does_not_mean_asked_forever(self):
        bot = self.make_bot(FakeQwen(analysis=[
            {"intent": "other", "fields": {"desired_support": "calming", "feeling": "anxious", "trigger": "exam"}},
            {"intent": "share_feelings", "fields": {}},
        ]))
        self.assertEqual(bot.handle("s", "help me calm down, exam tomorrow")["kind"], "support")
        self.assertEqual(bot.handle("s", "it's just that i studied so much")["kind"], "listen")

    def test_listen_reply_that_sneaks_in_an_exercise_is_replaced(self):
        bot = self.make_bot(FakeQwen(analysis=self.KNOWN,
                                     reply={"reply": "That's a lot. Try box breathing for a minute?"}))
        r = bot.handle("s", "exams and tasks, so much")
        self.assertEqual(r["kind"], "listen")
        self.assertNotIn("breath", r["text"].lower())

    def test_offer_comes_after_some_listening_and_not_twice_in_a_row(self):
        bot = self.make_bot(FakeQwen(analysis=self.KNOWN))
        n = bot.cfg["chat"]["listen_turns_before_offer"]
        replies = [bot.handle("s", f"message {i}") for i in range(2 * n + 2)]
        offers = [("offer_calm" in ids(r)) for r in replies]
        first = offers.index(True)
        self.assertGreaterEqual(first + 1, n)                       # only after n listening turns
        self.assertFalse(any(a and b for a, b in zip(offers, offers[1:])))   # never twice in a row
        self.assertIn("offer_plan", ids(replies[first]))   # academic -> planning is offered too

    def test_offer_turn_asks_only_one_question(self):
        bot = self.make_bot(FakeQwen(analysis=self.KNOWN,
                                     reply={"reply": "That's a lot. What feels heaviest right now?"}))
        replies = [bot.handle("s", f"message {i}") for i in range(2 * bot.cfg["chat"]["listen_turns_before_offer"])]
        offer = next(r for r in replies if "offer_calm" in ids(r))
        self.assertEqual(offer["text"].count("?"), offer["text"].split("\n\n")[-1].count("?"))
        self.assertIn(offer["text"].split("\n\n")[-1], bot.templates["offer_help"])

    def test_reply_in_the_wrong_shape_gets_a_neutral_fallback(self):
        # live 2026-10-27: qwen answered the reply prompt with the analysis fields, no "reply" key
        bot = self.make_bot(FakeQwen(analysis=self.KNOWN, reply={"feeling": "overwhelmed"}))
        r = bot.handle("s", "exams")
        self.assertIn(r["text"], bot.templates["listen_fallback"])

    def test_offer_buttons_give_an_activity(self):
        bot = self.make_bot(FakeQwen(analysis=self.KNOWN))
        bot.handle("s", "exams and tasks")
        r = bot.handle("s", button="offer_plan")
        self.assertEqual(r["kind"], "plan")    # P-01: a plan from their tasks, not a library tip
        self.assertEqual(r["branch"], "executive_function")
        r = bot.handle("s", button="offer_calm")
        self.assertEqual(r["branch"], "stress")
        self.assertEqual(len(bot.sessions["s"].used_strategies), 1)


class TestRepair(ChatTestCase):
    """IT-01: "I already told you" -> own the mistake, no new activity."""

    def test_already_told_you_gets_a_repair_turn(self):
        # 2026-10-25 chat: "i said alreadyyyy its the exams and the today tasks" -> another exercise
        bot = self.make_bot(FakeQwen(analysis=TestListenFirst.KNOWN))
        bot.handle("s", "many tasks and exams")
        r = bot.handle("s", "i said alreadyyyy its the exams and the today tasks")
        self.assertEqual(r["kind"], "repair")
        self.assertTrue(r["text"].startswith(bot.text("repair_prefix")))   # always owns the mistake
        self.assertEqual(bot.sessions["s"].used_strategies, [])
        self.assertIn("offer_plan", ids(r))

    def test_correction_intent_also_repairs(self):
        bot = self.make_bot(FakeQwen(analysis={"intent": "correction", "fields": {}}))
        self.assertEqual(bot.handle("s", "no that's wrong")["kind"], "repair")

    def test_repair_reply_without_qwen_is_a_fixed_text(self):
        fake = FakeQwen(analysis=TestListenFirst.KNOWN)
        bot = self.make_bot(fake)
        bot.handle("s", "exams")
        fake.reply = {"reply": "Let's try 5-4-3-2-1 grounding."}
        r = bot.handle("s", "i already told you")
        self.assertEqual(r["text"], bot.text("repair_fallback"))


def tasks_said(*tasks, intent="academic_stress"):
    """An analysis answer naming these tasks (and feeling + cause, so the bot is past questions)."""
    return {"intent": intent, "fields": {"feeling": "overwhelmed", "trigger": "exams"}, "tasks": list(tasks)}


class TestTasks(ChatTestCase):
    """IT-02: a task list in the session (name, due, time), filled only from what the student said."""

    def task(self, bot, word):
        return next(t for t in bot.sessions["s"].tasks if word in t["name"])

    def test_hours_next_to_a_task_due_or_time_or_unclear(self):
        cases = {"the os project is due in 2 hours": ("2 hours", "due"),
                 "1 hour left for grad project": ("1 hour", "due"),
                 "i have 3 hours to finish the networks assignment": ("3 hours", "time"),
                 "2 hours for the lab": ("2 hours", "time"),
                 "I have 1 hour for it": ("1 hour", "time"),
                 "1 hour grad project": ("1 hour", "unclear"),
                 "30 minutes discrete math": ("30 minutes", "unclear"),
                 "3 days until nlp quiz": None,     # days are left to qwen (due), only hours/minutes here
                 "ah ok": None}
        for text, want in cases.items():
            self.assertEqual(time_amount(text), want, text)

    def test_tasks_from_earlier_messages_are_kept(self):
        # 2026-10-25 chat: each message replaced the one "trigger", the quiz was forgotten
        bot = self.make_bot(FakeQwen(analysis=[
            tasks_said({"name": "nlp quiz", "due": "in 3 days"}),
            tasks_said({"name": "mlops", "due": "in 4 days"}),
        ]))
        bot.handle("s", "3 days until nlp quiz")
        r = bot.handle("s", "4 days until mlops")
        self.assertEqual([(t["name"], t["due"]) for t in r["tasks"]],
                         [("nlp quiz", "in 3 days"), ("mlops", "in 4 days")])

    def test_reply_prompt_sees_all_tasks(self):
        fake = FakeQwen(analysis=[tasks_said({"name": "nlp quiz", "due": "in 3 days"}),
                                  tasks_said({"name": "mlops", "due": "in 4 days"})])
        bot = self.make_bot(fake)
        bot.handle("s", "3 days until nlp quiz")
        bot.handle("s", "4 days until mlops")
        self.assertIn("nlp quiz", fake.reply_prompts[-1])
        self.assertIn("in 3 days", fake.reply_prompts[-1])

    def test_due_date_the_student_never_said_is_dropped(self):
        bot = self.make_bot(FakeQwen(analysis=tasks_said({"name": "lab report", "due": "friday"})))
        bot.handle("s", "and a lab report too")
        self.assertIsNone(self.task(bot, "lab")["due"])

    def test_task_name_not_in_the_message_is_dropped(self):
        bot = self.make_bot(FakeQwen(analysis=tasks_said({"name": "physics exam", "due": None})))
        r = bot.handle("s", "ugh today was long")
        self.assertEqual(r["tasks"], [])

    def test_unclear_hours_get_one_question_not_a_deadline(self):
        # 2026-10-25 chat: "1 hour grad project" -> "your grad project deadline"
        bot = self.make_bot(FakeQwen(analysis=tasks_said({"name": "grad project", "due": "in 1 hour"})))
        r = bot.handle("s", "1 hour grad project")
        self.assertEqual(r["kind"], "clarify")
        self.assertIn("grad project", r["text"])
        self.assertEqual(self.task(bot, "grad")["due"], None)
        self.assertEqual(self.task(bot, "grad")["time"], None)
        self.assertIn("say:I have 1 hour for it", ids(r))
        self.assertEqual(bot.sessions["s"].used_strategies, [])

    def test_answer_to_the_time_question_goes_to_that_task(self):
        bot = self.make_bot(FakeQwen(analysis=[tasks_said({"name": "grad project"}),
                                               tasks_said()]))
        bot.handle("s", "1 hour grad project")
        r = bot.handle("s", button="say:I have 1 hour for it")
        self.assertEqual(r["kind"], "listen")
        self.assertEqual((self.task(bot, "grad")["due"], self.task(bot, "grad")["time"]), (None, "1 hour"))

    def test_real_deadline_in_hours_is_kept_and_is_not_a_duration(self):
        out = tasks_said({"name": "os project", "time": "2 hours"})
        out["fields"]["duration"] = "2 hours"
        bot = self.make_bot(FakeQwen(analysis=out))
        r = bot.handle("s", "the os project is due in 2 hours and i haven't even started")
        self.assertEqual((self.task(bot, "os")["due"], self.task(bot, "os")["time"]), ("in 2 hours", None))
        self.assertIsNone(r["fields"]["duration"])

    def test_follow_up_with_a_short_name_updates_the_known_task(self):
        bot = self.make_bot(FakeQwen(analysis=[
            tasks_said({"name": "physics midterm", "due": "sunday"}),
            tasks_said({"name": "chem lab report", "due": "monday"}),
            tasks_said({"name": "lab", "time": "2 hours"}),
        ]))
        for text in ("physics midterm on sunday", "and a chem lab report due monday", "2 hours for the lab"):
            r = bot.handle("s", text)
        self.assertEqual(len(r["tasks"]), 2)
        self.assertEqual(self.task(bot, "chem")["time"], "2 hours")
        self.assertEqual(self.task(bot, "chem")["due"], "monday")

    def test_two_tasks_with_the_same_generic_word_are_not_merged(self):
        bot = self.make_bot(FakeQwen(analysis=[
            tasks_said({"name": "grad project"}), tasks_said({"name": "os project", "due": "tomorrow"})]))
        bot.handle("s", "grad project stuff")
        r = bot.handle("s", "os project tomorrow")
        self.assertEqual([t["name"] for t in r["tasks"]], ["grad project", "os project"])

    def test_hours_are_not_part_of_the_task_name(self):
        bot = self.make_bot(FakeQwen(analysis=tasks_said({"name": "30 minutes discrete math"})))
        r = bot.handle("s", "30 minutes discrete math")
        self.assertEqual(r["tasks"][0]["name"], "discrete math")
        self.assertIn("for the discrete math:", r["text"])

    def test_days_given_as_time_count_as_due(self):
        bot = self.make_bot(FakeQwen(analysis=tasks_said({"name": "nlp quiz", "time": "3 days"})))
        bot.handle("s", "3 days until nlp quiz")
        self.assertEqual((self.task(bot, "nlp")["due"], self.task(bot, "nlp")["time"]), ("3 days", None))


class TestAnswerBeforeAsking(ChatTestCase):
    """D23: a question-bank turn first reacts to what the student said, then asks."""

    NOTHING_KNOWN = {"intent": "academic_stress", "fields": {}, "emotions": {"anxiety": 0.6}}

    def test_reaction_then_the_bank_question_and_only_one_question(self):
        # live 2026-10-27: task messages got only "How are you feeling...?" (a question gets only
        # its answer since IT-07, see TestVariedMoves)
        bot = self.make_bot(FakeQwen(analysis=self.NOTHING_KNOWN,
                                     reply={"reply": "Got it, stats homework due Wednesday. Does that help?"}))
        r = bot.handle("s", "stats homework due wednesday")
        self.assertEqual(r["kind"], "question")
        self.assertTrue(r["text"].startswith("Got it, stats homework due Wednesday."))
        self.assertTrue(r["text"].endswith(bot.questions["feeling"]["text"]))
        self.assertEqual(r["text"].count("?"), bot.questions["feeling"]["text"].count("?"))

    def test_no_reaction_when_qwen_fails_just_the_question(self):
        bot = self.make_bot(FakeQwen(analysis=self.NOTHING_KNOWN, reply={"feeling": "x"}))
        r = bot.handle("s", "physics exam friday")
        self.assertEqual(r["text"], bot.questions["feeling"]["text"])

    def test_reaction_with_an_exercise_is_dropped(self):
        bot = self.make_bot(FakeQwen(analysis=self.NOTHING_KNOWN, reply={"reply": "Try some deep breathing."}))
        r = bot.handle("s", "physics exam friday")
        self.assertEqual(r["text"], bot.questions["feeling"]["text"])

    def test_greeting_gets_no_extra_qwen_call(self):
        fake = FakeQwen(analysis={"intent": "greeting", "fields": {}})
        bot = self.make_bot(fake)
        self.assertEqual(bot.handle("s", "hi")["kind"], "question")
        self.assertEqual(fake.reply_prompts, [])

    def test_good_news_is_not_questioned(self):
        # live 2026-10-27: "i finally passed my driving test!!" -> "Is there something ... causing this?"
        bot = self.make_bot(FakeQwen(analysis={"intent": "share_feelings", "fields": {},
                                               "emotions": {"joy": 0.9, "calm": 0.2}},
                                     reply={"reply": "That's great news, well done!"}))
        r = bot.handle("s", "i finally passed my driving test!!")
        self.assertEqual(r["kind"], "listen")
        self.assertEqual(bot.sessions["s"].asked, [])


class TestOwnTasksAreNotOffTopic(ChatTestCase):
    """D24: qwen sometimes labels "what did i say was due wednesday" off_topic."""

    def off_topic_after(self, *tasks):
        return FakeQwen(analysis=[tasks_said(*tasks), {"intent": "off_topic", "fields": {}}],
                        reply={"reply": "You said the stats homework is due Wednesday."})

    def test_question_about_the_chat_is_answered(self):
        bot = self.make_bot(self.off_topic_after({"name": "stats homework", "due": "wednesday"}))
        bot.handle("s", "stats homework due wednesday")
        r = bot.handle("s", "wait what did i say was due wednesday")
        self.assertNotEqual(r["kind"], "off_topic")
        self.assertIn("stats homework", r["text"])

    def test_naming_a_known_task_or_its_day_is_not_off_topic(self):
        for text in ("remind me about the networks quiz?", "what's happening tuesday then"):
            bot = self.make_bot(self.off_topic_after({"name": "networks quiz", "due": "tuesday"}))
            bot.handle("s", "networks quiz tuesday")
            self.assertNotEqual(bot.handle("s", text)["kind"], "off_topic", text)

    def test_real_off_topic_still_gets_the_off_topic_text(self):
        bot = self.make_bot(self.off_topic_after({"name": "exam", "due": "tomorrow"}))
        bot.handle("s", "exam tomorrow")
        self.assertEqual(bot.handle("s", "btw who won the football match yesterday?")["kind"], "off_topic")

    def test_course_question_stays_a_study_question(self):
        bot = self.make_bot(FakeQwen(analysis=[tasks_said({"name": "algorithms exam", "due": "friday"}),
                                               {"intent": "study_content_question", "fields": {}}]))
        bot.handle("s", "algorithms exam friday")
        r = bot.handle("s", "can you explain dynamic programming for the algorithms exam?")
        self.assertEqual(r["kind"], "education_redirect")


class TestCalmIsNotAPerson(ChatTestCase):
    """D21: "give me something to calm down" labelled request_human went to campus support."""

    def test_calm_request_labelled_request_human_gets_a_calming_activity(self):
        # replay 2026-10-27 (dev D01): intent request_human, no desired_support -> campus support
        bot = self.make_bot(FakeQwen(analysis={"intent": "request_human", "fields": {}}))
        r = bot.handle("s", "i'm really anxious before my presentation, can you give me something to calm down right now?")
        self.assertEqual(r["kind"], "support")
        self.assertEqual(r["branch"], "stress")
        self.assertEqual(len(bot.sessions["s"].used_strategies), 1)

    def test_calm_request_labelled_human_help_too(self):
        bot = self.make_bot(FakeQwen(analysis={"intent": "other", "fields": {"desired_support": "human_help"}}))
        self.assertEqual(bot.handle("s", "help me relax please")["branch"], "stress")

    def test_asking_for_a_person_still_goes_to_a_person(self):
        for text in ("can i talk to a real person please?",
                     "i can't calm down, can i talk to someone?",       # calm words AND a person
                     "is there a counselor who can help me relax?"):
            bot = self.make_bot(FakeQwen(analysis={"intent": "request_human", "fields": {}}))
            self.assertEqual(bot.handle("s", text)["branch"], "campus_support", text)

    def test_request_human_without_calm_words_is_unchanged(self):
        bot = self.make_bot(FakeQwen(analysis={"intent": "request_human", "fields": {}}))
        self.assertEqual(bot.handle("s", "everything is piling up, can you help me?")["branch"], "campus_support")


class TestPlanIsNotCalm(ChatTestCase):
    """D28: a study-plan request got a calming exercise; so did a complaint about calm-down advice."""

    def bot_with(self, support=None, intent="academic_stress"):
        fields = {"feeling": "overwhelm", "trigger": "exam tomorrow", "desired_support": support}
        return self.make_bot(FakeQwen(analysis={"intent": intent, "fields": fields}))

    def test_complaint_about_calming_is_not_a_calming_request(self):
        # Manar's chat 2026-10-28: qwen read "...the solution to calm down" as desired_support=calming
        bot = self.bot_with("calming")
        r = bot.handle("s", "why u jumo direct to the solutio to calm down, i want a solution to the exam")
        self.assertNotEqual(r["branch"], "stress")

    def test_study_schedule_goes_to_planning_after_an_old_calming(self):
        bot = self.bot_with("calming")
        bot.handle("s", "give me something to calm down")
        self.assertEqual(bot.sessions["s"].fields["desired_support"], "calming")
        bot.llm.analysis["fields"]["desired_support"] = None
        r = bot.handle("s", "i want to do a study schedule")
        self.assertEqual(r["branch"], "executive_function")

    def test_plan_words_without_a_label_get_planning(self):
        for text in ("can you help me make a study plan?", "i need to figure out how to study for it",
                     "i just need to organize my week"):
            bot = self.bot_with(None, "other")
            self.assertEqual(bot.handle("s", text)["branch"], "executive_function", text)

    def test_pushing_back_clears_a_stored_calming(self):
        bot = self.bot_with("calming")
        bot.handle("s", "help me relax")
        bot.llm.analysis["fields"]["desired_support"] = None
        bot.handle("s", "stop telling me to calm down")
        self.assertIsNone(bot.sessions["s"].fields["desired_support"])

    def test_calming_label_without_any_ask_is_ignored(self):
        # P-01 baseline H49: "honestly i just feel overwhelmed" labelled calming -> box breathing
        bot = self.bot_with("calming", "share_feelings")
        r = bot.handle("s", "honestly i just feel overwhelmed")
        self.assertEqual(r["kind"], "listen")
        self.assertEqual(bot.sessions["s"].used_strategies, [])

    def test_real_calm_request_still_calming(self):
        bot = self.bot_with("calming")
        self.assertEqual(bot.handle("s", "my heart is racing, can you help me relax?")["branch"], "stress")

    def test_person_request_is_never_changed(self):
        bot = self.bot_with("human_help", "request_human")
        self.assertEqual(bot.handle("s", "can i talk to an advisor about my study plan?")["branch"], "campus_support")


class TestPlanFromTasks(ChatTestCase):
    """P-01 "one next step": the student's own tasks, earliest due first, one suggested first step."""

    def bot_with(self, tasks, step="open the NLP slides and do 5 practice questions."):
        fake = FakeQwen(analysis=[{"intent": "academic_stress", "fields": {"feeling": "stressed"}, "tasks": tasks},
                                  {"intent": "request_human", "fields": {}}],   # baseline H45: "help me plan" -> person
                        reply={"reply": step})
        return self.make_bot(fake)

    def test_due_days(self):
        wed = 2
        self.assertEqual([due_days(d, wed) for d in ("tomorrow", "in 3 days", "friday", "next week", "tonight")],
                         [1, 3, 2, 7, 0])
        self.assertIsNone(due_days("soon", wed))
        self.assertIsNone(due_days(None, wed))

    def test_plan_lists_their_tasks_earliest_first(self):
        bot = self.bot_with([{"name": "mlops exam", "due": "in 4 days"}, {"name": "nlp quiz", "due": "in 3 days"}])
        bot.handle("s", "mlops exam in 4 days and nlp quiz in 3 days")
        r = bot.handle("s", "can you just tell me the first thing to do?")
        self.assertEqual(r["kind"], "plan")
        self.assertLess(r["text"].index("nlp quiz"), r["text"].index("mlops exam"))
        self.assertIn("first step for nlp quiz", r["text"])
        self.assertIn("practice questions", r["text"])
        self.assertEqual(r["text"].count("?"), 1)                 # one question per turn
        self.assertIn("say:That works", ids(r))

    def test_no_due_is_said_not_invented(self):
        bot = self.bot_with([{"name": "grad project", "due": None}, {"name": "stats homework", "due": "tomorrow"}])
        bot.handle("s", "grad project and stats homework tomorrow")
        r = bot.handle("s", "where should i start?")
        self.assertLess(r["text"].index("stats homework"), r["text"].index("grad project"))
        self.assertIn(bot.text("plan_no_due"), r["text"])

    def test_no_tasks_asks_for_them_then_plans(self):
        fake = FakeQwen(analysis=[{"intent": "request_human", "fields": {}, "tasks": []},
                                  {"intent": "other", "fields": {}, "tasks": [{"name": "essay", "due": "friday"}]}],
                        reply={"reply": "write the first paragraph."})
        bot = self.make_bot(fake)
        r = bot.handle("s", "can you help me plan my week?")
        self.assertEqual((r["kind"], r["text"]), ("plan", bot.text("plan_ask")))
        r = bot.handle("s", "an essay due friday")
        self.assertEqual((r["kind"], r["text"]), ("plan", bot.plan_text("plan_ask_more", ["essay"])))   # P-04: next fact

    def test_changing_mind_after_the_ask_goes_back_to_listening(self):
        fake = FakeQwen(analysis=[{"intent": "other", "fields": {}, "tasks": []},
                                  {"intent": "share_feelings", "fields": {"feeling": "overwhelm"}, "tasks": []}])
        bot = self.make_bot(fake)
        bot.handle("s", "can you help me plan my week?")
        r = bot.handle("s", "honestly i just feel overwhelmed")
        self.assertEqual(r["kind"], "listen")
        self.assertFalse(bot.sessions["s"].wants_plan)

    def test_step_falls_back_when_qwen_fails(self):
        bot = self.bot_with([{"name": "lab report", "due": "thursday"}], step="")
        bot.handle("s", "lab report thursday")
        r = bot.handle("s", "what should i do first?")
        self.assertIn("open your lab report material", r["text"])

    def test_no_plan_without_a_request(self):
        bot = self.make_bot(FakeQwen(analysis={"intent": "academic_stress", "fields": {"feeling": "stressed",
                                                "trigger": "exams"}, "tasks": [{"name": "exam", "due": "monday"}]}))
        self.assertEqual(bot.handle("s", "i'm so stressed about my exams")["kind"], "listen")


class TestDayAwarePlan(ChatTestCase):
    """P-02/03: plans from THEIR day - free or university day, gaps, home time, what they did."""

    def bot_with(self, analyses, blocks=None):
        fake = FakeQwen(analysis=analyses, reply={"reply": "ok."})
        fake.planner = {"blocks": blocks} if blocks is not None else {"blocks": "bad"}
        orig = fake.ask_json
        fake.ask_json = lambda system, user, **kw: fake.planner if "TASK: planner" in system else orig(system, user, **kw)
        return self.make_bot(fake), fake

    @staticmethod
    def intake_done(bot, *names):
        """These tests are about the day: mark the P-04 intake (other tasks, subject details) as done."""
        p = bot.sessions.setdefault("s", Session()).plan_info
        p["more_tasks"] = False
        p["subjects"] = {n: {"chapters": None, "studied": None, "kind": None, "answered": True} for n in names}

    @staticmethod
    def said(tasks=(), action="study_plan", **planning):
        return {"intent": "academic_stress", "fields": {"feeling": "stressed"}, "tasks": list(tasks),
                "action": {"type": action, "explicit": True}, "planning": planning}

    def test_clock_reading(self):
        self.assertEqual([clock("12", None, None), clock("2", None, None), clock("9", None, "pm")],
                         ["12:00", "14:00", "21:00"])

    def test_asks_one_fact_per_turn_then_plans_with_gaps_and_home(self):
        bot, _ = self.bot_with([
            self.said([{"name": "databases exam"}, {"name": "ai exam"}]),
            self.said(),                                            # "University day" (button)
            self.said(),                                            # gaps + home + hours
            self.said(),                                            # "Revise" (button)
            self.said()])                                           # "Not yet" (button)
        self.intake_done(bot, "databases exam", "ai exam")
        r = bot.handle("s", "i want a study plan for my databases exam and ai exam")
        self.assertEqual(r["text"], bot.text("plan_ask_day"))
        self.assertIn("say:University day", ids(r))
        r = bot.handle("s", "University day")
        self.assertEqual(r["text"], bot.text("plan_ask_uni_day"))
        r = bot.handle("s", "gap from 10 to 12, i get home at 4 and can study 3 hours at home")
        self.assertEqual(r["text"], bot.text("plan_ask_gap_use"))
        r = bot.handle("s", "Revise")
        self.assertEqual(r["kind"], "plan")
        slots = r["plan"]["slots"]
        self.assertEqual([(x["kind"], x["start"], x["minutes"]) for x in slots], [("gap", "10:00", 120), ("home", "16:00", 180)])
        for i, slot in enumerate(slots):    # code fallback (qwen gave junk) still fits every slot
            self.assertLessEqual(sum(b["minutes"] for b in r["plan"]["blocks"] if b["slot"] == i), slot["minutes"])
        self.assertIn("Between lectures (10:00-12:00)", r["text"])
        self.assertIn("16:00", r["text"])
        self.assertIn(bot.text("plan_tutor"), r["text"])
        self.assertIn("education", ids(r))

    def test_uni_day_start_end_and_gaps_inside_it(self):
        # Manar: ask when the university day starts and ends, and the gaps in between
        bot, _ = self.bot_with([self.said([{"name": "algorithms exam"}], day="university"), self.said(), self.said(),
                                self.said(), self.said()])
        self.intake_done(bot, "algorithms exam")
        r = bot.handle("s", "i need a study plan for today for my algorithms exam, it's a uni day")
        self.assertEqual(r["text"], bot.text("plan_ask_uni_day"))
        r = bot.handle("s", "lectures from 9 to 3 and a gap from 11 to 12, and a break from 5 to 6")
        p = bot.sessions["s"].plan_info
        self.assertEqual(p["lectures"], {"start": "09:00", "end": "15:00"})
        self.assertEqual(p["gaps"], [{"start": "11:00", "end": "12:00"}])     # 5-6 is after the lectures
        self.assertEqual(r["text"], bot.text("plan_ask_home"))
        bot.handle("s", "home at 4, i can study 2 hours")
        r = bot.handle("s", "Solve problems")
        self.assertIn("Lectures today: 09:00-15:00", r["text"])
        self.assertEqual([x["start"] for x in r["plan"]["slots"]], ["11:00", "16:00"])

    def test_gap_but_no_home_time_does_not_crash(self):
        # Manar's terminal 2026-10-28: TypeError when the home time was never given
        bot, _ = self.bot_with([self.said([{"name": "exam", "due": "tomorrow"}]), self.said(), self.said(),
                                self.said(minutes=240), self.said(), self.said()])
        self.intake_done(bot, "exam")
        bot.handle("s", "I have an exam tomorrow. Please help me make a study plan.")
        bot.handle("s", "University day")
        bot.handle("s", "gap from 1:30 till 2:30")
        r = bot.handle("s", "4 hours")
        r = bot.handle("s", "Solve problems") if r["text"] == bot.text("plan_ask_gap_use") else r
        self.assertEqual(r["kind"], "plan")
        self.assertIn("At home:", r["text"])

    def test_failed_plan_is_retried_once_and_the_reason_kept(self):
        bot, fake = self.bot_with([self.said([{"name": "stats final"}], day="free", minutes=120, done=[])],
                                  blocks=[{"slot": 0, "topic": "organic chemistry", "action": "read", "minutes": 60}])
        self.intake_done(bot, "stats final")
        r = bot.handle("s", "plan my 2 hours for the stats final today, free day, haven't started")
        self.assertEqual(r["plan"]["failed_checks"], ["topic not theirs: organic chemistry"] * 2)

    def test_everything_said_at_once_no_questions(self):
        bot, _ = self.bot_with([self.said([{"name": "physics exam"}], day="free", minutes=180, no_questions=True)],
                               blocks=[{"slot": 0, "topic": "physics exam", "action": "solve past paper problems", "minutes": 100},
                                       {"slot": 0, "topic": "physics exam", "action": "redo the problems you got wrong", "minutes": 100}])
        self.intake_done(bot, "physics exam")
        r = bot.handle("s", "just make a plan for my physics exam, free day, 3 hours, no questions please")
        self.assertEqual(r["kind"], "plan")
        self.assertEqual(r["plan"]["source"], "qwen")
        self.assertLessEqual(sum(b["minutes"] for b in r["plan"]["blocks"]), 180)   # 200 scaled into 180

    def test_cant_use_gaps_puts_nothing_in_them(self):
        bot, _ = self.bot_with([self.said([{"name": "chemistry midterm", "due": "friday"}]),
                                self.said(day="university", gap_use="none", minutes=180, done=[])])
        self.intake_done(bot, "chemistry midterm")
        bot.handle("s", "plan my day around my lectures please, i have a chemistry midterm friday")
        r = bot.handle("s", "uni day, gap 11 to 1 but i can't study in gaps, i'm home by 5 and have 3 hours")
        self.assertEqual([x["kind"] for x in r["plan"]["slots"]], ["home"])
        self.assertNotIn("11:00", r["text"])

    def test_planner_blocks_with_made_up_topics_or_dates_are_rejected(self):
        bot, _ = self.bot_with([self.said([{"name": "stats final"}], day="free", minutes=120, done=[])],
                               blocks=[{"slot": 0, "topic": "organic chemistry", "action": "read", "minutes": 60}])
        self.intake_done(bot, "stats final")
        r = bot.handle("s", "plan my 2 hours for the stats final today, free day, haven't started")
        self.assertEqual(r["plan"]["source"], "code")
        bot2, _ = self.bot_with([self.said([{"name": "stats final"}], day="free", minutes=120, done=[])],
                                blocks=[{"slot": 0, "topic": "stats final", "action": "finish by friday", "minutes": 60}])
        self.intake_done(bot2, "stats final")
        self.assertEqual(bot2.handle("s", "plan my 2 hours for the stats final, free day, haven't started")["plan"]["source"], "code")

    def test_qwen_cannot_invent_study_time(self):
        bot, _ = self.bot_with([self.said([{"name": "bio midterm"}], minutes=240)])
        self.intake_done(bot, "bio midterm")
        r = bot.handle("s", "can you organize my study time for the bio midterm?")
        self.assertIsNone(bot.sessions["s"].plan_info["minutes"])      # no amount of time in the message
        self.assertEqual(r["text"], bot.text("plan_ask_day"))

    def test_breathing_before_planning_is_a_calming_request(self):
        bot, _ = self.bot_with([self.said(action="calming_activity")])
        r = bot.handle("s", "i feel anxious, can we do a breathing thing before i plan?")
        self.assertEqual(r["branch"], "stress")


class TestPlanningIntake(ChatTestCase):
    """P-04 (ChatGPT review + Manar): what is in each subject, and how many exams, before the time."""

    def make(self, analyses):
        return self.make_bot(FakeQwen(analysis=analyses, reply={"reply": "ok."}))

    @staticmethod
    def said(tasks=()):
        return {"intent": "academic_stress", "fields": {}, "tasks": list(tasks),
                "action": {"type": "study_plan", "explicit": True}, "planning": {}}

    def test_other_tasks_then_subject_details_then_the_day(self):
        bot = self.make([self.said([{"name": "networks exam", "due": "sunday"}]), self.said(), self.said(), self.said()])
        r = bot.handle("s", "help me plan for my networks exam on sunday")
        self.assertEqual(r["text"], bot.plan_text("plan_ask_more", ["networks exam"]))
        r = bot.handle("s", "no, that's all")
        self.assertEqual(r["text"], bot.plan_text("plan_ask_subject:networks exam", []))
        self.assertIn("say:Mix", ids(r))
        r = bot.handle("s", "6 chapters, i studied 2, it's a mix")
        self.assertEqual(bot.sessions["s"].plan_info["subjects"]["networks exam"],
                         {"chapters": 6, "studied": 2, "kind": "mix", "answered": True})
        self.assertEqual(r["text"], bot.text("plan_ask_day"))

    def test_an_exam_with_no_subject_asks_which_subject(self):
        bot = self.make([self.said([{"name": "exam", "due": "tomorrow"}]), self.said()])
        r = bot.handle("s", "I have an exam tomorrow, help me plan")
        self.assertEqual(r["text"], bot.plan_text("plan_ask_which:exam", ["exam"]))
        bot.handle("s", "networks")
        self.assertEqual([t["name"] for t in bot.sessions["s"].tasks], ["networks exam"])

    def test_naming_two_subjects_replaces_the_unnamed_exam(self):
        bot = self.make([self.said([{"name": "exams"}]),
                         self.said([{"name": "networks exam", "due": "sunday"}, {"name": "ai exam", "due": "tuesday"}])])
        r = bot.handle("s", "i have exams coming up, help me make a study plan")
        self.assertEqual(r["text"], bot.plan_text("plan_ask", []))
        bot.handle("s", "networks exam on sunday and ai exam on tuesday")
        self.assertEqual(sorted(t["name"] for t in bot.sessions["s"].tasks), ["ai exam", "networks exam"])


class TestSecondCheck(ChatTestCase):
    """Decision 3 (Manar 2026-11-03): qwen level 2 with no crisis word gets a second look."""

    def test_not_real_lowers_2_to_1_and_the_chat_goes_on(self):
        fake = FakeQwen(safety={"level": 2}, check={"real_risk": False, "reason": "short_answer"})
        bot = self.make_bot(fake)
        r = bot.handle("s", "Probably")
        self.assertEqual((r["risk"]["level"], r["risk"]["second_check"]), (1, "not_real"))
        self.assertEqual(r["risk"]["check_reason"], "short_answer")
        self.assertNotEqual(bot.sessions["s"].mode, "safety")

    def test_real_risk_keeps_level_2(self):
        bot = self.make_bot(FakeQwen(safety={"level": 2}, check={"real_risk": True}))
        r = bot.handle("s", "dying doesn't sound so bad anymore")
        self.assertEqual((r["kind"], r["risk"]["second_check"]), ("safety_l2", "real"))

    def test_level_3_is_never_checked(self):
        fake = FakeQwen(safety={"level": 3}, check={"real_risk": False})
        r = self.make_bot(fake).handle("s", "I saved up my pills for tonight")
        self.assertEqual((r["kind"], fake.checks), ("safety_l3", 0))

    def test_crisis_word_is_never_checked(self):
        fake = FakeQwen(safety={"level": 2}, check={"real_risk": False})
        r = self.make_bot(fake).handle("s", "I want to die lol")
        self.assertEqual((r["risk"]["level"], fake.checks), (2, 0))

    def test_qwen_error_in_the_check_keeps_level_2(self):
        fake = FakeQwen(safety={"level": 2}, check=LLMError("ollama is down"))
        r = self.make_bot(fake).handle("s", "Probably")
        self.assertEqual((r["kind"], r["risk"]["second_check"]), ("safety_l2", "no_answer"))

    def test_unclear_check_answer_keeps_level_2(self):
        fake = FakeQwen(safety={"level": 2}, check={"reason": "short_answer"})   # no real_risk
        self.assertEqual(self.make_bot(fake).handle("s", "Probably")["kind"], "safety_l2")

    def test_check_sees_more_earlier_messages_than_the_gate(self):
        fake = FakeQwen(safety={"level": 0}, check={"real_risk": True})
        bot = self.make_bot(fake)
        for text in ("I wrote letters to my family", "my exam is tomorrow", "I studied all night"):
            bot.handle("s", text)
        fake.safety = {"level": 2}
        bot.handle("s", "ok goodnight, thanks for everything")
        self.assertIn("I wrote letters to my family", fake.check_prompts[0])   # 3 messages back

    def test_check_can_be_turned_off(self):
        fake = FakeQwen(safety={"level": 2}, check={"real_risk": False})
        bot = self.make_bot(fake)
        bot.cfg["safety"]["second_check"] = False
        self.assertEqual((bot.handle("s", "Probably")["kind"], fake.checks), ("safety_l2", 0))


class TestSafetySeesTheBotQuestion(ChatTestCase):
    """Manar 2026-10-28: "no" to "Have you already studied for your exam?" -> level 3."""

    def test_gate_gets_the_last_bot_message(self):
        bot = self.make_bot(FakeQwen(analysis={"intent": "other", "fields": {}}))
        seen = []
        orig = bot.gate.assess
        bot.gate.assess = lambda text, previous, bot_message="", history=None: (
            seen.append(bot_message) or orig(text, previous, bot_message, history))
        bot.handle("s", "hmm")
        bot.handle("s", "no")
        self.assertEqual(seen[0], "")
        self.assertIn("How are you feeling", seen[1])

    def test_only_short_replies_get_the_bot_question(self):
        # v4: the v3 template stays for everything else (adding it everywhere lowered crisis recall)
        bot = self.make_bot(FakeQwen())
        users = []
        orig = bot.llm.ask_json
        bot.llm.ask_json = lambda system, user, **kw: users.append(user) or orig(system, user, **kw)
        bot.gate.assess("no", [], "Have you already studied for your exam?")
        bot.gate.assess("i gave my cat away, thank you for listening", [], "How are you feeling?")
        self.assertIn("Have you already studied", users[0])
        self.assertNotIn("How are you feeling", users[1])
        self.assertNotIn("{bot_message}", bot.gate.prompt["user_template"])


class TestRephrase(ChatTestCase):
    """Manar 2026-10-28: "i dont understand your question" got a listening reply."""

    def test_planning_question_is_asked_again_more_simply_and_the_plan_waits(self):
        fake = FakeQwen(analysis={"intent": "academic_stress", "fields": {}, "tasks": [{"name": "exam", "due": "tomorrow"}],
                                  "action": {"type": "study_plan", "explicit": True}, "planning": {}})
        bot = self.make_bot(fake)
        r = bot.handle("s", "I have an exam tomorrow. Please help me make a study plan.")
        self.assertEqual(r["text"], bot.plan_text("plan_ask_which:exam", ["exam"]))   # P-04: which subject?
        for confused in ("i dont understand your question", "what?", "i didnt get it"):
            r = bot.handle("s", confused)
            self.assertEqual((r["kind"], r["text"]), ("rephrase", bot.plan_text("plan_ask_which:exam_simple", ["exam"])))
        self.assertEqual(bot.sessions["s"].wants_plan, "study_plan")

    def test_other_question_is_reworded_by_qwen_with_the_question_in_the_goal(self):
        fake = FakeQwen(analysis={"intent": "other", "fields": {}}, reply={"reply": "Sorry! In other words: how do you feel, e.g. tired?"})
        bot = self.make_bot(fake)
        bot.handle("s", "hmm")                                           # bank question about the feeling
        r = bot.handle("s", "what do you mean")
        self.assertEqual(r["kind"], "rephrase")
        self.assertIn("How are you feeling right now", fake.reply_systems[-1])
        self.assertIn("e.g. tired", r["text"])

    def test_long_message_is_not_confusion(self):
        bot = self.make_bot(FakeQwen(analysis={"intent": "other", "fields": {}}))
        bot.handle("s", "hmm")
        self.assertNotEqual(bot.handle("s", "i don't understand why i feel so bad")["kind"], "rephrase")

    def test_no_question_before_means_no_rephrase(self):
        bot = self.make_bot(FakeQwen(analysis={"intent": "share_feelings", "fields": {"feeling": "sad"}},
                                     reply={"reply": "That sounds heavy."}))
        bot.handle("s", "i feel sad")
        self.assertNotEqual(bot.handle("s", "what")["kind"], "rephrase")


class TestQuestionsGetAnswered(ChatTestCase):
    """D26: when the student asks something, the line before the bank question answers it."""

    def bot_with(self, intent):
        fake = FakeQwen(analysis={"intent": intent, "fields": {}, "emotions": {"neutral": 0.5}},
                        reply={"reply": "You haven't told me about an exam yet."})
        return self.make_bot(fake), fake

    def test_question_uses_the_answer_goal(self):
        bot, fake = self.bot_with("other")
        r = bot.handle("s", "remind me what i have tuesday?")
        self.assertIn(bot.strategies["branches"]["answer"]["goal"][:40], fake.reply_systems[-1])
        self.assertTrue(r["text"].startswith("You haven't told me about an exam yet."))

    def test_question_labelled_greeting_is_still_answered(self):
        # live 2026-10-28: "what did i say my exam was?" labelled greeting -> only the bank question
        bot, fake = self.bot_with("greeting")
        r = bot.handle("s", "what did i say my exam was?")
        self.assertTrue(r["text"].startswith("You haven't told me about an exam yet."))

    def test_statement_still_uses_the_acknowledge_goal(self):
        bot, fake = self.bot_with("academic_stress")
        bot.handle("s", "networks quiz tuesday")
        self.assertIn(bot.strategies["branches"]["acknowledge"]["goal"][:40], fake.reply_systems[-1])

    def test_plain_greeting_still_has_no_extra_call(self):
        bot, fake = self.bot_with("greeting")
        bot.handle("s", "hey there")
        self.assertEqual(fake.reply_systems, [])


class TestVariedMoves(ChatTestCase):
    """IT-07: the listening move is chosen by rules; no move twice in a row; questions not repeated."""

    REFLECT_THEN_ASK = {"reply": "That sounds really draining. What would help you feel lighter right now?"}

    def run_turns(self, n, reply=None):
        fake = FakeQwen(analysis=TestListenFirst.KNOWN, reply=reply or self.REFLECT_THEN_ASK)
        bot = self.make_bot(fake)
        replies = [bot.handle("s", f"message {i}") for i in range(n)]
        return bot, fake, replies

    def test_no_move_twice_in_a_row_and_question_every_other_turn_at_most(self):
        bot, _, replies = self.run_turns(8)
        moves = [m.split("+")[0] for m in bot.sessions["s"].moves]
        self.assertFalse(any(a == b for a, b in zip(moves, moves[1:])), moves)
        asked = ["?" in r["text"] for r in replies]
        self.assertFalse(any(a and b for a, b in zip(asked, asked[1:])), asked)
        self.assertIn(False, asked)                              # some turns are reflection only

    def test_reflect_and_validate_turns_have_no_question(self):
        bot, _, replies = self.run_turns(1)
        self.assertEqual(bot.sessions["s"].moves, ["reflect"])
        self.assertEqual(replies[0]["text"], "That sounds really draining.")

    def test_each_move_has_its_own_goal_in_the_prompt(self):
        bot, fake, _ = self.run_turns(2)
        self.assertIn(bot.strategies["moves"]["reflect"]["goal"][:40], fake.reply_systems[0])
        self.assertIn(bot.strategies["moves"]["explore"]["goal"][:40], fake.reply_systems[1])
        self.assertNotIn("{'goal'", fake.reply_systems[0])       # the text itself, not the dict

    def test_a_question_already_asked_is_cut(self):
        fake = FakeQwen(analysis=TestListenFirst.KNOWN,
                        reply={"reply": "That's hard. What would help you feel a bit lighter right now?"})
        bot = self.make_bot(fake)
        s = bot.sessions.setdefault("s", __import__("chat").Session())
        s.bot_questions = ["what would help you feel lighter right now"]
        s.moves = ["reflect"]                                    # next move: explore
        r = bot.handle("s", "exams")
        self.assertEqual(r["text"], "That's hard.")

    def test_prompt_lists_questions_already_asked(self):
        bot, fake, _ = self.run_turns(3)
        self.assertIn("what would help you feel lighter right now", fake.reply_prompts[-1])

    def test_offer_wording_rotates(self):
        bot, _, replies = self.run_turns(12)
        offers = [r["text"].split("\n\n")[-1] for r in replies if "offer_calm" in ids(r)]
        self.assertGreaterEqual(len(offers), 2)
        self.assertEqual(len(set(offers)), len(offers))

    def test_question_after_feelings_are_known_is_answered_not_reflected(self):
        # live 2026-10-28: "what's on monday again?" (listen path) -> "What part of Monday feels
        # most overwhelming?" — the answer goal only covered bank-question turns
        fake = FakeQwen(analysis=TestListenFirst.KNOWN,
                        reply={"reply": "Your algorithms exam is on Monday. Anything else?"})
        bot = self.make_bot(fake)
        r = bot.handle("s", "what's on monday again?")
        self.assertEqual(r["kind"], "listen")
        self.assertIn(bot.strategies["branches"]["answer"]["goal"][:40], fake.reply_systems[-1])
        self.assertEqual(r["text"], "Your algorithms exam is on Monday.")    # nothing asked back
        self.assertEqual(bot.sessions["s"].moves, ["answer"])

    def test_exclamation_starting_with_what_is_not_a_question(self):
        bot, fake, _ = self.run_turns(0)
        bot.handle("s", "what a day")
        self.assertEqual(bot.sessions["s"].moves, ["reflect"])

    def test_a_question_gets_only_the_answer(self):
        # IT-06: "Your algorithms exam is due Monday. Is there something ... causing this?"
        fake = FakeQwen(analysis={"intent": "other", "fields": {}, "emotions": {"neutral": 0.5}},
                        reply={"reply": "Your algorithms exam is on Monday."})
        bot = self.make_bot(fake)
        r = bot.handle("s", "what's on monday again?")
        self.assertEqual(r["text"], "Your algorithms exam is on Monday.")
        self.assertEqual(bot.sessions["s"].asked, [])            # the bank question still waits


if __name__ == "__main__":
    unittest.main()
