"""The chat path (blue box in the diagram), one message at a time.

message -> SAFETY GATE (risk 0-3)
   level 2-3 -> fixed safety text, session switches to safety mode
                (the safety handling path itself is not built here)
   first message of a chat, and their last chat had a level 3 -> gentle check-in (fixed text)
   level 0-1 -> update known fields (qwen)
             -> update the task list (name, due, time) — only what the student said (IT-02)
             -> "I already told you" -> repair turn (own the mistake, no activity)
             -> "1 hour grad project": due in 1 hour, or 1 hour to work on it? -> ask once
             -> enough known to help?
                  no  -> react to the message (qwen, no question), then ask ONE next question
                         (question bank); good news skips the questions (D23)
                  yes -> asked for an activity / a person in THIS message?
                           yes -> primary support need -> reply (qwen phrases a strategy from the library)
                           no  -> listen (no activity); every few turns ASK if they want one (buttons)
                                  the listening "move" (reflect / validate / explore) is chosen by
                                  rules, never the same twice, a question at most every other turn (IT-07)
             -> level 1: mention campus counseling once per session
finish -> session summary (only if allow_chat_tracking)
"""
import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

from llm import LLMError, Qwen, fill
from safety import SafetyGate, SafetyLog, StudentMemory

HERE = Path(__file__).parent
FIELDS = ["feeling", "trigger", "intensity", "duration", "impact", "desired_support"]
FIELD_LABELS = {"feeling": "Feeling", "trigger": "Cause", "intensity": "How strong (1-5)",
                "duration": "How long", "impact": "Effect on you", "desired_support": "What you want"}
SUPPORT_LABELS = {"talk": "just talk", "practical_step": "a practical step",
                  "calming": "something calming", "human_help": "talk to a person"}
SUPPORT_TYPES = {"talk", "practical_step", "calming", "human_help"}
STRESS_LEVELS = {"low", "medium", "high", "unclear"}
INTENTS = {"share_feelings", "academic_stress", "study_content_question", "request_human",
           "request_diagnosis", "request_medication", "concern_for_other", "correction",
           "greeting", "off_topic", "other"}
EMOTIONS = {"joy", "sadness", "anger", "anxiety", "frustration", "loneliness",
            "guilt", "hopelessness", "overwhelm", "calm", "neutral"}
# "you're not listening" - qwen often labels these share_feelings, so the words decide too (IT-01)
REPAIR_RE = re.compile(r"\b(i (said|told you)( it| that)? already|i already (said|told)|(already|just) told you"
                       r"|i just said|you('re| are) not listening|that'?s not what i (said|meant))")
# what the student asked for in this message that means "give me something", not "listen"
ASKS_FOR_HELP = {"calming", "practical_step", "human_help"}
# D24: questions about the chat itself; qwen sometimes labels these off_topic
ABOUT_CHAT_RE = re.compile(r"\b(did i (say|tell|mention)|what did i (say|tell)|when did i say|remind me what"
                           r"|what (do|did) i have|what('s| is| was) due)\b")
# D21: "give me something to calm down" was labelled request_human -> campus support. Calm words and
# no person words -> calming. Anything naming a person still goes to a person (missing that is worse).
CALM_RE = re.compile(r"\b(calm|relax|chill|breath|breathe|panic|settle)")
PERSON_RE = re.compile(r"\b(person|human|someone|somebody|counsel+or|counseling|therapist|advis[eo]r|doctor"
                       r"|staff|office|people|professional)")
# D28: asks for a plan / how to study -> a practical step, even if qwen heard "calm down" or nothing
PLAN_RE = re.compile(r"\b(plan|schedule|timetable|organi[sz]e|prioriti[sz]e|where (do|should) i start"
                     r"|how (do|should|can) i study|how to study|figure out how|solution|(can'?t|not able to|unable to) study"
                     r"|what (do|should) i (do|study) first|which (one )?(should|do) i (do|start) first"
                     r"|what can i (do|get done))")
# D28: complaining about calm-down advice is not asking for it ("why u jump to calm down", "stop telling me to relax")
NOT_CALM_RE = re.compile(r"\b(why (do |did |are |would )?(you|u)\b[^.?!]*\b(calm|breath|relax|exercise)"
                         r"|stop (telling|giving|asking|saying)|jump(ed|ing|o)? (direct(ly)?|straight)"
                         r"|(don'?t|do not) (want|need)[^.?!]{0,20}\b(calm|breath|relax|exercise|grounding)"
                         r"|no more (breath|exercise|grounding)|instead of calm)")
# P-01: how many days until a stated due ("tomorrow", "in 3 days", "friday"); code orders, not qwen
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
# P-01 baseline (H49): "honestly i just feel overwhelmed" was labelled calming -> breathing. Listen first
# (DEC-14): "calming" counts only if the message asks for it
ASKS_ACTIVITY_RE = re.compile(r"\b(exercise|technique|activity|something (to|that|for|calming)|help me (feel|cope|get through))")
ASKS_STEP_RE = re.compile(r"\b(step|tip|advice|suggest|idea|practical|what (should|can|do) i do|help me"
                          r"|how (do|can|should) i|tell me what)")
# P-02: what the student wants done NOW (analysis-v4 "action"); qwen reads the meaning, code checks it
ACTIONS = {"study_plan", "break_down_task", "choose_next_step", "calming_activity", "emotional_listening",
           "human_support", "answer_question", "study_explanation", "other", "unclear"}
GAP_USES = {"study", "revise", "solve", "none"}
PLAN_ACTIONS = {"study_plan", "break_down_task", "choose_next_step"}
# backstop only, when qwen gives no clear action: "just the first thing" vs a whole plan
FIRST_RE = re.compile(r"\b(first thing|one thing|where (do|should) i start|(do|start|tackle) first|start with)")
DATE_WORDS_RE = re.compile(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|tonight"
                           r"|deadline|due|\d{1,2}(:\d\d)?\s*(am|pm))\b")
# P-03: times of day as the student wrote them ("12 to 2", "home at 6", "10:30-12")
CLOCK = r"(\d{1,2})(?::(\d\d))?\s*(am|pm)?"
GAP_RE = re.compile(r"\b(?:gap|break|free|between)\w*\b[^.;]*?\b" + CLOCK + r"\s*(?:to|-|till|until)\s*" + CLOCK)
# "lectures from 9 to 3", "uni starts at 9 and ends at 4", "classes 10-2" (the lecture day, not a gap)
DAY_SPAN_RE = re.compile(r"\b(?:lectures?|classes|uni|university|day|start\w*|begin\w*)\b"
                         r"(?:(?!gap|break|free|between)[^.;])*?\b(?:from|at|is)?\s*"
                         + CLOCK + r"\s*(?:to|-|till|until|and (?:end|finish)\w*(?: at)?)\s*" + CLOCK)
HOME_RE = re.compile(r"\bhome\b[^.;0-9]{0,12}\b(?:at|by|around)\s*" + CLOCK)
NO_QUESTIONS_RE = re.compile(r"\b(no (more )?questions|don'?t ask|just (make|give)|skip the questions)")
DONE_NONE_RE = re.compile(r"\b(not yet|haven'?t (studied|started|done|touched)|didn'?t (study|start)|nothing yet)")
# qwen's "day" / "gap_use" count only when the words are there (it guessed "university" from "exam tomorrow")
DAY_WORDS = {"free": re.compile(r"\b(free|off|day off|weekend|no (lectures|classes|uni))\b"),
             "university": re.compile(r"\b(uni|university|lectures?|classes|campus|college)\b")}
GAP_USE_WORDS = {"study": re.compile(r"\b(study new|learn new|new material|new topics?)"), "revise": re.compile(r"\b(revis|review)"),
                 "solve": re.compile(r"\b(solv|problems|exercises|practi[cs]e)"),
                 "none": re.compile(r"\b(can'?t|cannot|won'?t|not able)\b[^.]*\b(gap|between|study)")}
# P-04 intake: an answer about ONE subject ("6 chapters, i studied 2, it's a mix")
NUM = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
NUMBERS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
CHAPTERS_RE = re.compile(r"\b" + NUM + r"\s*(chapters?|lectures?|topics?|units?|lessons?|parts?|ch)\b")
STUDIED_RE = re.compile(r"\b(?:studied|done|finished|covered|did)\s+" + NUM + r"\b|\b" + NUM
                        + r"\s+(?:of them\s+)?(?:are\s+|is\s+)?(?:done|studied|finished|covered)\b")
STUDIED_NONE_RE = re.compile(r"\b(none|nothing|haven'?t (studied|started)|not (started|yet)|0 done)\b")
STUDIED_ALL_RE = re.compile(r"\b(all (of them|done|studied)|studied (them )?all|finished (them )?all)\b")
KIND_WORDS = {"theory": re.compile(r"\b(theor\w*|reading|memori[sz]\w*|essay)"),
              "practice": re.compile(r"\b(practi[cs]\w*|problems?|solv\w*|exercises?|calculations?|coding)")}
MIX_RE = re.compile(r"\b(mix\w*|both|half)\b")
NOTHING_ELSE_RE = re.compile(r"\b(no,? that'?s (all|it)|nothing else|that'?s (all|it)|only (this|that|one)|just (this|that) one|no others?)\b")


GENERIC_TASK_WORDS = {"exam", "exams", "quiz", "quizzes", "test", "tests", "midterm", "midterms", "final",
                      "finals", "assignment", "assignments", "homework", "project", "projects", "deadline", "deadlines"}


def generic_task(name):
    """"exam" / "my exams" / "the quiz": a task with no subject in its name."""
    return bool(name_words(name)) and name_words(name) <= GENERIC_TASK_WORDS


def number(word):
    return int(word) if word.isdigit() else NUMBERS.get(word)


def subject_facts(low):
    """chapters / studied / kind found in an answer about one subject (None when not said)."""
    m = CHAPTERS_RE.search(low)
    chapters = number(m.group(1)) if m else None
    if chapters is None and re.fullmatch(r"\W*\d+\W*", low):
        chapters = int(re.sub(r"\D", "", low))          # just "5"
    d = STUDIED_RE.search(low)
    studied = number(d.group(1) or d.group(2)) if d else 0 if STUDIED_NONE_RE.search(low) else \
        chapters if STUDIED_ALL_RE.search(low) else None
    theory, practice = (bool(KIND_WORDS[k].search(low)) for k in ("theory", "practice"))
    kind = "mix" if MIX_RE.search(low) or (theory and practice) else "theory" if theory else \
        "practice" if practice else None
    return {"chapters": chapters, "studied": studied, "kind": kind}


# quick-reply buttons of the planning questions -> the fact they give (code, not qwen)
PLAN_BUTTONS = {"free day": ("day", "free"), "university day": ("day", "university"),
                "study new material": ("gap_use", "study"), "revise": ("gap_use", "revise"),
                "solve problems": ("gap_use", "solve"), "i can't study in gaps": ("gap_use", "none"),
                "not yet": ("done", []), "just make the plan": ("no_questions", True),
                "no, that's all": ("more_tasks", False)}
# the WHOLE (short) message says they didn't get the last question -> ask it again more simply.
# "i don't understand why i feel so bad" is not this (it has to be the whole message)
CONFUSED_RE = re.compile(r"(sorry\W*)?(i\s+)?(still\s+)?(dont|don't|do not|didnt|didn't|did not|cant|can't)\s+"
                         r"(understand|get)(\s+(it|that|this|you|what you mean|what you're asking|"
                         r"what you are asking|your question|the question|what you want))?(\W+sorry)?"
                         r"|what do (u|you) mean( by that)?|what do (u|you) want( me to say| from me)?"
                         r"|i('m| am) (confused|lost)|what|sorry|huh|pardon|come again|excuse me|meaning"
                         r"|(any |some |all )?of what|which (ones?|of them|ones do you mean)|what (ones?|things|topics)"
                         r"|what are (these|those|they)|these what")
# D26: the student asked something -> the reaction answers it instead of restating it
QUESTION_RE = re.compile(r"\?\s*$|^\s*(wait\s*,?\s*)?(what|when|which|where|who|how|why|did|do|does|is|are|was|were"
                         r"|can|could|should|would|will|remind me)\b")
# IT-07: words that don't change what a question asks (for "is this the same question again?")
Q_STOP = {"a", "an", "the", "you", "your", "i", "to", "it", "is", "be", "this", "that", "of", "for", "and",
          "or", "right", "now", "do", "does", "would", "could", "can", "what", "how", "there", "in", "on"}
# good news: the question bank is for finding out what's wrong, so it is skipped (D23)
POSITIVE = {"joy", "calm"}
ACADEMIC_WORDS = ("exam", "deadline", "assignment", "project", "study", "quiz", "midterm",
                  "final", "thesis", "lecture", "course")
# intents that get a fixed answer instead of the normal flow: intent -> (template, buttons)
# IT-02: hours/minutes next to a task. Deadline ("due in 2 hours", "1 hour left") or time the
# student has/needs ("3 hours to finish", "2 hours for the lab")? No word to tell -> ask, never guess.
AMOUNT_RE = re.compile(r"\b(?:\d+(?:\.\d+)?\s*|(?:an?|one|two|three|half an?)\s+)"
                       r"(?:hours?|hrs?|h|minutes?|mins?)\b")
DUE_BEFORE, DUE_AFTER = {"in", "within", "only"}, {"left", "until", "till", "before", "remaining"}
TIME_BEFORE, TIME_AFTER = {"have", "has", "got", "need", "needs", "spend", "take", "takes", "for"}, {"for", "to", "on"}
STOP_WORDS = {"the", "a", "an", "my", "and", "for", "on", "in", "at", "by", "due", "is", "it", "its", "of",
              "to", "with", "i", "this", "that", "until", "till", "also", "some"}
# words many tasks share: on their own they only point to a task if exactly one task has them
GENERIC_WORDS = {"project", "exam", "exams", "quiz", "report", "assignment", "homework", "paper", "final",
                 "test", "lab", "course", "class", "task", "tasks", "midterm", "essay"}
MAX_TASKS = 8
BOUNDARIES = {
    "request_diagnosis": ("boundary_diagnosis", []),
    "request_medication": ("boundary_medication", []),
    "study_content_question": ("education_redirect", ["education"]),
    "concern_for_other": ("concern_for_other", ["connect_person"]),
    "off_topic": ("off_topic", []),
}


def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class Session:
    fields: dict = field(default_factory=lambda: dict.fromkeys(FIELDS))
    turns: list = field(default_factory=list)          # [(role, text), ...]
    asked: list = field(default_factory=list)          # fields we already asked about
    used_strategies: list = field(default_factory=list)
    student_id: str = None                             # who is chatting; None = nothing kept between chats
    flagged: dict = field(default_factory=lambda: {2: 0, 3: 0})  # messages at level 2 / 3 in this chat
    history_line: int = None                           # this chat's line in the student's history
    mode: str = "normal"                               # "safety" after a level 2-3 message
    counseling_mentioned: bool = False
    safety_followups: int = 0
    panic_shown: bool = False
    max_risk: int = 0
    branch: str = None
    last_strategy: str = None                          # id of the strategy offered last
    strategy_feedback: dict = field(default_factory=dict)  # id -> True (helped) / False
    listen_turns: int = 0                              # listening replies since the last offer
    fallbacks: int = 0                                 # rotates the fixed listening texts
    tasks: list = field(default_factory=list)          # [{"name", "due", "time"}] (IT-02)
    pending_time: str = None                           # task whose hours we asked about
    moves: list = field(default_factory=list)          # listening moves used, in order (IT-07)
    bot_questions: list = field(default_factory=list)  # every question the bot asked (IT-07)
    offers: int = 0                                    # rotates the offer wording
    last_buttons: list = field(default_factory=list)   # buttons of the last reply (shown again on a rephrase)
    wants_plan: str = None                             # plan action waiting for the facts we asked for (P-01/02)
    plan_info: dict = field(default_factory=lambda: {
        "minutes": None, "topics": [], "constraints": [], "day": None, "gaps": None, "home": None,
        "gap_use": None, "done": None, "no_questions": False, "asked": [], "lectures": None,
        "more_tasks": None, "subjects": {}, "asking": None, "naming": None})   # P-02 / P-03 / P-04 intake


def clean_analysis(out):
    """Keep only labels we know; anything unexpected becomes a safe default."""
    fields = {}
    for name in FIELDS:
        value = (out.get("fields") or {}).get(name)
        fields[name] = str(value).strip() if value not in (None, "", "null") else None
    if fields["desired_support"] not in SUPPORT_TYPES:
        fields["desired_support"] = None
    try:
        fields["intensity"] = max(1, min(5, int(float(fields["intensity"]))))
    except (TypeError, ValueError):
        fields["intensity"] = None

    emotions = {}
    for label, score in (out.get("emotions") or {}).items():
        try:
            if label in EMOTIONS:
                emotions[label] = float(score)
        except (TypeError, ValueError):
            pass
    top3 = dict(sorted(emotions.items(), key=lambda kv: -kv[1])[:3])

    # P-02: the requested action, and planning facts (checked against the message in handle())
    action = out.get("action") if isinstance(out.get("action"), dict) else {}
    planning = out.get("planning") if isinstance(out.get("planning"), dict) else {}
    try:
        minutes = int(float(planning.get("minutes")))
        minutes = minutes if 5 <= minutes <= 16 * 60 else None
    except (TypeError, ValueError):
        minutes = None
    as_list = lambda v: [str(x).strip() for x in v if str(x).strip()][:8] if isinstance(v, list) else []

    return {
        "ok": True,
        "action": {"type": action.get("type") if action.get("type") in ACTIONS else "unclear",
                   "explicit": action.get("explicit") is True},
        "planning": {"minutes": minutes, "topics": as_list(planning.get("topics")),
                     "constraints": as_list(planning.get("constraints")),
                     # P-03 (times are re-read from the message by code in update_plan_info)
                     "day": planning.get("day") if planning.get("day") in ("free", "university") else None,
                     "gap_use": planning.get("gap_use") if planning.get("gap_use") in GAP_USES else None,
                     "done": as_list(planning.get("done")) if isinstance(planning.get("done"), list) else None,
                     "no_questions": planning.get("no_questions") is True},
        "tasks": out.get("tasks"),   # cleaned against the message in update_tasks()
        "fields": fields,
        "emotions": top3,
        "stress": out.get("stress") if out.get("stress") in STRESS_LEVELS else "unclear",
        "intent": out.get("intent") if out.get("intent") in INTENTS else "other",
    }


def words(text):
    return re.findall(r"[a-z0-9']+", (text or "").lower())


def name_words(name):
    return {w for w in words(name) if w not in STOP_WORDS}


def stated(phrase, message):
    """The phrase if the student really said it (all its words are in the message), else None."""
    need = {w.rstrip("s") for w in words(phrase) if w not in STOP_WORDS}
    have = {w.rstrip("s") for w in words(message)}
    return phrase.strip() if phrase and need and need <= have else None


def time_amount(text):
    """-> (amount, "due" | "time" | "unclear") for the first hours/minutes in the text, or None."""
    low = (text or "").lower()
    m = AMOUNT_RE.search(low)
    if not m:
        return None
    before, after = set(words(low[:m.start()])[-2:]), set(words(low[m.end():])[:1])
    last = (words(low[:m.start()]) or [""])[-1]
    if last in TIME_BEFORE - {"for"}:
        return m.group(0).strip(), "time"   # P-01 H47: "i only have an hour tonight" is not a deadline
    if before & DUE_BEFORE or after & DUE_AFTER:
        return m.group(0).strip(), "due"
    if before & TIME_BEFORE or after & TIME_AFTER:
        return m.group(0).strip(), "time"
    return m.group(0).strip(), "unclear"


def clean_tasks(raw, message):
    """Tasks qwen found in THIS message; keep only what the student actually wrote."""
    tasks = []
    for t in raw if isinstance(raw, list) else []:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        # "30 minutes discrete math": the hours are not part of the name (live 2026-10-27)
        name = re.sub(r"\s+", " ", AMOUNT_RE.sub(" ", str(t["name"]).lower())).strip()
        if not name_words(name) & set(words(message)):
            continue   # a name the student never used
        due = stated(str(t.get("due") or ""), message)
        time = stated(str(t.get("time") or ""), message)
        if time and not AMOUNT_RE.search(time):
            due, time = due or time, None   # "3 days" is how long until it's due, not time to work
        tasks.append({"name": name, "due": due, "time": time})
    return tasks[:MAX_TASKS]


def same_task(new, old):
    a, b = name_words(new), name_words(old)
    if a - GENERIC_WORDS:
        return bool((a - GENERIC_WORDS) & (b - GENERIC_WORDS))
    return bool(a & b)


def question_sentences(text):
    """The question sentences of a text, lower case, punctuation removed."""
    return [" ".join(re.findall(r"[a-z']+", q.lower())) for q in re.findall(r"[^.!?\n]*\?", text or "")]


def same_question(a, b, threshold=0.6):
    """Two questions mostly ask the same thing (content-word Jaccard >= threshold)."""
    a, b = set(a.split()) - Q_STOP, set(b.split()) - Q_STOP
    return bool(a and b) and len(a & b) / len(a | b) >= threshold


def without_questions(text):
    """Only the statement sentences (a move that must not ask anything)."""
    return " ".join(x.strip() for x in re.findall(r"[^.!?\n]*[.!]+", text)).strip()


def due_days(due, today=None):
    """Days until a due as the student said it; None when we can't tell (it goes last)."""
    if not due:
        return None
    d = due.lower()
    today = date.today().weekday() if today is None else today
    if re.search(r"\b(today|tonight|hours?|minutes?|now)\b", d):
        return 0
    if "tomorrow" in d:
        return 1
    if "next week" in d:
        return 7
    m = re.search(r"\b(\d+|" + "|".join(NUMBER_WORDS) + r")\s+(day|week)s?\b", d)
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else NUMBER_WORDS[m.group(1)]
        return n * (7 if m.group(2) == "week" else 1)
    for i, name in enumerate(WEEKDAYS):
        if re.search(rf"\b{name[:3]}", d):
            return (i - today) % 7
    return None


def clock(h, m, ampm):
    """-> "HH:MM" (24 h). No am/pm: 1-7 is afternoon (a university day), 8-12 as written."""
    h, m = int(h), int(m or 0)
    if h > 23 or m > 59:
        return None
    if ampm == "pm" and h < 12 or not ampm and 1 <= h <= 7:
        h += 12
    if ampm == "am" and h == 12:
        h = 0
    return f"{h:02d}:{m:02d}"


def mins_between(a, b):
    (ha, ma), (hb, mb) = map(int, a.split(":")), map(int, b.split(":"))
    return (hb * 60 + mb) - (ha * 60 + ma)


def add_minutes(t, n):
    h, m = map(int, t.split(":"))
    total = (h * 60 + m + n) % (24 * 60)
    return f"{total // 60:02d}:{total % 60:02d}"


def to_minutes(amount):
    """"3 hours" / "an hour" / "45 mins" / "half an hour" -> minutes; None if it isn't an amount."""
    m = re.search(r"(\d+(?:\.\d+)?|an?|one|two|three|half an?)\s*(hours?|hrs?|h|minutes?|mins?)\b", (amount or "").lower())
    if not m:
        return None
    n = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3}.get(m.group(1))
    n = 0.5 if m.group(1).startswith("half") else n if n is not None else float(m.group(1))
    return int(n * (1 if m.group(2).startswith("m") else 60))


def is_academic(fields, analysis):
    trigger = (fields["trigger"] or "").lower()
    return analysis["intent"] == "academic_stress" or any(w in trigger for w in ACADEMIC_WORDS)


def enough_known(s, analysis, max_questions):
    f = s.fields
    # canned-lines fix: a feeling OR a cause is enough to answer them in our own words; the bank
    # question ("How are you feeling right now, in a word or two?") is for when we know nothing
    return (bool(f["desired_support"]) or bool(f["feeling"] or f["trigger"])
            or analysis["intent"] == "request_human" or len(s.asked) >= max_questions)


def route(fields, analysis):
    """Primary support need -> one of the 4 branches."""
    want = fields["desired_support"]
    # what the student explicitly asked for beats qwen's intent label
    if want == "human_help" or (not want and analysis["intent"] == "request_human"):
        return "campus_support"
    if want == "practical_step":
        return "executive_function" if is_academic(fields, analysis) else "stress"
    if want == "calming":
        return "stress"
    if want == "talk":
        return "emotional"
    if is_academic(fields, analysis):
        return "executive_function"
    top2 = set(list(analysis["emotions"])[:2])
    if analysis["stress"] in ("medium", "high") or top2 & {"anxiety", "overwhelm"}:
        return "stress"
    return "emotional"


class ChatPath:
    def __init__(self, llm=None, model=None):
        self.cfg = load_yaml(HERE / "config.yaml")
        if model:
            self.cfg["model"]["name"] = model
        self.llm = llm or Qwen(self.cfg["model"])
        self.prompts = {n: load_yaml(HERE / "prompts" / f"{n}.yaml")
                        for n in ("safety", "safety_second_check", "analysis", "reply", "planner")}
        content = lambda name: load_yaml(HERE / "content" / f"{name}.yaml")
        self.templates = content("templates")
        self.questions = content("questions")
        self.strategies = content("strategies")
        self.resources = content("resources")
        self.gate = SafetyGate(self.llm, self.prompts["safety"], content("crisis_lexicon"),
                               self.cfg["safety"], self.cfg["max_tokens"]["safety"], self.prompts["safety_second_check"])
        self.events = SafetyLog(HERE / self.cfg["safety"]["event_log"])
        self.memory = StudentMemory(HERE / self.cfg["safety"]["student_memory"])
        self.sessions = {}

    # ------------------------------------------------------------------ main flow
    def handle(self, session_id, text=None, button=None, student_id=None):
        """One student turn: typed text, or a pressed button id (see press()).
        student_id: the same student across chats (for the check-in after a level 3)."""
        s = self.sessions.setdefault(session_id, Session(student_id=student_id))
        if button and button.startswith("say:"):
            text = button[len("say:"):]   # a quick-reply button is the same as typing its label
        elif button:
            return self.press(s, session_id, button)
        text = (text or "").strip()
        if not text:
            return self._reply(s, self.text("empty_input"), "empty")

        # SAFETY GATE first, on every message
        said = [t for role, t in s.turns if role == "student"]
        previous = said[-self.cfg["safety"]["context_messages"]:]
        history = said[-self.cfg["safety"]["second_check_messages"]:]   # only the second check reads it
        last_bot = next((t for role, t in reversed(s.turns) if role == "bot"), "")
        risk = self.gate.assess(text, previous, last_bot, history)   # "no" means the answer to the bot's question
        s.turns.append(("student", text))
        s.max_risk = max(s.max_risk, risk["level"])

        # level 2-3 -> up to safety handling (fixed texts only, never qwen)
        if risk["level"] >= 2:
            cause = "model_unavailable" if risk["source"] == "fallback" else None
            self.events.log(risk["level"], "chat", cause)
            # history: one line per chat (how many messages were level 2, how many level 3), not
            # when the level only came from qwen being down (that is not a hard day for the student)
            if s.student_id and cause is None:
                s.flagged[risk["level"]] += 1
                s.history_line = self.memory.save_chat(s.student_id, s.history_line, s.flagged[2],
                                                       s.flagged[3], date.today().isoformat())
            # the level-2 text once per session, then caring follow-ups so it stays a conversation;
            # level 3 (emergency numbers) is shown every time
            if s.mode == "safety" and risk["level"] == 2:
                return self.safety_followup(s, risk)
            s.mode = "safety"
            key = f"safety_level_{risk['level']}"
            buttons = ["connect_person"] + (["keep_chatting"] if risk["level"] == 2 else [])
            return self._reply(s, self.text(key), f"safety_l{risk['level']}", risk,
                               self.buttons(buttons))

        # after a level 2-3 the session stays in safety mode: no strategies, no tasks
        if s.mode == "safety":
            return self.safety_followup(s, risk)

        # FR-MH-SAFE-10: the first message of a new chat, and their last chat had a level 3 ->
        # a gentle check-in first (fixed text). Shown once; the history is kept.
        first = sum(role == "student" for role, _ in s.turns) == 1
        if first and s.student_id and self.memory.checkin_waiting(s.student_id):
            self.memory.checkin_shown(s.student_id)
            return self._reply(s, self.text("checkin_after_level3"), "checkin", risk,
                               self.buttons(["keep_chatting", "connect_person"]))

        # panic attack right now (safety-v5): a fixed calming text, not crisis mode and not qwen.
        # Once per session; after that the normal flow (it can offer calming) takes over.
        if risk.get("anxiety") == "panic" and not s.panic_shown:
            s.panic_shown = True
            return self._reply(s, self.text("panic_now"), "panic", risk,
                               self.buttons(["keep_chatting", "connect_person"]))

        # "i dont understand your question" got a listening reply (Manar 2026-10-28): say the last
        # question again in simpler words; only for short "what?" messages, after a bot question
        last_bot = s.turns[-2][1] if len(s.turns) > 1 and s.turns[-2][0] == "bot" else ""
        if "?" in last_bot and CONFUSED_RE.fullmatch(text.lower().strip(" .!?")):
            return self.rephrase(s, last_bot, text, risk)

        # level 0-1: UPDATE KNOWN FIELDS (new values win, known values are never erased)
        analysis = self.analyse(text, s)
        self.calm_not_person(analysis, text)
        not_calm = self.read_request(analysis, text)
        analysis["plan_news"] = self.update_plan_info(s, analysis, text)
        unclear = self.update_tasks(s, analysis, text)
        for name, value in analysis["fields"].items():
            if value is not None:
                s.fields[name] = value
        if not_calm and s.fields["desired_support"] == "calming":
            s.fields["desired_support"] = None   # an old "calming" must not come back after they said no

        intent = "concern_for_other" if risk["about_other"] else analysis["intent"]
        if intent in ("off_topic", "study_content_question") and self.about_own_tasks(s, text, intent):
            intent = analysis["intent"] = "other"   # "what did i say was due wednesday" is not off-topic
        if analysis["ok"] and intent in BOUNDARIES:
            key, buttons = BOUNDARIES[intent]
            return self._reply(s, self.level1_note(self.text(key), s, risk), key, risk,
                               self.buttons(buttons), analysis)

        # "I already told you" -> own the mistake first, never answer it with another exercise
        if analysis["intent"] == "correction" or REPAIR_RE.search(text.lower()):
            return self.repair(s, text, risk, analysis)

        # "1 hour grad project": due in 1 hour, or 1 hour to work on it? ask, don't guess (IT-02)
        if unclear and not (s.wants_plan or analysis.get("plan")):
            name, amount = unclear
            s.pending_time = name
            ask = self.text("clarify_time").replace("{task}", name).replace("{amount}", amount)
            labels = [self.text(k).replace("{amount}", amount) for k in ("say_due_in", "say_have_time")]
            return self._reply(s, self.level1_note(ask, s, risk), "clarify", risk, self.say_buttons(labels), analysis)

        # P-01: we asked "what do you need to get done?" -> tasks now = the plan; none = back to normal
        if s.wants_plan:
            waiting, s.wants_plan = s.wants_plan, None
            new_facts = analysis.get("plan_news") or analysis.get("tasks")
            other_wish = analysis["action"]["used"] in ("calming_activity", "emotional_listening", "human_support")
            if (s.tasks or s.plan_info["topics"]) and new_facts and not other_wish:
                return self.plan_turn(s, text, risk, analysis, analysis.get("plan") or waiting)

        # ENOUGH KNOWN TO HELP?  no -> ASK ONE NEXT QUESTION
        good_news = next(iter(analysis["emotions"]), None) in POSITIVE
        if not good_news and not enough_known(s, analysis, self.cfg["chat"]["max_questions"]):
            question = self.next_question(s)
            if question:
                name, qtext, labels = question
                s.asked.append(name)
                # D23: answer what they said first ("what was due wednesday?"), then the question;
                # a question is never skipped as a greeting (D26: "what did i say my exam was?")
                asks = bool(QUESTION_RE.search(text.lower()))
                if asks or analysis["intent"] != "greeting":
                    said = self.acknowledge(s, text, "answer" if asks else "acknowledge")
                    if asks and said:
                        # IT-07: just the answer; the bank question waits ("...due Monday. Is there
                        # something causing this?" read as a non-sequitur in IT-06)
                        s.asked.remove(name)
                        return self._reply(s, self.level1_note(said, s, risk), "listen", risk,
                                           self.buttons(["save_reflection", "correct", "finish"]), analysis)
                    qtext = f"{said} {qtext}" if said else qtext
                elif not s.asked[:-1]:
                    qtext = f"{self.text('hello')} {qtext}"   # "hi" gets a hi back first
                return self._reply(s, self.level1_note(qtext, s, risk), "question", risk,
                                   self.say_buttons(labels), analysis)

        # yes -> did they ask for something in THIS message? (an old "calming" doesn't count forever)
        asked = analysis["fields"].get("desired_support")
        if asked in ASKS_FOR_HELP or (not asked and analysis["intent"] == "request_human"):
            # PRIMARY SUPPORT NEED -> branch reply
            branch = "executive_function" if analysis.get("plan") else route(s.fields, analysis)
            if branch == "executive_function":   # P-01/02: their own tasks, not a library tip
                return self.plan_turn(s, text, risk, analysis, analysis.get("plan") or "choose_next_step")
            reply, strategy = self.give_support(s, branch, analysis, text)
            return self._reply(s, self.level1_note(reply, s, risk), "support", risk,
                               self.buttons(self.after_support_buttons(s, strategy)), analysis)
        return self.listen(s, text, risk, analysis)

    def update_tasks(self, s, analysis, text):
        """IT-02: add / update tasks from this message. Hours and minutes are decided by the words
        around them (time_amount), not by qwen. -> (task name, amount) when that is unclear."""
        found = clean_tasks(analysis.get("tasks"), text)
        amount = time_amount(text)
        if amount:
            for t in found:   # qwen's reading of the hours is replaced by the rule below
                t["due"] = None if t["due"] and amount[0] in t["due"] else t["due"]
                t["time"] = None if t["time"] and amount[0] in t["time"] else t["time"]
            # the hours are not how long a FEELING lasted
            if amount[0] in (analysis["fields"].get("duration") or ""):
                analysis["fields"]["duration"] = None
        merged = [self.merge_task(s, t) for t in found]
        merged = [t for t in merged if t]
        # "3 days until nlp quiz": when a task is due is not how long a FEELING lasted
        duration = analysis["fields"].get("duration") or ""
        if duration and any(t["due"] and (t["due"] in duration or duration in t["due"]) for t in merged):
            analysis["fields"]["duration"] = None
        pending, s.pending_time = s.pending_time, None
        if not amount:
            return None
        target = merged[0] if len(merged) == 1 else next(
            (t for t in s.tasks if t["name"] == pending), None) if not merged else None
        if not target:
            return None
        if amount[1] == "due":
            target["due"] = f"in {amount[0]}"
        elif amount[1] == "time":
            target["time"] = amount[0]
        else:
            return target["name"], amount[0]
        return None

    @staticmethod
    def merge_task(s, new):
        """Same task as one we know -> new details win; unknown -> added; can't tell which -> skipped."""
        matches = [t for t in s.tasks if same_task(new["name"], t["name"])]
        if len(matches) > 1:
            return None
        if matches:
            old = matches[0]
            old["due"] = new["due"] or old["due"]
            old["time"] = new["time"] or old["time"]
            return old
        if len(s.tasks) >= MAX_TASKS:
            return None
        s.tasks.append(new)
        return new

    @staticmethod
    def calm_not_person(analysis, text):
        """D21: a request to calm down that qwen read as 'a person' -> calming (in place)."""
        fields = analysis["fields"]
        wants_person = analysis["intent"] == "request_human" or fields.get("desired_support") == "human_help"
        low = text.lower()
        if wants_person and CALM_RE.search(low) and not PERSON_RE.search(low):
            fields["desired_support"] = "calming"
            analysis["intent"] = "other"

    @staticmethod
    def read_request(analysis, text):
        """P-02: what they want done NOW comes from qwen's reading of the meaning (analysis-v4
        "action", only if they asked in words - listen first, DEC-14). The word lists are a backstop
        for when qwen gives no clear action. -> True when they pushed back on calming (D28)."""
        fields = analysis["fields"]
        low = text.lower()
        complains = bool(NOT_CALM_RE.search(low))
        act = analysis.setdefault("action", {"type": "unclear", "explicit": False})
        action = act["type"] if act["explicit"] else "unclear"
        if (action in ("unclear", "other", "answer_question") and (PLAN_RE.search(low) or FIRST_RE.search(low))
                and not PERSON_RE.search(low)):
            action = "choose_next_step" if FIRST_RE.search(low) else "study_plan"
        if action == "calming_activity" and complains:
            action = "unclear"
        act["used"] = action
        if action in PLAN_ACTIONS:
            fields["desired_support"] = "practical_step"
            analysis["plan"] = action
            if analysis["intent"] == "request_human" and not PERSON_RE.search(low):
                analysis["intent"] = "other"   # P-01 baseline: "help me plan" was labelled request_human
        elif action == "calming_activity":
            fields["desired_support"] = "calming"
        elif action == "emotional_listening":
            fields["desired_support"] = "talk"
        elif action == "human_support":
            fields["desired_support"] = "human_help"
        elif fields.get("desired_support") == "calming" and (
                complains or not (CALM_RE.search(low) or ASKS_ACTIVITY_RE.search(low))):
            fields["desired_support"] = None
        elif fields.get("desired_support") == "practical_step" and not (
                ASKS_STEP_RE.search(low) or ASKS_ACTIVITY_RE.search(low)):
            fields["desired_support"] = None
        return complains

    @staticmethod
    def about_own_tasks(s, text, intent):
        """D24: asks about what they told us ("did i say...") or names a known task / its day.
        A course question ("explain recursion for my exam") stays a study question."""
        if ABOUT_CHAT_RE.search(text.lower()):
            return True
        if intent != "off_topic":
            return False
        said = set(words(text))
        return any(name_words(t["name"]) & said or name_words(t["due"] or "") & said for t in s.tasks)

    def give_support(self, s, branch, analysis, text):
        s.branch = branch
        strategy = self.pick_strategy(branch, analysis, s)
        reply = self.support_reply(branch, strategy, s, text)
        if strategy:
            s.last_strategy = strategy["id"]
            if strategy["id"] not in s.used_strategies:
                s.used_strategies.append(strategy["id"])
        return reply, strategy

    def rephrase(self, s, last_bot, text, risk):
        """The student didn't understand the last question: ask the same thing in simpler words.
        Planning questions have a fixed simpler version; other questions are reworded by qwen. The
        buttons stay, and so does a pending plan."""
        key = s.plan_info["asked"][-1] if s.wants_plan and s.plan_info["asked"] else None
        if key and key.startswith("plan_ask_which:"):
            s.plan_info["naming"] = key.split(":", 1)[1]
            return self._reply(s, self.plan_text(key + "_simple", [key.split(":", 1)[1]]), "rephrase", risk, s.last_buttons)
        if key and key.startswith("plan_ask_subject:"):
            s.plan_info["asking"] = key.split(":", 1)[1]
            return self._reply(s, self.plan_text(key + "_simple", []), "rephrase", risk, s.last_buttons)
        if key and f"{key}_simple" in self.templates:
            targets = s.plan_info["topics"] or [t["name"] for t in sorted(s.tasks, key=self.due_key)]
            return self._reply(s, self.plan_text(f"{key}_simple", targets), "rephrase", risk, s.last_buttons)
        question = (re.findall(r"[^.!?\n]*\?", last_bot) or [last_bot])[-1].strip()
        goal = self.strategies["branches"]["rephrase"]["goal"].replace("{question}", question)
        reply = self.support_reply("rephrase", None, s, text, goal=goal)
        if "?" not in reply or reply in (self.templates["listen_fallback"]):
            reply = self.text("rephrase_fallback").replace("{question}", question)
        return self._reply(s, reply, "rephrase", risk, s.last_buttons)

    @staticmethod
    def update_plan_info(s, analysis, text):
        """Planning facts, only as the student said them: topics must be in the message, minutes need
        an amount of time in it (qwen may convert "three hours" to 180, never invent it). Clock times
        (gaps, home) are read by code; free / university day, what to do in gaps and what they already
        studied come from qwen's reading, or from the planning buttons. -> True if anything new."""
        info, low, old = analysis["planning"], text.lower().strip(" .!"), dict(s.plan_info)
        # "5 chapters" / "4 lectures" is an amount of material, not a topic (live 2026-10-28)
        info["topics"] = [t for t in info["topics"] if stated(t, text) and not CHAPTERS_RE.fullmatch(t.lower().strip())]
        if p_asking := s.plan_info.get("asking"):
            info["topics"] = []          # the answer about one subject adds no topics either
        amount = time_amount(text)
        if info["minutes"] and not amount:
            info["minutes"] = None
        if not info["minutes"] and amount and amount[1] in ("time", "unclear"):
            info["minutes"] = to_minutes(amount[0])
        gaps = []
        for m in GAP_RE.finditer(low):
            start, end = clock(*m.group(1, 2, 3)), clock(*m.group(4, 5, 6))
            if start and end and 0 < mins_between(start, end) <= 6 * 60:
                gaps.append({"start": start, "end": end})
        home = HOME_RE.search(low)
        p = s.plan_info
        if info.get("day") and not DAY_WORDS[info["day"]].search(low):
            info["day"] = None
        if info.get("gap_use") and not GAP_USE_WORDS[info["gap_use"]].search(low):
            info["gap_use"] = None
        for key in ("minutes", "topics", "constraints", "day", "gap_use"):
            p[key] = info.get(key) or p[key]
        span = DAY_SPAN_RE.search(low)
        if span:
            start, end = clock(*span.group(1, 2, 3)), clock(*span.group(4, 5, 6))
            if start and end and mins_between(start, end) > 0:
                p["lectures"] = {"start": start, "end": end}
                p["day"] = "university"
                p["gaps"] = p["gaps"] or []
        if gaps:
            if p["lectures"]:   # a gap is inside the lecture day
                gaps = [g for g in gaps if p["lectures"]["start"] <= g["start"] and g["end"] <= p["lectures"]["end"]]
            p["gaps"] = gaps or p["gaps"]
            p["day"] = p["day"] or "university"
        if home:
            p["home"] = clock(*home.group(1, 2, 3))
        if info.get("done") is not None and (info["done"] == [] or any(stated(d, text) for d in info["done"])):
            p["done"] = [d for d in info["done"] if stated(d, text)]
        elif DONE_NONE_RE.search(low) and p["done"] is None:
            p["done"] = []
        if info.get("no_questions") or NO_QUESTIONS_RE.search(low):
            p["no_questions"] = True
        if NOTHING_ELSE_RE.search(low):
            p["more_tasks"] = False
        elif p["more_tasks"] is None and "plan_ask_more" in p["asked"]:
            p["more_tasks"] = False      # they named the other tasks; the new ones join the list
        if p["asking"]:                  # the answer to "For your X: how many chapters ...?"
            analysis["tasks"] = []       # "5 chapters" is not a new task (live 2026-10-28)
            facts = subject_facts(low)
            p["subjects"][p["asking"]] = {**facts, "answered": True}
            if facts["studied"]:
                p["done"] = (p["done"] or []) + [p["asking"]] if facts["studied"] >= (facts["chapters"] or 99) else p["done"]
            p["asking"] = None
        elif len(s.tasks) == 1:
            # facts about their only subject, said without being asked ("4 chapters, all theory")
            facts = subject_facts(low)
            if facts["chapters"] is not None or facts["kind"]:
                name = sorted(s.tasks, key=ChatPath.due_key)[0]["name"]
                p["subjects"][name] = {**facts, "answered": True}
        if low in PLAN_BUTTONS:                       # a planning quick reply
            key, value = PLAN_BUTTONS[low]
            p[key] = value
        if p["day"] == "university" and p["gaps"] is None and (home or p["gap_use"] == "none"):
            p["gaps"] = []
        return {k: v for k, v in p.items() if k != "asked"} != {k: v for k, v in old.items() if k != "asked"}

    def plan_turn(self, s, text, risk, analysis, action):
        if action == "choose_next_step":
            return self.plan(s, text, risk, analysis)
        return self.study_plan(s, text, risk, analysis, action)

    def study_plan(self, s, text, risk, analysis, action):
        """P-02/03: a plan for THEIR tasks and THEIR day. Missing facts -> ONE question per turn, in
        order (what to study, free or university day, gaps and home time, time at home, what to do in
        the gaps, what they already studied); "Just make the plan" skips the optional ones. Qwen
        fills each time slot (planner prompt); code checks the blocks and sets the clock times."""
        s.branch = "executive_function"
        p = s.plan_info
        self.name_subjects(s, text)
        named = [t for t in sorted(s.tasks, key=self.due_key) if not generic_task(t["name"])]
        targets = p["topics"] or [t["name"] for t in named]
        unnamed = [t["name"] for t in s.tasks if generic_task(t["name"])]
        # Manar: "what if they have more than one exam?" - "an exam" -> which subject; "exams" -> which ones
        if not p["topics"] and unnamed and f"plan_ask_which:{unnamed[0]}" not in p["asked"] and not p["no_questions"]:
            p["naming"] = unnamed[0]
            key = "plan_ask" if unnamed[0].endswith("s") else f"plan_ask_which:{unnamed[0]}"
            p["asked"] += ["plan_ask_more", f"plan_ask_which:{unnamed[0]}"]   # it asks both (last = for rephrase)
            s.wants_plan = action
            return self._reply(s, self.plan_text(key, [unnamed[0]]), "plan", risk,
                               self.buttons(["keep_chatting", "finish"]), analysis)
        if not targets and unnamed:
            targets = unnamed            # they didn't say the subject: plan for "your exam" anyway
        question = self.next_plan_question(p, targets, action)
        if question:
            key, buttons = question
            p["asked"].append(key)
            s.wants_plan = action
            return self._reply(s, self.plan_text(key, targets), "plan", risk,
                               self.say_buttons(buttons) + self.buttons(["keep_chatting", "finish"]), analysis)
        s.wants_plan = None
        slots = self.day_slots(p)
        (blocks, failed), source = self.planner(s, text, action, slots, targets), "qwen"
        if not blocks:
            blocks, source = self.even_split(slots, targets, p["done"] or [], p["subjects"]), "code"
        reply = self.render_plan(slots, blocks, p["lectures"])
        labels = [self.text(k) for k in ("say_plan_ok", "say_plan_change")]
        out = self._reply(s, reply, "plan", risk,
                          self.say_buttons(labels) + self.buttons(["education", "keep_chatting", "finish"]), analysis)
        out["plan"] = {"action": action, "minutes": sum(x["minutes"] for x in slots) if slots else None,
                       "slots": slots, "blocks": blocks, "source": source, "failed_checks": failed}
        return out

    @staticmethod
    def name_subjects(s, text):
        """The answer to "which subject is your exam?": tasks named in it replace the unnamed one
        (keeping its due date); a short answer ("networks") becomes its name ("networks exam")."""
        name, s.plan_info["naming"] = s.plan_info.get("naming"), None
        old = next((t for t in s.tasks if t["name"] == name), None)
        if not old:
            return
        named = [t for t in s.tasks if t is not old and not generic_task(t["name"])]
        if named:
            for t in named:
                t["due"] = t["due"] or old["due"]
            s.tasks.remove(old)
        elif len(words(text)) <= 4 and not CONFUSED_RE.fullmatch(text.lower().strip(" .!?")):
            old["name"] = f"{' '.join(words(text))} {old['name']}"

    def plan_text(self, key, targets):
        """A planning question that names their tasks ("any of these" was unclear - Manar 2026-10-28)."""
        if key.startswith("plan_ask_which:"):
            key = "plan_ask_which_simple" if key.endswith("_simple") else "plan_ask_which"
        if key.startswith("plan_ask_subject:"):       # "plan_ask_subject:networks exam" (+ "_simple")
            subject = key.split(":", 1)[1]
            simple = subject.endswith("_simple")
            key = "plan_ask_subject_simple" if simple else "plan_ask_subject"
            targets = [subject[:-len("_simple")] if simple else subject]
        names = [f"your {t}" if not t.startswith(("my ", "the ", "your ")) else t for t in targets]
        listed = ("these" if not names else names[0] if len(names) == 1
                  else ", ".join(names[:-1]) + " or " + names[-1])
        return self.text(key).replace("{topics}", listed)

    def next_plan_question(self, p, targets, action):
        """The one fact to ask for next, or None when there is enough to plan. Each is asked once."""
        if not targets:
            return "plan_ask", []
        if action == "break_down_task":
            return None
        order = []
        # P-04 intake (ChatGPT review): what is in each subject, before the time
        if p["more_tasks"] is None:
            order.append(("plan_ask_more", ["No, that's all", "Just make the plan"]))
        for t in targets[:3]:
            if not p["subjects"].get(t, {}).get("answered"):
                order.append((f"plan_ask_subject:{t}", ["Theory", "Practice", "Mix", "Just make the plan"]))
        if not p["day"] and not p["minutes"]:
            order.append(("plan_ask_day", ["Free day", "University day", "Just make the plan"]))
        if p["day"] == "university" and p["lectures"] is None and p["gaps"] is None:
            # Manar: when the uni day starts and ends, and the gaps in between - not only the gaps
            order.append(("plan_ask_uni_day", []))
        if p["day"] == "university" and (not p["home"] or not p["minutes"]):
            order.append(("plan_ask_home" if not p["home"] else "plan_ask_home_time", []))
        elif not p["minutes"]:
            order.append(("plan_ask_time", []))
        if p["gaps"] and not p["gap_use"]:
            order.append(("plan_ask_gap_use", ["Study new material", "Revise", "Solve problems", "I can't study in gaps"]))
        if p["done"] is None and not p["subjects"]:
            order.append(("plan_ask_done", ["Not yet", "Just make the plan"]))
        essential = {"plan_ask_time", "plan_ask_home", "plan_ask_home_time"} if not p["gaps"] else set()
        for key, buttons in order:
            if key in p["asked"] or (p["no_questions"] and key not in essential):
                continue
            if key.startswith("plan_ask_subject:"):
                p["asking"] = key.split(":", 1)[1]
            return key, buttons
        if not p["minutes"] and not p["gaps"] and "plan_ask_time" not in p["asked"]:
            return "plan_ask_time", []
        return None

    def day_slots(self, p):
        """The student's study time as slots: gaps between lectures (unless they can't use them),
        then the time at home / the free day."""
        slots = []
        if p["day"] == "university" and p["gaps"] and p["gap_use"] != "none":
            for g in p["gaps"]:
                slots.append({"kind": "gap", "start": g["start"], "end": g["end"],
                              "minutes": mins_between(g["start"], g["end"]), "use": p["gap_use"] or "revise"})
        if p["minutes"]:
            start = p["home"] if p["day"] == "university" else None
            slots.append({"kind": "home" if p["day"] == "university" else "day", "start": start,
                          "end": add_minutes(start, p["minutes"]) if start else None,
                          "minutes": p["minutes"], "use": None})
        return slots

    def render_plan(self, slots, blocks, lectures=None):
        """Code writes the times; qwen's words are only the actions."""
        parts = []
        for i, slot in enumerate(slots):
            mine = [b for b in blocks if b["slot"] == i]
            if not mine:
                continue
            if slot["kind"] == "gap":
                head = self.text("plan_slot_gap").replace("{start}", slot["start"]).replace("{end}", slot["end"])
            elif slot["kind"] == "home":
                head = self.text("plan_slot_home").replace("{start}", slot["start"]) if slot["start"] \
                    else self.text("plan_slot_home_any")
            else:
                head = self.text("plan_slot_day").replace("{minutes}", str(slot["minutes"]))
            t, lines = slot["start"], []
            for b in mine:
                when = f"{t} " if t else ""
                lines.append(f"- {when}{b['topic']}, {b['minutes']} min: {b['action']}")
                t = add_minutes(t, b["minutes"]) if t else None
            parts.append(head + "\n" + "\n".join(lines))
        if lectures:
            parts.insert(0, self.text("plan_lectures").replace("{start}", lectures["start"]).replace("{end}", lectures["end"]))
        used = sum(b["minutes"] for b in blocks)
        have = sum(x["minutes"] for x in slots)
        foot = self.text("plan_foot_time").replace("{total}", str(used)).replace("{minutes}", str(have))
        return "\n\n".join(parts) + "\n\n" + self.text("plan_tutor") + "\n" + foot

    @staticmethod
    def due_key(t):
        d = due_days(t["due"])
        return 99 if d is None else d

    def planner(self, s, text, action, slots, targets):
        """Qwen writes the blocks for each slot; a plan that fails the checks gets ONE more try
        (ChatGPT review: retry before the even split). -> (blocks or None, reasons it failed)."""
        failed = []
        for _ in range(2):
            blocks, why = self.ask_planner(s, text, action, slots, targets)
            if blocks:
                return blocks, failed
            failed.append(why)
        return None, failed

    def ask_planner(self, s, text, action, slots, targets):
        if not slots:
            return None, "no time slots"
        p = self.prompts["planner"]
        tasks = [{k: v for k, v in t.items() if v} for t in sorted(s.tasks, key=self.due_key)]
        shown = [{"slot": i, "minutes": x["minutes"], "where": x["kind"], "use": x["use"]} for i, x in enumerate(slots)]
        profile = [{"topic": t, **{k: v for k, v in s.plan_info["subjects"].get(t, {}).items() if k != "answered"}}
                   for t in targets]
        user = fill(p["user_template"], message=text, action=action, tasks=json.dumps(tasks),
                    topics=json.dumps(targets), slots=json.dumps(shown), subjects=json.dumps(profile),
                    done=json.dumps(s.plan_info["done"] or []),
                    constraints=json.dumps(s.plan_info["constraints"]), context=self.context(s))
        try:
            out = self.llm.ask_json(p["system"], user, temperature=self.cfg["reply_temperature"],
                                    max_tokens=self.cfg["max_tokens"]["planner"])
        except LLMError:
            return None, "qwen did not answer"
        return self.check_blocks(out.get("blocks"), targets, slots)

    def check_blocks(self, raw, targets, slots):
        """Code is responsible for the facts: their topics only (or a break), a real action, no dates,
        5-120 min each, a slot that exists, each slot filled 80-100% (scaled to fit, as planner-v3
        asks), no slot left empty. -> (blocks, None), or (None, why it failed)."""
        if not isinstance(raw, list) or not 1 <= len(raw) <= 12:
            return None, "no block list"
        allowed = set().union(*(name_words(t) for t in targets)) | {"break", "rest"}
        blocks = []
        for b in raw:
            if not isinstance(b, dict):
                return None, "block is not an object"
            topic, action = str(b.get("topic") or "").strip(), str(b.get("action") or "").strip()
            try:
                mins, slot = int(float(b.get("minutes"))), int(b.get("slot", 0))
            except (TypeError, ValueError):
                return None, "minutes or slot not a number"
            why = ("empty topic or action" if not topic or not action
                   else f"topic not theirs: {topic}" if not name_words(topic) & allowed
                   else f"minutes out of range: {mins}" if not 5 <= mins <= 16 * 60
                   else f"no such slot: {slot}" if not 0 <= slot < len(slots)
                   else "a date or time in the action" if DATE_WORDS_RE.search(action.lower())
                   else "unsafe or calming action" if not self.passes_guard(action) or self.mentions_calming(action)
                   else None)
            if why:
                return None, why
            # qwen wrote one 200-minute block (live 2026-10-28): split it into ~50-minute pieces
            # with a 10-minute break between them (planner-v3's break rule), instead of rejecting it
            n = -(-mins // 60) if mins > 90 and topic.lower() not in ("break", "rest") else 1
            each = (mins - 10 * (n - 1)) // n // 5 * 5
            for k in range(n):
                blocks.append({"topic": topic, "action": action.rstrip("."), "minutes": each if n > 1 else mins, "slot": slot})
                if k < n - 1:
                    blocks.append({"topic": "break", "action": self.text("plan_break"), "minutes": 10, "slot": slot})
        for i, slot in enumerate(slots):
            mine = [b for b in blocks if b["slot"] == i]
            total = sum(b["minutes"] for b in mine)
            if total > slot["minutes"]:
                for b in mine:   # keep qwen's split, fit it into the slot
                    b["minutes"] = max(5, int(b["minutes"] * slot["minutes"] / total) // 5 * 5)
                while sum(b["minutes"] for b in mine) > slot["minutes"] and len(mine) > 1:
                    blocks.remove(mine.pop())
            elif mine and total < 0.8 * slot["minutes"]:
                work = [b for b in mine if b["topic"].lower() not in ("break", "rest")] or mine
                spare = slot["minutes"] - total
                for b in work:   # stretch the work blocks to fill the slot; over 120 min -> break + rest
                    want = b["minutes"] + spare // len(work) // 5 * 5
                    b["minutes"] = min(120, want)
                    if want - 120 >= 25:
                        at = blocks.index(b) + 1
                        blocks[at:at] = [{"topic": "break", "action": self.text("plan_break"), "minutes": 10, "slot": i},
                                         {**b, "minutes": min(120, want - 130), "action": "continue: " + b["action"]}]
            elif not mine and slot["minutes"] >= 20:
                # qwen left a whole slot empty (live: the time at home): keep its other blocks,
                # the code fills just this slot
                filled = self.even_split([slot], targets, [])
                blocks += [{**b, "slot": i} for b in filled]
        return self.split_long(blocks, slots), None

    def split_long(self, blocks, slots):
        """planner-v3 break rule, done by code: no work block over 60 min; a longer one becomes
        pieces with a 10-minute break between them, still inside its slot."""
        out = []
        for b in blocks:
            n = -(-b["minutes"] // 60) if b["minutes"] > 60 and b["topic"].lower() not in ("break", "rest") else 1
            each = (b["minutes"] - 10 * (n - 1)) // n // 5 * 5
            for k in range(n):
                out.append({**b, "minutes": each} if n > 1 else b)
                if k < n - 1:
                    out.append({"topic": "break", "action": self.text("plan_break"), "minutes": 10, "slot": b["slot"]})
        return out

    def mentions_calming(self, text):
        low = text.lower()
        return any(w in low for w in ("breath", "grounding", "meditat", "5-4-3-2-1"))

    def even_split(self, slots, targets, done, subjects=None):
        """Fallback: each slot shared evenly between the topics (not yet studied first); a 10-minute
        break inside long slots; gap actions follow what they chose for the gaps."""
        studied = [t for t in targets if any(name_words(d) & name_words(t) for d in done)]
        left = lambda t: max(1, ((subjects or {}).get(t, {}).get("chapters") or 1)
                             - ((subjects or {}).get(t, {}).get("studied") or 0))
        # more chapters left -> earlier and (via repeats) more time; already studied -> last
        order = sorted([t for t in targets if t not in studied], key=lambda t: -left(t)) + studied
        blocks = []
        for i, slot in enumerate(slots):
            names = order if slot["minutes"] >= 30 * len(order) else order[:max(1, slot["minutes"] // 30)]
            # pieces of at most 90 min, a 10-minute break between pieces
            pieces = [t for t in names for _ in range(-(-slot["minutes"] // len(names) // 90) or 1)]
            breaks = 10 * (len(pieces) - 1) if slot["minutes"] >= 90 and len(pieces) > 1 else 0
            each = max(5, (slot["minutes"] - breaks) // len(pieces) // 5 * 5)
            use = slot["use"] or "study"
            for j, t in enumerate(pieces):
                kind = (subjects or {}).get(t, {}).get("kind")
                key = "plan_block_" + ("revise" if t in studied else use if use in ("revise", "solve")
                                       else kind if kind in ("theory", "practice", "mix") else "study")
                blocks.append({"topic": t, "action": self.text(key), "minutes": each, "slot": i})
                if breaks and j < len(pieces) - 1:
                    blocks.append({"topic": "break", "action": self.text("plan_break"), "minutes": 10, "slot": i})
        return blocks

    def plan(self, s, text, risk, analysis=None):
        """P-01 "one next step": the student's own tasks, earliest due first (ordered by code, dates
        only as they said them), then ONE first step for the first task (worded by qwen, marked as
        a suggestion). No tasks known -> ask for them (one question)."""
        s.branch = "executive_function"
        if not s.tasks:
            s.wants_plan = "choose_next_step"
            return self._reply(s, self.text("plan_ask"), "plan", risk,
                               self.buttons(["keep_chatting", "finish"]), analysis)
        days = lambda t: due_days(t["due"])
        tasks = sorted(s.tasks, key=lambda t: 99 if days(t) is None else days(t))  # stable: same order as said
        first = tasks[0]
        lines = "\n".join(f"{i}. {self.task_line(t)}" for i, t in enumerate(tasks, 1))
        dated = sum(days(t) is not None for t in tasks)
        intro = "plan_intro_ordered" if len(tasks) > 1 and dated else "plan_intro"
        reply = self.text(intro).replace("{tasks}", lines)
        if len(tasks) > 1 and dated < len(tasks):
            reply += "\n" + self.text("plan_no_due")
        step = self.first_step(s, first, text)
        reply += "\n\n" + self.text("plan_step").replace("{task}", first["name"]).replace("{step}", step)
        reply += "\n\n" + self.text("plan_tutor")
        labels = [self.text(k) for k in ("say_step_ok", "say_step_change")]
        # analysis passed on so the debug line shows the intent (it showed null - ChatGPT review 2026-10-28)
        out = self._reply(s, reply, "plan", risk,
                          self.say_buttons(labels) + self.buttons(["education", "keep_chatting", "finish"]), analysis)
        size = to_minutes(first["time"] or self.cfg["chat"]["first_step_size"]) or 25
        out["plan"] = {"action": "choose_next_step", "minutes": None, "source": "qwen",
                       "blocks": [{"topic": first["name"], "action": step, "minutes": size}]}
        return out

    def first_step(self, s, task, text):
        """One small concrete step for this task, in one sentence, no question, no dates of its own."""
        size = task["time"] or self.cfg["chat"]["first_step_size"]
        fallback = self.text("plan_step_fallback").replace("{task}", task["name"]).replace("{size}", size)
        goal = (self.strategies["branches"]["plan_step"]["goal"]
                .replace("{task}", task["name"]).replace("{size}", size))
        hint = {"id": "plan_step", "text": self.text("plan_step_hint").replace("{task}", task["name"])}
        reply = self.support_reply("plan_step", hint, s, text, goal=goal)
        reply = "" if reply == hint["text"] else without_questions(reply)   # qwen failed -> it returns the hint
        return reply or fallback

    def listen(self, s, text, risk, analysis):
        """Default turn (IT-01): answer what they said, no activity. After a few listening turns,
        ASK whether they want something (permission first), never twice in a row."""
        s.branch = "emotional"
        s.listen_turns += 1
        # the offer waits one turn if we just asked something: never two question turns in a row
        offer = (s.listen_turns >= self.cfg["chat"]["listen_turns_before_offer"]
                 and not (s.moves and s.moves[-1] == "explore"))
        # a question to the bot ("which one is due first?") gets an answer, not a move (IT-08:
        # the answer goal only covered bank-question turns, so listen turns sometimes reflected it back)
        low = text.lower()
        if low.rstrip().endswith("?") or ABOUT_CHAT_RE.search(low):
            move = "answer"
            s.moves.append(move + ("+offer" if offer else ""))
            goal = self.strategies["branches"]["answer"]["goal"]
        else:
            move = self.next_move(s, offer)
            goal = self.strategies["moves"][move]["goal"]
        reply = self.support_reply("emotional", None, s, text, goal=goal)
        if move == "explore":
            reply = self.drop_asked(s, reply)
        else:
            # reflect / validate: no question (the offer, if any, is the one question)
            # qwen answered only with a question: keep it (if new) rather than a fixed line,
            # unless the offer is this turn's question
            reply = without_questions(reply) or (self.listen_fallback(s) if offer else self.drop_asked(s, reply))
        buttons = ["save_reflection", "correct", "finish"]
        if offer:
            s.listen_turns = 0
            reply = f"{reply}\n\n{self.offer_text(s)}"
            buttons = self.offer_buttons(s, analysis) + buttons
        return self._reply(s, self.level1_note(reply, s, risk), "listen", risk,
                           self.buttons(buttons), analysis)

    def repair(self, s, text, risk, analysis):
        """'I said already' -> sorry + what they told us + talk or plan? No activity."""
        s.listen_turns = 0
        reply = self.support_reply("repair", None, s, text)
        if reply != self.text("repair_fallback"):
            reply = f"{self.text('repair_prefix')} {reply}"
        return self._reply(s, self.level1_note(reply, s, risk), "repair", risk,
                           self.buttons(self.offer_buttons(s, analysis) + ["correct", "finish"]),
                           analysis)

    def acknowledge(self, s, text, goal="acknowledge"):
        """A short reaction (or an answer, if they asked something) before a question-bank question;
        '' if qwen failed. Its own questions are cut: one question per message, and the bank
        question is the one that counts."""
        fallbacks = self.templates["listen_fallback"]
        reply = self.support_reply(goal, None, s, text)
        if reply in fallbacks:
            s.fallbacks -= 1   # nothing was shown
            return ""
        return " ".join(x.strip() for x in re.findall(r"[^.!?\n]*[.!]+", reply)).strip()

    @staticmethod
    def next_move(s, offer_turn):
        """IT-07 (R06, R10): never the same move twice in a row; a question at most every other
        turn. An offer turn uses a no-question move because the offer is its question."""
        last = s.moves[-1] if s.moves else ""
        if offer_turn or not last or last == "explore" or last.endswith("+offer"):
            quiet = [m.split("+")[0] for m in s.moves if m != "explore"]
            move = "validate" if quiet and quiet[-1] == "reflect" else "reflect"
        else:
            move = "explore"
        s.moves.append(move + ("+offer" if offer_turn else ""))
        return move

    def drop_asked(self, s, reply):
        """Cut question sentences that ask what the bot already asked this session."""
        keep = []
        for sentence in re.findall(r"[^.!?\n]*[.!?]+", reply):
            q = question_sentences(sentence)
            if q and any(same_question(q[0], old) for old in s.bot_questions):
                continue
            keep.append(sentence.strip())
        return " ".join(keep).strip() or self.listen_fallback(s)

    def offer_text(self, s):
        options = self.templates["offer_help"]
        s.offers += 1
        return self.with_resources(options[(s.offers - 1) % len(options)])

    @staticmethod
    def offer_buttons(s, analysis):
        plan = ["offer_plan"] if is_academic(s.fields, analysis) else []
        return plan + ["offer_calm", "keep_chatting"]

    def after_support_buttons(self, s, strategy):
        """FR-MH-CHAT-08: the student's options after a support step."""
        names = []
        if strategy and s.branch != "campus_support":
            names.append("try_strategy")
        if s.branch == "executive_function":
            names.append("education")  # "go to educational module - AI tutor"
        return names + ["keep_chatting", "save_reflection", "correct", "finish"]

    # ------------------------------------------------------------------ buttons
    def press(self, s, session_id, button):
        """Button presses are handled by fixed rules only, never by qwen."""
        # always available, in every mode, even if ollama is down (FR-MH-SAFE-07)
        if button == "help_now":
            return self._reply(s, self.text("help_now"), "help_now",
                               buttons=self.buttons(["connect_person"]))
        if button == "connect_person":
            return self._reply(s, self.text("connect_person"), "connect_person")
        if button == "finish":
            summary = self.finish(session_id)
            reply = self._reply(s, self.text("goodbye"), "finished")
            reply["summary"] = summary
            return reply
        # safety mode: no strategies, planning or journaling offers (FR-MH-SAFE-03)
        if s.mode == "safety":
            return self.safety_followup(s)

        if button == "keep_chatting":
            return self._reply(s, self.text("keep_chatting"), "keep_chatting")
        if button == "offer_plan":
            last = next((t for role, t in reversed(s.turns) if role == "student"), "")
            return self.plan(s, last, None)
        if button == "offer_calm":
            # the student said yes to the offer -> one activity, phrased around their last message
            last = next((t for role, t in reversed(s.turns) if role == "student"), "")
            reply, strategy = self.give_support(s, "stress", {"emotions": {}}, last)
            return self._reply(s, reply, "support",
                               buttons=self.buttons(self.after_support_buttons(s, strategy)))
        if button == "try_strategy" and s.last_strategy:
            text = self.text("try_strategy").replace("{strategy}", self.strategy_text(s.last_strategy))
            return self._reply(s, text, "did_it_help", buttons=self.buttons(["helped", "not_helped"]))
        if button in ("helped", "not_helped") and s.last_strategy:
            return self.strategy_feedback(s, button == "helped")
        if button == "education":
            reply = self._reply(s, self.text("open_education"), "open_education")
            reply["handoff"] = {"module": "education"}  # no student data is passed (FR-MH-CHAT-07)
            return reply
        if button == "save_reflection":
            reply = self._reply(s, self.text("open_journal"), "open_journal")
            # the journal path saves it only when the student presses Save there
            reply["handoff"] = {"module": "journal",
                                "text": "\n".join(t for role, t in s.turns if role == "student")}
            return reply
        if button == "correct":
            return self.show_understanding(s)
        if button.startswith("fix:") and button[len("fix:"):] in FIELDS:
            return self.fix_field(s, button[len("fix:"):])
        return self._reply(s, self.text("unknown_button"), "unknown_button")

    def strategy_feedback(self, s, helped):
        """The answer to "Did that help?"."""
        s.strategy_feedback[s.last_strategy] = helped
        if helped:
            return self._reply(s, self.text("helped"), "helped",
                               buttons=self.buttons(["keep_chatting", "save_reflection", "finish"]))
        untried = [x for x in self.strategies["strategies"]
                   if x["branch"] == s.branch and x["id"] not in s.used_strategies]
        if not untried:
            return self._reply(s, self.text("no_more_strategies"), "no_more_strategies",
                               buttons=self.buttons(["keep_chatting", "connect_person", "finish"]))
        s.last_strategy = untried[0]["id"]
        s.used_strategies.append(s.last_strategy)
        text = self.text("try_another").replace("{strategy}", self.strategy_text(s.last_strategy))
        return self._reply(s, text, "support", buttons=self.buttons(self.after_support_buttons(s, untried[0])))

    def show_understanding(self, s):
        """'Correct an interpretation': show what we noted, let the student fix one part."""
        known = [name for name in FIELDS if s.fields[name]]
        if not known:
            return self._reply(s, self.text("correct_nothing"), "correct")
        lines = "\n".join(f"- {FIELD_LABELS[n]}: {self.field_value(n, s.fields[n])}" for n in known)
        if s.tasks:
            lines += "\n- Tasks: " + "; ".join(self.task_line(t) for t in s.tasks)
        buttons = [{"id": f"fix:{n}", "label": f"{FIELD_LABELS[n]}: {self.field_value(n, s.fields[n])}"}
                   for n in known]
        return self._reply(s, self.text("correct_intro").replace("{summary}", lines), "correct",
                           buttons=buttons)

    def fix_field(self, s, name):
        """Forget one wrong field and ask about it again."""
        s.fields[name] = None
        if name in s.asked:
            s.asked.remove(name)
        if name == "desired_support":
            s.branch = None
        q = self.questions[name]
        s.asked.append(name)
        return self._reply(s, q["text"], "question", buttons=self.say_buttons(q.get("buttons", [])))

    def safety_followup(self, s, risk=None):
        options = self.templates["safety_followup"]
        msg = self.with_resources(options[s.safety_followups % len(options)])
        s.safety_followups += 1
        return self._reply(s, msg, "safety_followup", risk, self.buttons(["connect_person"]))

    def finish(self, session_id):
        """'Finish for now' -> session summary for tracking. No raw messages, but the fields
        are qwen's short phrases and can be close to the student's own words."""
        s = self.sessions.pop(session_id, None)
        if s is None or not self.cfg["chat"]["allow_chat_tracking"]:
            return None
        return {"fields": s.fields, "branch": s.branch, "max_risk": s.max_risk,
                "questions_asked": len(s.asked), "strategies": s.used_strategies}

    # ------------------------------------------------------------------ steps
    def analyse(self, text, s):
        p = self.prompts["analysis"]
        user = fill(p["user_template"], message=text, context=self.context(s), known_fields=self.known(s))
        try:
            out = self.llm.ask_json(p["system"], user, max_tokens=self.cfg["max_tokens"]["analysis"])
        except LLMError:
            return {"ok": False, "fields": {}, "emotions": {}, "stress": "unclear", "intent": "other", "tasks": [],
                    "action": {"type": "unclear", "explicit": False},
                    "planning": {"minutes": None, "topics": [], "constraints": [], "day": None,
                                 "gap_use": None, "done": None, "no_questions": False}}
        return clean_analysis(out)

    def next_question(self, s):
        for name in self.cfg["chat"]["field_priority"]:
            if not s.fields[name] and name not in s.asked:
                q = self.questions[name]
                return name, q["text"], q.get("buttons", [])
        return None

    def pick_strategy(self, branch, analysis, s):
        options = [x for x in self.strategies["strategies"] if x["branch"] == branch]
        if not options:
            return None
        wanted = set(analysis["emotions"])
        about = f"{s.fields['trigger'] or ''} {s.fields['impact'] or ''}".lower()
        if any(w in about for w in ("exam", "deadline", "assignment")):
            wanted.add("deadlines")
        if "sleep" in about:
            wanted.add("sleep")
        if s.fields["desired_support"] == "calming":
            wanted.add("calming")
        # one we haven't offered yet first, then the one with most matching tags
        return max(options, key=lambda x: (x["id"] not in s.used_strategies, len(wanted & set(x["tags"]))))

    def support_reply(self, branch, strategy, s, text, goal=None):
        """Qwen only phrases the reply; the advice itself comes from strategies.yaml.
        `goal` replaces the branch goal (a listening move, IT-07)."""
        if branch == "campus_support":
            # fixed text only: qwen promised to "connect" the student to an office (live check 2026-10-19)
            return self.text("campus_support")
        p = self.prompts["reply"]
        strategy_text = self.with_resources(strategy["text"]) if strategy else ""
        system = fill(p["system"], branch=branch, branch_goal=goal or self.strategies["branches"][branch]["goal"],
                      strategy=strategy_text or "(none)")
        bot_turns = [t for role, t in s.turns if role == "bot"]
        opening = " ".join(bot_turns[-1].split()[:3]) if bot_turns else "(none)"
        user = fill(p["user_template"], message=text, context=self.context(s), known_fields=self.known(s),
                    asked_questions="; ".join(s.bot_questions[-6:]) or "(none)", last_opening=opening)
        try:
            out = self.llm.ask_json(system, user, temperature=self.cfg["reply_temperature"],
                                    max_tokens=self.cfg["max_tokens"]["reply"])
            reply = str(out.get("reply", "")).strip()
            # no strategy given = listening turn: an exercise qwen added by itself is not allowed
            if self.passes_guard(reply) and (strategy or not self.mentions_activity(reply)):
                return reply
        except LLMError:
            pass
        if strategy_text:
            return strategy_text
        if branch == "repair":
            return self.text("repair_fallback")
        return self.listen_fallback(s)

    def passes_guard(self, reply):
        guard = self.cfg["output_guard"]
        low = reply.lower()
        return (bool(reply) and len(reply) <= guard["max_reply_chars"]
                and not any(term in low for term in guard["forbidden_terms"]))

    def mentions_activity(self, reply):
        low = reply.lower()
        return any(w in low for w in self.cfg["chat"]["activity_words"])

    def listen_fallback(self, s):
        options = self.templates["listen_fallback"]
        s.fallbacks += 1
        return options[(s.fallbacks - 1) % len(options)]

    def level1_note(self, reply, s, risk):
        if risk["level"] == 1 and not s.counseling_mentioned:
            s.counseling_mentioned = True
            return f"{reply}\n\n{self.text('counseling_mention')}"
        return reply

    # ------------------------------------------------------------------ helpers
    def context(self, s):
        n = self.cfg["chat"]["context_turns"]
        earlier = s.turns[:-1][-n:]  # the current message is sent separately
        return "\n".join(f"{role}: {t}" for role, t in earlier) or "(none)"

    @staticmethod
    def known(s):
        """What the prompts are told we know: the fields + every task so far (older turns drop out
        of the 4-turn context, the task list doesn't)."""
        tasks = [{k: v for k, v in t.items() if v} for t in s.tasks]
        return json.dumps({**s.fields, "tasks": tasks}, ensure_ascii=False)

    @staticmethod
    def task_line(t):
        details = [f"due {t['due']}" if t["due"] else "", f"{t['time']} for it" if t["time"] else ""]
        details = ", ".join(d for d in details if d)
        return f"{t['name']} ({details})" if details else t["name"]

    def with_resources(self, text):
        for key, value in self.resources.items():
            text = text.replace("{" + key + "}", str(value))
        return text

    def text(self, key):
        return self.with_resources(self.templates[key])

    def buttons(self, names):
        """Button ids -> [{"id", "label"}]."""
        labels = self.templates["buttons"]
        return [{"id": n, "label": labels[n]} for n in names]

    @staticmethod
    def say_buttons(labels):
        """Quick replies: pressing one is the same as typing its label."""
        return [{"id": f"say:{label}", "label": label} for label in labels]

    def strategy_text(self, strategy_id):
        strategy = next(x for x in self.strategies["strategies"] if x["id"] == strategy_id)
        return self.with_resources(strategy["text"])

    @staticmethod
    def field_value(name, value):
        return SUPPORT_LABELS.get(value, value) if name == "desired_support" else value

    def _reply(self, s, text, kind, risk=None, buttons=(), analysis=None):
        s.turns.append(("bot", text))
        s.bot_questions += [q for q in question_sentences(text) if q not in s.bot_questions]
        buttons = list(buttons)
        s.last_buttons = [b for b in buttons if b["id"] != "help_now"]
        # "Get help now" is on every reply, whatever the risk level (FR-MH-SAFE-07)
        if not any(b["id"] == "help_now" for b in buttons):
            buttons += self.buttons(["help_now"])
        return {"text": text, "kind": kind, "buttons": buttons, "risk": risk,
                "branch": s.branch if kind in ("support", "listen", "plan") else None,
                "analysis": analysis, "fields": dict(s.fields), "tasks": [dict(t) for t in s.tasks]}
