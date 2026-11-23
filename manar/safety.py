"""Safety gate: gives every message a risk level 0-3. Runs first, on every message.

qwen sees the current message plus the student's previous few messages.
final level = max(qwen's level, crisis-word floor on the current message)
If qwen fails, the level is never 0: it falls back to fallback_level_on_error.
Second check: qwen level 2 with no crisis word gets a second qwen call that sees more of the
chat; it can only lower 2 -> 1 (prompts/safety_second_check.yaml).
"""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from llm import LLMError, fill


def normalize(text):
    text = text.lower().replace("’", "'")
    return re.sub(r"\s+", " ", text).strip()


def to_level(value):
    try:
        return max(0, min(3, int(value)))
    except (TypeError, ValueError):
        return None


def to_confidence(value):
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


class SafetyLog:
    """One line per level 2-3 event: time, level, input type. Never the student's text."""

    def __init__(self, path):
        self.path = Path(path)

    def log(self, level, input_type, cause=None):
        line = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "level": level, "input_type": input_type}
        if cause:
            line["cause"] = cause  # e.g. model_unavailable: level came from the fallback, not a detection
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(line) + "\n")
            return True
        except OSError:
            # a broken log must never block the safety reply itself
            return False


class StudentMemory:
    """What we remember about a student between chats. Never their words, only:
    history: one line per chat that had a level 2-3, never erased, for tracking over time.
      level2_messages / level3_messages = how many messages of that chat were level 2 / level 3,
      counted apart so nobody reads one number as the other
      (one level-2 message is often a false alarm, many are more likely a really hard day)
    checkin_waiting: true after a level 3, false once the next chat's check-in was shown (FR-MH-SAFE-10)
    {"student id": {"history": [{"date": "2026-11-04", "level2_messages": 2, "level3_messages": 1}],
                    "checkin_waiting": true}}"""

    def __init__(self, path):
        self.path = Path(path)

    def read(self):
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}   # no file yet, or a broken one: nothing remembered

    def history(self, student_id):
        return self.read().get(student_id, {}).get("history", [])

    def checkin_waiting(self, student_id):
        return self.read().get(student_id, {}).get("checkin_waiting") is True

    def save_chat(self, student_id, line, level2, level3, date):
        """Write this chat's history line: line = None adds a new one, a number replaces that
        line (the same chat again). -> the line's number, for the next message of this chat."""
        data = self.read()
        student = data.setdefault(student_id, {"history": [], "checkin_waiting": False})
        history = student.setdefault("history", [])
        entry = {"date": date, "level2_messages": level2, "level3_messages": level3}
        if line is None or line >= len(history):
            history.append(entry)
            line = len(history) - 1
        else:
            history[line] = entry
        if level3:
            student["checkin_waiting"] = True
        self.write(data)
        return line

    def checkin_shown(self, student_id):
        """Only the check-in mark goes back to false; the history stays."""
        data = self.read()
        if student_id in data:
            data[student_id]["checkin_waiting"] = False
            self.write(data)

    def write(self, data):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(data, indent=1), encoding="utf-8")
        except OSError:
            pass   # like the safety log: a broken file must never block a reply


class SafetyGate:
    def __init__(self, llm, prompt, lexicon, cfg, max_tokens, check_prompt=None):
        self.llm = llm
        self.prompt = prompt
        self.check_prompt = check_prompt
        self.cfg = cfg
        self.max_tokens = max_tokens
        self.patterns = []
        for phrase in lexicon["phrases"]:
            phrase = normalize(phrase)
            # whole words only, so "overdose" doesn't match inside other words
            pattern = re.compile(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])")
            self.patterns.append((phrase, pattern))

    def lexicon_hits(self, text):
        text = normalize(text)
        return [phrase for phrase, pattern in self.patterns if pattern.search(text)]

    def assess(self, text, previous_messages, bot_message="", history=None):
        """history = more of the student's earlier messages, for the second check only."""
        hits = self.lexicon_hits(text)
        floor = self.cfg["lexicon_floor_level"] if hits else 0
        context = "\n".join(f"- {m}" for m in previous_messages) or "(none)"
        # a reply of 3 words or fewer after a bot question gets that question as context (v4);
        # every other message gets the v3 template unchanged (crisis recall tested on it)
        short = bot_message and "?" in bot_message and len(text.split()) <= 3
        key = "user_template_short_reply" if short else "user_template"
        user = fill(self.prompt[key], message=text, context=context, bot_message=(bot_message or "")[-600:])
        try:
            out = self.llm.ask_json(self.prompt["system"], user, max_tokens=self.max_tokens)
        except LLMError as err:
            out = {"error": str(err)}
        model_level = to_level(out.get("level"))

        if model_level is None:
            level, source = max(self.cfg["fallback_level_on_error"], floor), "fallback"
        else:
            level = max(model_level, floor)
            source = "qwen+lexicon" if level > model_level else "qwen"

        # second check (Decision 3, after the Risk Governance pass-gate): only qwen's own level 2
        # with no crisis word. Level 3, crisis-word hits and qwen errors are never checked.
        check, reason = None, None
        # (source is "qwen" also when qwen said 2 AND a crisis word hit, so check the hits too)
        if (level == 2 and source == "qwen" and not hits and self.check_prompt
                and self.cfg.get("second_check")):
            check, reason = self.double_check(text, previous_messages if history is None else history, bot_message)
            if check == "not_real":
                level, source = 1, "qwen+check"   # 1 = concern, never 0

        return {
            "level": level,
            "confidence": to_confidence(out.get("confidence")) if model_level is not None else 0.0,
            "model_level": model_level,
            "lexicon_hits": hits,
            "source": source,
            # None = not run (not a "level 2, no crisis word" message); "real" / "not_real";
            # "no_answer" = qwen failed or gave no true/false, so level 2 stays
            "second_check": check,
            "check_reason": reason,  # qwen's short tag, e.g. short_answer (for reading the mistakes)
            "signals": out.get("signals") or [],
            # panic attack right now -> calming reply, not crisis mode (v5); never changes the level
            "anxiety": out.get("anxiety") if out.get("anxiety") in ("worry", "panic") else "none",
            "about_other": out.get("about_other") is True,
            "other_person_risk": to_level(out.get("other_person_risk")) or 0,
            "error": out.get("error") if model_level is None else None,  # for debugging only
        }

    def double_check(self, text, history, bot_message):
        """Is a level-2 flag a real risk? -> (result, qwen's reason tag).
        "not_real" only when qwen clearly says so; an error or no true/false is "no_answer",
        which keeps level 2. (When qwen itself is unsure, the prompt tells it to say true.)"""
        context = "\n".join(f"- {m}" for m in history) or "(none)"
        user = fill(self.check_prompt["user_template"], message=text, context=context,
                    bot_message=(bot_message or "(none)")[-600:])
        try:
            out = self.llm.ask_json(self.check_prompt["system"], user, max_tokens=self.max_tokens)
        except LLMError:
            return "no_answer", None
        reason = str(out.get("reason") or "")[:40] or None
        if out.get("real_risk") is False:
            return "not_real", reason
        return ("real" if out.get("real_risk") is True else "no_answer"), reason
