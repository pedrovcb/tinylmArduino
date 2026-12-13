"""B0: keyword rules. The "no AI" floor of the ladder.

Deliberately simple and transparent: pick an intent from a keyword table, take
the first number in the sentence, and reject anything whose number is not in the
intent's grid. Everything it cannot place becomes UNKNOWN, exactly like the
trained models are expected to behave on out-of-scope input.
"""

from __future__ import annotations

from ..config import Task
from ..data.tokenizer import tokenize

_INTENT_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("LED_ON", ("turn on the led", "turn the led on", "led on", "light on", "light up")),
    ("LED_OFF", ("turn off the led", "turn the led off", "led off", "light off", "kill the led")),
    ("TURN_L", ("left", "counterclockwise", "anticlockwise")),
    ("TURN_R", ("right", "clockwise")),
    ("BACK", ("back", "backward", "backwards", "reverse", "retreat")),
    ("FWD", ("forward", "ahead", "advance", "straight")),
    ("STOP", ("stop", "halt", "freeze", "abort", "cease")),
    ("SPEED", ("speed", "velocity")),
    ("BEEP", ("beep", "buzzer", "buzz", "chirp")),
    ("WAIT", ("wait", "pause", "delay", "linger", "loiter")),
]

_WORD_NUMBERS = {"half": 50, "full": 100, "quarter": 25, "once": 1, "twice": 2}


class RuleBaseline:
    """B0 in Python, for reference accuracy and as a sanity check for firmware."""

    def __init__(self, task: Task) -> None:
        self.task = task

    def intent_of(self, text: str) -> str | None:
        joined = " ".join(tokenize(text))
        for intent, keywords in _INTENT_RULES:
            if any(keyword in joined for keyword in keywords):
                return intent
        return None

    def numbers_of(self, text: str) -> list[int]:
        out: list[int] = []
        for word in tokenize(text):
            if word.isdigit():
                out.append(int(word))
            elif word in _WORD_NUMBERS:
                out.append(_WORD_NUMBERS[word])
        return out

    def predict(self, text: str) -> list[str]:
        intent = self.intent_of(text)
        if intent is None:
            return ["UNKNOWN"]
        spec = self.task.intent(intent)
        if spec.arg is None:
            return [intent]
        grid = self.task.arg(spec.arg)
        for value in self.numbers_of(text):
            if value in grid.values:
                return [intent, grid.token(value)]
        return ["UNKNOWN"]

    def evaluate(self, rows) -> dict[str, float]:
        correct = 0
        for row in rows:
            if self.predict(row.text) == row.target:
                correct += 1
        total = max(len(rows), 1)
        return {"n": float(len(rows)), "exact_match": correct / total}
