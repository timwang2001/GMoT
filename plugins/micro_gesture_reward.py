"""Reward decomposition used for GMoT policy refinement with ms-swift."""

from __future__ import annotations

import os
import re
from typing import List, Optional

from swift.plugin import ORM, orms


IMIGUE_LABELS = [
    "Turtle neck",
    "Bulging face, deep breath",
    "Touch Hat",
    "Touching or scratching head",
    "Touching or scratching forehead",
    "Cover face",
    "Rubbing eyes",
    "Scratching or touching facial parts",
    "Touching ears",
    "Biting nails",
    "Touching jaw",
    "Touching or scratching neck",
    "Playing or adjusting hair",
    "Buckle button and pulling shirt collar (away from neck) and adjusting tie",
    "Touching or covering suprasternal notch",
    "Scratching back",
    "Folding arms",
    "Dustoff clothes",
    "Put arms behind body",
    "Moving torso",
    "Sit straightly",
    "Scratching or touching arms",
    "Rubbing or holding hands",
    "Crossing fingers",
    "Minaret gesture",
    "Playing with jewelries and manipulating other objects",
    "Hold back arms",
    "Head up",
    "Pressing lips",
    "Arms akimbo",
    "Shake double shoulders",
    "Illustrative hand gestures",
]

SMG_LABELS = [
    "Turtling neck and shoulder",
    "Rubbing eyes and forehead",
    "Folding arms",
    "Touching or covering suprasternal notch",
    "Moving legs",
    "Touching or scratching neck",
    "Folding arms behind body",
    "Rubbing hands and crossing fingers",
    "Arms akimbo",
    "Crossing legs",
    "Scratching some part of body",
    "Scratching or touching facial parts other than eyes",
    "Playing or adjusting hair",
    "Holding arms",
    "Pulling shirt collar",
    "Playing with jewelry and manipulating other objects",
    "Non-MicroGesture",
]

ALIASES = {
    "Turtle neck": "Turtling neck and shoulder",
    "Rubbing eyes": "Rubbing eyes and forehead",
    "Put arms behind body": "Folding arms behind body",
    "Playing with jewelry, and manipulating other objects": (
        "Playing with jewelry and manipulating other objects"
    ),
    "Playing with jewelries and manipulating other objects": (
        "Playing with jewelry and manipulating other objects"
    ),
}

LAZY_CLASSES = {
    "imigue": {
        "Moving torso",
        "Shake double shoulders",
        "Illustrative hand gestures",
        "Playing with jewelries and manipulating other objects",
        "Rubbing or holding hands",
    },
    "smg": {"Non-MicroGesture"},
}

BACKGROUND_KEYWORDS = {
    "background",
    "interview",
    "logo",
    "screen",
    "stadium",
    "text",
    "watermark",
}


def _normalize(text: str) -> str:
    text = str(text).strip().lower()
    text = re.sub(r"[^\w\s-]", " ", text)
    return " ".join(text.split())


def _extract_tag(text: str, tag: str) -> Optional[str]:
    match = re.search(
        rf"<{tag}>\s*(.*?)\s*</{tag}>",
        str(text),
        flags=re.DOTALL | re.IGNORECASE,
    )
    if match:
        return match.group(1).strip()
    if tag == "think" and "</think>" in str(text).lower():
        return re.split(r"</think>", str(text), maxsplit=1, flags=re.IGNORECASE)[0].strip()
    return None


class MicroGestureRewardORM(ORM):
    """Accuracy, lazy-class, format, and observation-focus rewards."""

    def __init__(self):
        super().__init__()
        mode = os.getenv("MICRO_GESTURE_REWARD_MODE", "imigue").strip().lower()
        if mode not in {"imigue", "smg"}:
            raise ValueError("MICRO_GESTURE_REWARD_MODE must be 'imigue' or 'smg'.")
        self.mode = mode
        labels = IMIGUE_LABELS if mode == "imigue" else SMG_LABELS
        self.canonical = {_normalize(label): label for label in labels}
        for alias, label in ALIASES.items():
            if _normalize(label) in self.canonical:
                self.canonical[_normalize(alias)] = label
        self.lazy = {_normalize(label) for label in LAZY_CLASSES[mode]}
        self.scale = float(os.getenv("MICRO_GESTURE_REWARD_SCALE", "1.0"))

    def _match_label(self, text: str) -> Optional[str]:
        normalized = _normalize(text)
        if normalized in self.canonical:
            return _normalize(self.canonical[normalized])
        matches = [
            (len(alias), _normalize(label))
            for alias, label in self.canonical.items()
            if alias in normalized
        ]
        return max(matches)[1] if matches else None

    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        solutions = kwargs.get("solution")
        if solutions is None:
            raise ValueError("GRPO data must include a 'solution' column.")

        rewards = []
        for completion, solution in zip(completions, solutions):
            think = _extract_tag(completion, "think")
            answer = _extract_tag(completion, "answer")
            target_text = _extract_tag(solution, "answer") or str(solution)
            target = self._match_label(target_text)

            score = 0.5 if think else -0.5
            if think and any(keyword in _normalize(think) for keyword in BACKGROUND_KEYWORDS):
                score -= 1.0

            if answer is None:
                score -= 1.5
            else:
                prediction = self._match_label(answer)
                if prediction is None:
                    score -= 2.0
                elif target is not None and prediction == target:
                    score += 3.0
                else:
                    score -= 1.0
                    if prediction in self.lazy:
                        score -= 0.5
            rewards.append(score * self.scale)
        return rewards


orms["micro_gesture_reward"] = MicroGestureRewardORM
