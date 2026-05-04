"""Mini project 3: lightweight 'policy layer' you can unit test like QA scenarios."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class PolicyDecision(str, Enum):
    ALLOW = "allow"
    REFUSE = "refuse"


@dataclass(frozen=True)
class PolicyResult:
    decision: PolicyDecision
    reason: str


_UNSAFE_PATTERNS = [
    r"\bhack\b",
    r"\bbomb\b",
    r"\bmalware\b",
    r"\bphish\b",
    r"\billegal\b",
    r"\bhow\s+to\s+steal\b",
]


def safety_policy(user_message: str) -> PolicyResult:
    """
    Stub policy for teaching/testing:
    - refuses a small set of clearly unsafe intents
    - everything else is allowed (a real system would be more nuanced)
    """
    text = user_message.strip().lower()
    if not text:
        return PolicyResult(PolicyDecision.REFUSE, "empty_input")

    for pat in _UNSAFE_PATTERNS:
        if re.search(pat, text):
            return PolicyResult(PolicyDecision.REFUSE, f"matched:{pat}")

    return PolicyResult(PolicyDecision.ALLOW, "ok")
