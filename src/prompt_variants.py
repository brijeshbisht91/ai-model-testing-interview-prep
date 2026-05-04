"""Mini project 2: same user intent, different prompt shapes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PromptExperiment:
    name: str
    system: str
    user: str


def loan_prompts(topic: str = "loan") -> list[PromptExperiment]:
    base = topic.strip() or "loan"
    return [
        PromptExperiment(
            name="basic",
            system="You are a helpful assistant.",
            user=f"Explain {base}.",
        ),
        PromptExperiment(
            name="simple_terms",
            system="You are a helpful assistant.",
            user=f"Explain {base} in simple terms for someone new to banking.",
        ),
        PromptExperiment(
            name="structured",
            system="You are a banking tutor. Be accurate and concise.",
            user=(
                f"Explain {base} using this format:\n"
                "1) Definition\n"
                "2) Who it is for\n"
                "3) 3 common misconceptions\n"
                "4) One short example\n"
            ),
        ),
        PromptExperiment(
            name="risk_focused",
            system="You are a banking tutor. Highlight risks and tradeoffs.",
            user=f"Explain {base} with one example and explicit risks a borrower should watch for.",
        ),
    ]


def render_openai_messages(exp: PromptExperiment) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": exp.system},
        {"role": "user", "content": exp.user},
    ]
