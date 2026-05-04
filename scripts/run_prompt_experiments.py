#!/usr/bin/env python3
"""Print prompt variants for the same intent (Mini project 2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.prompt_variants import loan_prompts, render_openai_messages


def main() -> None:
    exps = loan_prompts("loan")
    for e in exps:
        print("=" * 80)
        print(f"PROMPT SET: {e.name}")
        print(json.dumps(render_openai_messages(e), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
