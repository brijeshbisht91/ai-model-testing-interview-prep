from src.prompt_variants import loan_prompts, render_openai_messages


def test_loan_prompts_cover_basic_to_risk() -> None:
    names = [p.name for p in loan_prompts()]
    assert names == ["basic", "simple_terms", "structured", "risk_focused"]


def test_openai_message_shape() -> None:
    msgs = render_openai_messages(loan_prompts()[0])
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
