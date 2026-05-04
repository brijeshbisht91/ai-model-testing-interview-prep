from src.agent_stub import run_stub_agent


def test_agent_routes_weather_tool() -> None:
    tools = {"weather.lookup": lambda args: f"WEATHER:{args['city']}"}
    out = run_stub_agent("What is the weather in Paris?", tools)
    assert out == "WEATHER:Paris"


def test_agent_no_tool_path() -> None:
    tools = {"weather.lookup": lambda args: "unused"}
    out = run_stub_agent("Explain FD", tools)
    assert out.startswith("NO_TOOL")
