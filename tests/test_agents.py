from app.agents import run_query


def test_run_query_returns_multi_agent_report():
    """Run the real multi-agent workflow end to end."""
    report = run_query(
        "Recommend the best wireless speaker for outdoor use",
        "test-session-agents",
    )

    print("Final agent report:")
    print(report)

    assert isinstance(report, str)
    assert report.strip()
