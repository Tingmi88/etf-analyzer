import pytest
from router.classifier import classify_query
from router.sql_agent import run_structured_query


def test_expense_ratio_is_structured():
    route = classify_query("What is VOO's expense ratio?")
    assert route == "structured"


def test_strategy_is_unstructured():
    route = classify_query("What is JEPI's investment strategy and how does it generate income?")
    assert route == "unstructured"


def test_numeric_comparison_is_structured():
    route = classify_query("Which ETF has the lowest expense ratio?")
    assert route in ("structured", "both")


def test_sql_agent_returns_string():
    result = run_structured_query("What is VOO's expense ratio?", ticker="VOO")
    assert isinstance(result, str)
    assert "0.03" in result


def test_sql_agent_all_tickers():
    result = run_structured_query("What are the expense ratios for all funds?", ticker=None)
    assert isinstance(result, str)
    for ticker in ["VOO", "QQQ", "AGG", "JEPI", "VNQ"]:
        assert ticker in result
