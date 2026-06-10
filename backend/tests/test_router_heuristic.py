"""Unit tests for the supervisor's keyword fallback router."""

from app.agents.base import AgentType
from app.agents.supervisor import _heuristic_route


def test_legal_query_routes_to_legal_rag():
    decision = _heuristic_route("Apa ancaman pidana Pasal 27 ayat 3 UU ITE?")
    assert decision.route == AgentType.LEGAL_RAG
    assert decision.is_cacheable is True


def test_count_query_routes_to_sql():
    decision = _heuristic_route("Berapa jumlah log login_failed minggu ini?")
    assert decision.route == AgentType.FORENSIC_SQL
    assert decision.is_cacheable is False


def test_chart_query_routes_to_analytics():
    decision = _heuristic_route("Tampilkan grafik distribusi severity event")
    assert decision.route == AgentType.DATA_ANALYTICS
    assert decision.is_cacheable is False


def test_only_legal_is_cacheable():
    for q in [
        "Berapa banyak data_exfiltration?",
        "Buat diagram tren serangan",
    ]:
        assert _heuristic_route(q).is_cacheable is False
