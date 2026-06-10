"""Unit tests for the static text normaliser (no external deps)."""

from app.middleware.normalizer import normalize_text


def test_expands_common_slang():
    out = normalize_text("gmn cara nya yg bener")
    assert "bagaimana" in out
    assert "yang" in out
    assert "gmn" not in out


def test_negation_variants_collapse():
    assert "tidak" in normalize_text("ga bisa login")
    assert "tidak" in normalize_text("gak bisa login")
    assert "tidak" in normalize_text("nggak bisa login")


def test_phrase_uu_ite_expanded():
    out = normalize_text("apa itu uu ite")
    assert "undang-undang" in out
    assert "ite" in out.lower()


def test_empty_and_whitespace():
    assert normalize_text("") == ""
    assert normalize_text("   hukum    pidana   ") == "hukum pidana"


def test_idempotent_on_clean_text():
    clean = normalize_text("apa ancaman pidana pasal 27")
    assert normalize_text(clean) == clean
