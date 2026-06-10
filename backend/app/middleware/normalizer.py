"""Static text normalisation for Indonesian queries.

Step 1 of the cache middleware. A dictionary-based normaliser expands common
Indonesian chat slang / abbreviations and fixes frequent typos *before*
embedding and routing. This improves both cache hit-rate (variants collapse to a
canonical form) and downstream LLM comprehension.

The normaliser is intentionally lexical (no LLM call) so it is fast and free.
"""

from __future__ import annotations

import re

# Canonical mapping: {slang_or_typo: normalized_word}. Keys are matched
# case-insensitively on whole-word boundaries.
SLANG_DICTIONARY: dict[str, str] = {
    # --- pronouns / connectors ---
    "yg": "yang",
    "dgn": "dengan",
    "dg": "dengan",
    "utk": "untuk",
    "untk": "untuk",
    "krn": "karena",
    "karna": "karena",
    "krna": "karena",
    "jd": "jadi",
    "klo": "kalau",
    "kalo": "kalau",
    "gmn": "bagaimana",
    "gimana": "bagaimana",
    "gmna": "bagaimana",
    "knp": "kenapa",
    "kpn": "kapan",
    "dmn": "dimana",
    "sdh": "sudah",
    "udh": "sudah",
    "udah": "sudah",
    "blm": "belum",
    "blom": "belum",
    "tdk": "tidak",
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "ngga": "tidak",
    "engga": "tidak",
    "bs": "bisa",
    "bisa2": "bisa",
    "hrs": "harus",
    "hny": "hanya",
    "aja": "saja",
    "sj": "saja",
    "jg": "juga",
    "dr": "dari",
    "ke": "ke",
    "pd": "pada",
    "adlh": "adalah",
    "tp": "tapi",
    "tpi": "tapi",
    "dll": "dan lain lain",
    "dsb": "dan sebagainya",
    "sm": "sama",
    "spt": "seperti",
    "sprt": "seperti",
    "trs": "terus",
    "bgt": "banget",
    "skrg": "sekarang",
    "skg": "sekarang",
    "org": "orang",
    "orng": "orang",
    "ttg": "tentang",
    "ttng": "tentang",
    "msh": "masih",
    "lg": "lagi",
    "lgi": "lagi",
    "trus": "terus",
    "mau": "mau",
    "pengen": "ingin",
    "pgn": "ingin",
    # --- domain / legal-forensic terms ---
    "uu": "undang-undang",
    "ite": "ITE",
    "hukum": "hukum",
    "pidana": "pidana",
    "ancaman": "ancaman",
    "pasal": "pasal",
    "psl": "pasal",
    "denda": "denda",
    "hukuman": "hukuman",
    "pencemaran": "pencemaran",
    "nama": "nama",
    "log": "log",
    "logs": "log",
    "ip": "IP",
    "user": "pengguna",
    "username": "username",
    "serangan": "serangan",
    "data": "data",
    "grafik": "grafik",
    "chart": "grafik",
    "visualisasi": "visualisasi",
    # --- english chat shortcuts sometimes mixed in ---
    "pls": "tolong",
    "plis": "tolong",
    "tlg": "tolong",
    "thx": "terima kasih",
    "mksh": "terima kasih",
    "makasih": "terima kasih",
}

# Multi-word phrase fixes applied before word-level replacement.
PHRASE_DICTIONARY: dict[str, str] = {
    "uu ite": "undang-undang ITE",
    "nama baik": "nama baik",
    "data pribadi": "data pribadi",
    "akses ilegal": "akses ilegal",
}

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Return a normalised copy of ``text``.

    Lower-cases for matching, applies phrase + word replacements, collapses
    whitespace, and strips surrounding spaces. Original casing of unmatched
    tokens is *not* preserved (normalisation favours a canonical lexical form,
    which is ideal for embedding/caching).
    """
    if not text:
        return ""

    working = text.strip()

    # Phrase-level replacement (case-insensitive).
    lowered = working.lower()
    for phrase, replacement in PHRASE_DICTIONARY.items():
        lowered = lowered.replace(phrase, replacement.lower())

    # Word-level replacement on token boundaries. Internal hyphens are kept so
    # compound terms like "undang-undang" survive as a single token.
    tokens = re.findall(r"\w+(?:-\w+)*|[^\w\s]", lowered, flags=re.UNICODE)
    normalized_tokens = [SLANG_DICTIONARY.get(tok, tok) for tok in tokens]

    # Re-join: keep punctuation tight, words space-separated.
    rebuilt = ""
    for tok in normalized_tokens:
        if re.fullmatch(r"[^\w\s]", tok):
            rebuilt = rebuilt.rstrip() + tok + " "
        else:
            rebuilt += tok + " "

    return _WHITESPACE_RE.sub(" ", rebuilt).strip()
