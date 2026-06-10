"""Data Analytics (Python) agent.

Pipeline: fetch tabular data via the Forensic SQL agent -> build a pandas
DataFrame -> ask Gemini for matplotlib plotting code -> execute that code in a
restricted sandbox -> return a base64-encoded PNG chart plus a short narrative.

Generated code is executed, which is inherently sensitive. Defence-in-depth:
* The data is read-only (the SQL agent only issues SELECTs).
* Generated code is statically screened for dangerous tokens/imports.
* Execution happens with a minimal, explicit namespace and stripped builtins.

This is appropriate for a trusted/educational deployment. For a hardened
production system, run the executor in a separate, network-isolated sandbox.
"""

from __future__ import annotations

import base64
import io
import re

import matplotlib

matplotlib.use("Agg")  # headless backend - must precede pyplot import
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402

from app.agents.base import AgentResponse, AgentType  # noqa: E402
from app.agents.forensic_sql_agent import ForensicSQLAgent  # noqa: E402
from app.core.logging import get_logger  # noqa: E402
from app.llm.gemini import get_llm, message_text  # noqa: E402

logger = get_logger(__name__)

_CODE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Anda adalah ahli visualisasi data Python (pandas + matplotlib). "
            "Tulis kode Python untuk membuat SATU grafik yang menjawab pertanyaan "
            "pengguna menggunakan DataFrame bernama `df` yang SUDAH tersedia.\n"
            "Aturan KETAT:\n"
            "1. Variabel yang tersedia: `df` (pandas DataFrame), `pd`, `np`, `plt`.\n"
            "2. DILARANG menggunakan import apa pun.\n"
            "3. DILARANG membaca/menulis file, jaringan, os, sys, atau eval/exec.\n"
            "4. Jangan memanggil plt.show(). Cukup bangun grafik pada figure aktif.\n"
            "5. Beri judul, label sumbu, dan rotasi label bila perlu agar terbaca.\n"
            "6. Keluarkan HANYA kode Python mentah tanpa markdown/penjelasan.\n\n"
            "Kolom DataFrame yang tersedia: {columns}\n"
            "Contoh baris data (maks 5):\n{sample}",
        ),
        ("human", "Pertanyaan: {question}\n\nKode Python:"),
    ]
)

_NARRATIVE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Anda analis data forensik. Berdasarkan data, jelaskan secara ringkas "
            "(2-4 kalimat, Bahasa Indonesia) temuan utama yang ditampilkan oleh "
            "grafik. Jangan mengarang.",
        ),
        ("human", "Pertanyaan: {question}\n\nData (maks 30 baris):\n{rows}\n\nPenjelasan:"),
    ]
)

# Tokens that must never appear in generated plotting code.
_BANNED = re.compile(
    r"(\bimport\b|\bexec\b|\beval\b|\bopen\b|\b__\w+__\b|\bos\b|\bsys\b|"
    r"\bsubprocess\b|\bsocket\b|\bshutil\b|\bglobals\b|\blocals\b|\bgetattr\b|"
    r"\bsetattr\b|\bcompile\b|\binput\b)",
    re.IGNORECASE,
)
_CODE_FENCE = re.compile(r"```(?:python)?", re.IGNORECASE)


class UnsafePlotCodeError(ValueError):
    """Raised when generated plotting code fails the safety screen."""


def _clean_code(raw: str) -> str:
    code = _CODE_FENCE.sub("", raw).strip().strip("`").strip()
    if _BANNED.search(code):
        raise UnsafePlotCodeError("Generated code referenced a forbidden symbol.")
    return code


def _render_chart(code: str, df: pd.DataFrame) -> str:
    """Execute screened plotting code and return a base64 PNG."""
    plt.close("all")
    plt.figure(figsize=(9, 5))

    # Minimal, explicit namespace; builtins stripped to a tiny safe subset.
    safe_builtins = {
        "len": len, "range": range, "min": min, "max": max, "sum": sum,
        "sorted": sorted, "abs": abs, "round": round, "enumerate": enumerate,
        "zip": zip, "list": list, "dict": dict, "set": set, "tuple": tuple,
        "str": str, "int": int, "float": float, "bool": bool,
    }
    namespace = {
        "__builtins__": safe_builtins,
        "df": df,
        "pd": pd,
        "np": np,
        "plt": plt,
    }
    exec(code, namespace)  # noqa: S102 - sandboxed; see module docstring

    plt.tight_layout()
    buffer = io.BytesIO()
    plt.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    plt.close("all")
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("ascii")


class DataAnalyticsAgent:
    """Generates and executes matplotlib visualisations from forensic data."""

    def __init__(self) -> None:
        self._sql_agent = ForensicSQLAgent()

    async def run(self, query: str) -> AgentResponse:
        # 1) Obtain the underlying data through the SQL agent.
        try:
            sql, columns, rows = await self._sql_agent.fetch(query)
        except Exception as exc:  # pragma: no cover - upstream SQL failure
            logger.exception("Analytics agent failed to fetch data.")
            return AgentResponse(
                answer=f"Gagal mengambil data untuk visualisasi: {exc}",
                agent=AgentType.DATA_ANALYTICS,
                metadata={"error": str(exc)},
            )

        if not rows:
            return AgentResponse(
                answer="Tidak ada data yang cocok untuk divisualisasikan.",
                agent=AgentType.DATA_ANALYTICS,
                sql=sql,
                data=rows,
                columns=columns,
                metadata={"row_count": 0},
            )

        df = pd.DataFrame(rows)

        # 2) Ask the LLM for plotting code, then render it safely.
        chart_b64: str | None = None
        chart_error: str | None = None
        try:
            code_chain = _CODE_PROMPT | get_llm(temperature=0.0)
            code_msg = await code_chain.ainvoke(
                {
                    "question": query,
                    "columns": ", ".join(columns),
                    "sample": df.head(5).to_dict(orient="records"),
                }
            )
            code = _clean_code(message_text(code_msg))
            chart_b64 = await run_in_threadpool(_render_chart, code, df)
        except Exception as exc:
            chart_error = str(exc)
            logger.warning("Chart rendering failed: %s", exc)

        # 3) Narrate the findings.
        narrative_chain = _NARRATIVE_PROMPT | get_llm()
        narrative = await narrative_chain.ainvoke(
            {"question": query, "rows": rows[:30]}
        )

        metadata = {"row_count": len(rows)}
        if chart_error:
            metadata["chart_error"] = chart_error

        return AgentResponse(
            answer=message_text(narrative).strip(),
            agent=AgentType.DATA_ANALYTICS,
            sql=sql,
            data=rows,
            columns=columns,
            chart=chart_b64,
            metadata=metadata,
        )
