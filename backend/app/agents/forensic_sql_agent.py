"""Forensic SQL agent.

Converts a natural-language question into a **read-only** SQLite query over the
forensic log database, executes it safely, and summarises the result in natural
language. Responses are *not* cacheable (they reflect live log data).
"""

from __future__ import annotations

import datetime as _dt
import re
from typing import Any

from fastapi.concurrency import run_in_threadpool
from langchain_core.prompts import ChatPromptTemplate
from sqlalchemy import text

from app.agents.base import AgentResponse, AgentType
from app.core.logging import get_logger
from app.db.database import engine
from app.llm.gemini import get_llm, message_text

logger = get_logger(__name__)

# Human-readable schema handed to the LLM so it can author correct SQL.
SCHEMA_DESCRIPTION = """
Database: SQLite. Hanya gunakan tabel & kolom berikut.

Tabel `cases` (kasus investigasi):
  - id INTEGER (primary key)
  - case_number TEXT (mis. 'CASE-2025-001')
  - title TEXT
  - category TEXT (data_breach, defamation, malware, unauthorized_access, fraud)
  - status TEXT (open, under_review, closed)
  - lead_investigator TEXT
  - opened_at DATETIME

Tabel `forensic_logs` (peristiwa log forensik):
  - id INTEGER (primary key)
  - case_id INTEGER (foreign key -> cases.id)
  - timestamp DATETIME
  - event_type TEXT (login_success, login_failed, file_access, data_exfiltration,
                     malware_detected, port_scan, privilege_escalation,
                     vpn_connection, email_sent, usb_insertion)
  - severity TEXT (low, medium, high, critical)
  - source_ip TEXT
  - dest_ip TEXT
  - username TEXT
  - device TEXT
  - action TEXT (read, write, delete, execute, download, upload, connect)
  - status TEXT (allowed, blocked, flagged, success, failed)
  - bytes_transferred INTEGER
  - country TEXT
  - description TEXT
"""

_SQL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Anda adalah ahli SQL untuk database forensik SQLite. Ubah pertanyaan "
            "pengguna menjadi SATU query SQL SELECT yang valid.\n"
            "Aturan KETAT:\n"
            "1. Hanya hasilkan SELECT (boleh diawali WITH). DILARANG "
            "INSERT/UPDATE/DELETE/DROP/ALTER/CREATE/PRAGMA.\n"
            "2. Gunakan sintaks SQLite. Untuk filter waktu gunakan fungsi "
            "date()/datetime() SQLite.\n"
            "3. Selalu batasi hasil dengan LIMIT yang wajar (maks 500) kecuali "
            "ini query agregasi.\n"
            "4. Keluarkan HANYA SQL mentah tanpa penjelasan, tanpa markdown, "
            "tanpa tanda titik koma.\n\n"
            "{schema}",
        ),
        ("human", "Pertanyaan: {question}\n\nSQL:"),
    ]
)

_SUMMARY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Anda adalah analis forensik. Jelaskan hasil query SQL kepada pengguna "
            "dalam Bahasa Indonesia yang jelas dan ringkas. Sebutkan angka/temuan "
            "kunci. Jangan mengarang data di luar hasil yang diberikan.",
        ),
        (
            "human",
            "Pertanyaan: {question}\n\nSQL yang dijalankan:\n{sql}\n\n"
            "Hasil (maks 30 baris pertama):\n{rows}\n\nRingkasan:",
        ),
    ]
)

_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|"
    r"pragma|vacuum|truncate|grant|revoke)\b",
    re.IGNORECASE,
)
_CODE_FENCE = re.compile(r"```(?:sql)?", re.IGNORECASE)
_LIMIT_RE = re.compile(r"\blimit\s+\d+", re.IGNORECASE)
_MAX_ROWS = 500


class UnsafeSQLError(ValueError):
    """Raised when a generated query is not a safe read-only statement."""


def _sanitize_sql(raw: str) -> str:
    """Validate and normalise an LLM-generated SQL string."""
    sql = _CODE_FENCE.sub("", raw).strip()
    sql = sql.strip("`").strip()

    # Use only the first statement; reject obvious multi-statement injection.
    statements = [s.strip() for s in sql.split(";") if s.strip()]
    if not statements:
        raise UnsafeSQLError("Empty SQL.")
    if len(statements) > 1:
        raise UnsafeSQLError("Multiple SQL statements are not allowed.")
    sql = statements[0]

    lowered = sql.lower()
    if not (lowered.startswith("select") or lowered.startswith("with")):
        raise UnsafeSQLError("Only SELECT/WITH queries are permitted.")
    if _FORBIDDEN.search(sql):
        raise UnsafeSQLError("Query contains a forbidden keyword.")

    # Enforce a row cap for non-aggregate queries lacking an explicit LIMIT.
    if not _LIMIT_RE.search(sql):
        sql = f"{sql}\nLIMIT {_MAX_ROWS}"
    return sql


def _serialize(value: Any) -> Any:
    if isinstance(value, (_dt.datetime, _dt.date)):
        return value.isoformat()
    return value


def _execute(sql: str) -> tuple[list[str], list[dict]]:
    """Run the (already sanitised) query and return (columns, rows)."""
    with engine.connect() as conn:
        result = conn.execute(text(sql))
        columns = list(result.keys())
        rows = [
            {col: _serialize(val) for col, val in zip(columns, row)}
            for row in result.fetchall()
        ]
    return columns, rows


class ForensicSQLAgent:
    """Natural-language-to-SQL agent over the forensic database."""

    async def generate_sql(self, query: str) -> str:
        """Produce a sanitised, read-only SQL statement for ``query``."""
        chain = _SQL_PROMPT | get_llm(temperature=0.0)
        result = await chain.ainvoke({"question": query, "schema": SCHEMA_DESCRIPTION})
        sql = _sanitize_sql(message_text(result))
        logger.info("Forensic SQL generated: %s", sql.replace("\n", " "))
        return sql

    async def fetch(self, query: str) -> tuple[str, list[str], list[dict]]:
        """Generate + execute SQL, returning (sql, columns, rows).

        Shared by the analytics agent so it can build a DataFrame.
        """
        sql = await self.generate_sql(query)
        columns, rows = await run_in_threadpool(_execute, sql)
        return sql, columns, rows

    async def run(self, query: str) -> AgentResponse:
        try:
            sql, columns, rows = await self.fetch(query)
        except UnsafeSQLError as exc:
            return AgentResponse(
                answer=f"Permintaan tidak dapat diproses dengan aman: {exc}",
                agent=AgentType.FORENSIC_SQL,
                metadata={"error": str(exc)},
            )
        except Exception as exc:  # pragma: no cover - DB execution errors
            logger.exception("Forensic SQL execution failed.")
            return AgentResponse(
                answer=f"Terjadi kesalahan saat menjalankan query: {exc}",
                agent=AgentType.FORENSIC_SQL,
                metadata={"error": str(exc)},
            )

        # Summarise findings in natural language.
        preview = rows[:30]
        chain = _SUMMARY_PROMPT | get_llm()
        summary = await chain.ainvoke(
            {"question": query, "sql": sql, "rows": preview}
        )

        return AgentResponse(
            answer=message_text(summary).strip(),
            agent=AgentType.FORENSIC_SQL,
            sql=sql,
            data=rows,
            columns=columns,
            metadata={"row_count": len(rows)},
        )
