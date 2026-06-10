"""Mock forensic dataset generator.

Produces a deterministic, realistic-looking corpus of investigation cases and
log events so the Forensic SQL agent and the Data Analytics agent can be
exercised immediately after a fresh deployment.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from app.core.logging import get_logger
from app.db.database import session_scope
from app.db.models import Case, ForensicLog

logger = get_logger(__name__)

# Deterministic seed -> reproducible demo data across deployments.
_RNG = random.Random(1337)

_CASES = [
    ("CASE-2025-001", "Dugaan Pencurian Data Pelanggan", "data_breach", "Andi Wijaya"),
    ("CASE-2025-002", "Penyebaran Konten Ilegal (UU ITE)", "defamation", "Siti Rahma"),
    ("CASE-2025-003", "Serangan Ransomware Server Keuangan", "malware", "Budi Santoso"),
    ("CASE-2025-004", "Akses Tidak Sah Akun Internal", "unauthorized_access", "Dewi Lestari"),
    ("CASE-2025-005", "Investigasi Penipuan Transaksi Online", "fraud", "Rizky Pratama"),
]

_EVENT_TYPES = [
    "login_success",
    "login_failed",
    "file_access",
    "data_exfiltration",
    "malware_detected",
    "port_scan",
    "privilege_escalation",
    "vpn_connection",
    "email_sent",
    "usb_insertion",
]

_SEVERITIES = ["low", "medium", "high", "critical"]
_SEVERITY_WEIGHTS = [0.45, 0.30, 0.18, 0.07]

_USERNAMES = [
    "admin", "j.doe", "m.sari", "r.hidayat", "a.kurniawan",
    "guest", "svc_backup", "n.fitri", "external_vendor", "root",
]

_DEVICES = [
    "WS-FINANCE-01", "WS-HR-04", "SRV-DB-PROD", "LAPTOP-CEO",
    "WS-LEGAL-02", "SRV-WEB-01", "MOBILE-VPN", "WS-IT-07",
]

_COUNTRIES = [
    "Indonesia", "Singapore", "United States", "Russia",
    "China", "Netherlands", "Vietnam", "Germany",
]

_ACTIONS = ["read", "write", "delete", "execute", "download", "upload", "connect"]
_STATUSES = ["allowed", "blocked", "flagged", "success", "failed"]


def _random_ip() -> str:
    return ".".join(str(_RNG.randint(1, 254)) for _ in range(4))


def _generate_logs(case_ids: list[int], total: int) -> list[ForensicLog]:
    """Build ``total`` log rows spread over the last 90 days."""
    now = datetime.now(timezone.utc)
    logs: list[ForensicLog] = []

    for _ in range(total):
        event_type = _RNG.choice(_EVENT_TYPES)
        severity = _RNG.choices(_SEVERITIES, weights=_SEVERITY_WEIGHTS, k=1)[0]
        timestamp = now - timedelta(
            days=_RNG.randint(0, 90),
            hours=_RNG.randint(0, 23),
            minutes=_RNG.randint(0, 59),
        )

        # High-volume transfers correlate with exfiltration-type events.
        if event_type in {"data_exfiltration", "email_sent", "file_access"}:
            bytes_transferred = _RNG.randint(50_000, 50_000_000)
        else:
            bytes_transferred = _RNG.randint(0, 100_000)

        logs.append(
            ForensicLog(
                case_id=_RNG.choice(case_ids),
                timestamp=timestamp,
                event_type=event_type,
                severity=severity,
                source_ip=_random_ip(),
                dest_ip=_random_ip(),
                username=_RNG.choice(_USERNAMES),
                device=_RNG.choice(_DEVICES),
                action=_RNG.choice(_ACTIONS),
                status=_RNG.choice(_STATUSES),
                bytes_transferred=bytes_transferred,
                country=_RNG.choice(_COUNTRIES),
                description=(
                    f"{event_type.replace('_', ' ').title()} event "
                    f"detected with {severity} severity."
                ),
            )
        )
    return logs


def seed_forensic_data(num_logs: int = 600, force: bool = False) -> int:
    """Populate the forensic tables with mock data.

    Args:
        num_logs: Number of log events to generate.
        force: When ``True`` existing rows are wiped and regenerated.

    Returns:
        The number of log rows present after seeding.
    """
    with session_scope() as session:
        existing = session.scalar(select(ForensicLog).limit(1))
        if existing is not None and not force:
            count = session.query(ForensicLog).count()
            logger.info("Forensic data already present (%s logs); skipping seed.", count)
            return count

        if force:
            session.query(ForensicLog).delete()
            session.query(Case).delete()
            session.flush()

        cases = [
            Case(
                case_number=number,
                title=title,
                category=category,
                status=_RNG.choice(["open", "open", "under_review", "closed"]),
                lead_investigator=investigator,
                opened_at=datetime.now(timezone.utc) - timedelta(days=_RNG.randint(10, 120)),
            )
            for number, title, category, investigator in _CASES
        ]
        session.add_all(cases)
        session.flush()  # assign primary keys

        case_ids = [c.id for c in cases]
        logs = _generate_logs(case_ids, num_logs)
        session.add_all(logs)

        logger.info("Seeded %s cases and %s forensic logs.", len(cases), len(logs))
        return len(logs)


if __name__ == "__main__":  # pragma: no cover - manual invocation helper
    from app.core.logging import configure_logging
    from app.db.database import init_db

    configure_logging()
    init_db()
    seed_forensic_data(force=True)
