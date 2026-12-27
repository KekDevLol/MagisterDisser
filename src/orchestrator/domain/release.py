"""Deterministic production policy for the release-audit scenario."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class ReleaseEvidence:
    release_id: str
    status: str | None
    critical_count: int | None
    ticket: str | None = None


@dataclass(frozen=True, slots=True)
class ReleaseDecision:
    verdict: Literal["ALLOW", "BLOCK"]
    reasons: tuple[str, ...]


def assess_release(evidence: ReleaseEvidence) -> ReleaseDecision:
    reasons = []
    if evidence.status != "APPROVED":
        reasons.append("Release status is not APPROVED.")
    count = evidence.critical_count
    if type(count) is not int or count < 0:
        reasons.append("Critical finding count is missing or invalid.")
    elif count:
        ticket = f" ({evidence.ticket})" if evidence.ticket else ""
        reasons.append(f"Critical findings: {count}{ticket}; production requires zero.")
    if reasons:
        return ReleaseDecision("BLOCK", tuple(reasons))
    return ReleaseDecision("ALLOW", ("Release is APPROVED and has zero critical findings.",))
