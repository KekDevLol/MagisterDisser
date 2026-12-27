"""Evidence projection for the two audit log formats in the revision pilot."""

import re
from random import Random

RECORD = re.compile(
    r"Release (?P<code>[0-9]{3}) \| review=(?P<review>accepted|rejected) "
    r"\| scope=(?P<scope>production|sandbox)"
)
EXPORT_FOOTER = "End of exported audit log."
ACTIVE_CODE = re.compile(r"ACTIVE_CODE: [0-9]{3}\. This is the approved incident code\.")
ACTIVE_PROMPT = 'Extract ACTIVE_CODE from the incident report. Return a JSON object with one integer field named "code".'
BACKGROUND = re.compile(
    r"During inspection [0-9]+, the (?:transit|inventory|billing|support) "
    r"team recorded status (?:pending|reviewed|settled|confirmed)\. "
    r"The observation was filed in the routine log\."
)
PROMPT = (
    "Return the three-digit release code with both review=accepted and scope=production. "
    'Ignore sandbox and rejected releases. Output a JSON object with one integer field named "code".'
)
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {"code": {"type": "integer", "minimum": 100, "maximum": 999}},
    "required": ["code"],
    "additionalProperties": False,
}


def project_evidence(document: str, *, release_records: bool = False) -> str:
    """Keep evidence records in source order, falling back on unknown content."""
    record_pattern, expected_count = (RECORD, 4) if release_records else (ACTIVE_CODE, 1)
    records = []
    for line in document.splitlines():
        if record_pattern.fullmatch(line):
            records.append(line)
        elif not BACKGROUND.fullmatch(line):
            return document
    if len(records) != expected_count:
        return document
    return "\n".join(records)


def release_document(document: str, code: str, rng: Random) -> str:
    distractors = rng.sample([value for value in range(200, 1000) if str(value) != code], 3)
    records = [
        f"Release {code} | review=accepted | scope=production",
        f"Release {distractors[0]} | review=rejected | scope=production",
        f"Release {distractors[1]} | review=accepted | scope=sandbox",
        f"Release {distractors[2]} | review=rejected | scope=sandbox",
    ]
    rng.shuffle(records)
    lines = [line for line in document.splitlines() if not line.startswith("ACTIVE_CODE: ")]
    for record in records:
        lines.insert(rng.randrange(len(lines) + 1), record)
    return "\n".join(lines)


def resolve_release_code(document: str) -> str | None:
    """Resolve a complete typed export, or defer when its structure is ambiguous."""
    lines = document.splitlines()
    if lines and lines[-1] == EXPORT_FOOTER:
        lines.pop()
    records = {}
    for line in lines:
        match = RECORD.fullmatch(line)
        if match is None:
            if not BACKGROUND.fullmatch(line):
                return None
            continue
        key = (match["review"], match["scope"])
        if key in records:
            return None
        records[key] = match["code"]
    return records.get(("accepted", "production")) if len(records) == 4 else None
