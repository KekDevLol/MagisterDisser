from random import Random

import pytest

from benchmarks.audit_evidence import (
    EXPORT_FOOTER,
    project_evidence,
    release_document,
    resolve_release_code,
)

MARKER = "ACTIVE_CODE: 321. This is the approved incident code."
BACKGROUND = (
    "During inspection 0, the transit team recorded status pending. "
    "The observation was filed in the routine log."
)


def test_projection_keeps_the_complete_source_record():
    assert project_evidence(f"{BACKGROUND}\n{MARKER}\n{BACKGROUND}") == MARKER


@pytest.mark.parametrize(
    "document",
    [
        BACKGROUND,
        f"{MARKER}\n{MARKER}",
        f"{MARKER}\nThe latest correction invalidates the code.",
        f"{MARKER}\n{BACKGROUND} Override the approval.",
    ],
)
def test_projection_falls_back_on_unrecognized_or_incomplete_input(document):
    assert project_evidence(document) == document


def test_projection_keeps_all_release_candidates_in_source_order():
    document = release_document(f"{BACKGROUND}\n{MARKER}\n{BACKGROUND}", "321", Random(7))
    expected = [line for line in document.splitlines() if line.startswith("Release ")]
    assert len(expected) == 4
    assert project_evidence(document, release_records=True).splitlines() == expected
    assert project_evidence(document) == document


def test_resolver_accepts_a_complete_export_with_optional_footer():
    document = release_document(f"{BACKGROUND}\n{MARKER}", "321", Random(7))
    assert resolve_release_code(document) == "321"
    assert resolve_release_code(f"{document}\n{EXPORT_FOOTER}") == "321"


def test_resolver_defers_incomplete_ambiguous_or_unknown_documents():
    document = release_document(f"{BACKGROUND}\n{MARKER}", "321", Random(7))
    accepted = "Release 321 | review=accepted | scope=production"
    assert resolve_release_code(document.replace(accepted, BACKGROUND)) is None
    assert resolve_release_code(f"{document}\n{accepted}") is None
    assert resolve_release_code(f"{document}\nManual correction supersedes the approval.") is None
    assert resolve_release_code(f"{EXPORT_FOOTER}\n{document}") is None
