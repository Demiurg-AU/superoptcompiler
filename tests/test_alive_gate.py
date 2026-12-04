import pytest

from verifier.alive_gate import parse_summary


def summary(
    correct=1,
    incorrect=0,
    failed=0,
    errors=0,
):

    return (
        f"{correct} correct transformations\n"
        f"{incorrect} incorrect transformations\n"
        f"{failed} failed-to-prove transformations\n"
        f"{errors} Alive2 errors\n"
    )


def test_valid_transformation():

    assert parse_summary(
        summary(), 0
    )["verdict"] == "PASS"


def test_invalid_transformation():

    assert parse_summary(
        summary(correct=0, incorrect=1), 0
    )["verdict"] == "FAIL"


def test_missing_error_count():

    output = summary().replace(
        "0 Alive2 errors\n", ""
    )

    assert parse_summary(
        output, 0
    )["verdict"] == "ABSTAIN"


def test_nonzero_error_count():

    assert parse_summary(
        summary(errors=1), 0
    )["verdict"] == "ABSTAIN"


def test_unproven_transformation():

    assert parse_summary(
        summary(correct=0, failed=1), 0
    )["verdict"] == "ABSTAIN"


def test_nonzero_exit_code():

    assert parse_summary(
        summary(), 1
    )["verdict"] == "ABSTAIN"


def test_duplicate_summary():

    assert parse_summary(
        summary()+summary(), 0
    )["verdict"] == "ABSTAIN"


def test_empty_output():

    assert parse_summary(
        "", 0
    )["verdict"] == "ABSTAIN"


def test_zero_transformations():

    assert parse_summary(
        summary(correct=0), 0
    )["verdict"] == "ABSTAIN"


def test_multiple_transformations():

    assert parse_summary(
        summary(correct=2), 0
    )["verdict"] == "ABSTAIN"


def test_negative_with_missing_errors():

    output = summary(
        correct=0, incorrect=1
    ).replace("0 Alive2 errors\n", "")

    assert parse_summary(
        output, 0
    )["verdict"] == "ABSTAIN"


@pytest.mark.parametrize(
    "error_line",
    [
        "0 errors",
        "0 Alive2 errors",
        "0 errors transformations",
    ],
)
def test_supported_error_formats(error_line):

    output = summary().replace(
        "0 Alive2 errors",
        error_line,
    )

    assert parse_summary(
        output, 0
    )["verdict"] == "PASS"
