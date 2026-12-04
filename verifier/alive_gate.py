import os
import pathlib
import re
import subprocess


PATTERNS = {
    "correct":
        r"^\s*(\d+)\s+correct transformations?\s*$",

    "incorrect":
        r"^\s*(\d+)\s+incorrect transformations?\s*$",

    "failed-to-prove":
        r"^\s*(\d+)\s+failed-to-prove transformations?\s*$",

    "errors":
        r"^\s*(\d+)\s+(?:Alive2\s+)?errors?"
        r"(?:\s+transformations?)?\s*$",
}


def parse_summary(output, exit_code):

    fields = {}

    for name, pattern in PATTERNS.items():

        matches = re.findall(
            pattern,
            output,
            re.MULTILINE | re.IGNORECASE,
        )

        fields[name] = (
            int(matches[0])
            if len(matches) == 1
            else None
        )

    verdict = "ABSTAIN"

    if any(v is None for v in fields.values()):

        reason = "MISSING_OR_AMBIGUOUS_SUMMARY"

    elif fields["errors"] != 0:

        reason = "ALIVE2_REPORTED_ERRORS"

    elif fields["incorrect"] > 0:

        verdict = "FAIL"
        reason = "INCORRECT_TRANSFORMATION"

    elif (
        exit_code == 0
        and fields["correct"] == 1
        and fields["incorrect"] == 0
        and fields["failed-to-prove"] == 0
    ):

        verdict = "PASS"
        reason = "VERIFIED_TRANSFORMATION"

    else:

        reason = "PROOF_NOT_ESTABLISHED"

    return {
        "verdict": verdict,
        "reason": reason,
        "exit_code": exit_code,
        "summary": fields,
    }


def verify_alive(source, target, directory):

    directory = pathlib.Path(directory)

    directory.mkdir(
        parents=True, exist_ok=True
    )

    a = directory / "source.ll"
    b = directory / "target.ll"

    a.write_text(source)
    b.write_text(target)

    binary = os.environ.get("ALIVE")

    if not binary:

        return {
            "verdict": "ABSTAIN",
            "reason": "ALIVE2_NOT_CONFIGURED",
        }

    try:

        run = subprocess.run(
            [
                binary,
                "--smt-to=10000",
                str(a),
                str(b),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )

    except (
        OSError,
        subprocess.TimeoutExpired,
    ) as exc:

        return {
            "verdict": "ABSTAIN",
            "reason": str(exc),
        }

    output = run.stdout + "\n" + run.stderr

    (directory / "alive-tv.log").write_text(
        output
    )

    return parse_summary(
        output, run.returncode
    )
