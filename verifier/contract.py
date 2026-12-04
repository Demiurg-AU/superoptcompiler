import re

TRIPLE = 'target triple = "x86_64-pc-linux-gnu"'

OLD_HEADER = "define i64 @superopt(i64 %x)"

NEW_HEADER = "define i64 @superopt(i64 noundef %x)"


def defined_input_contract(ir):

    if "\\n" in ir:
        raise ValueError("LITERAL_NEWLINE_ESCAPE")

    lines = ir.splitlines()

    triples = [
        line.strip()
        for line in lines
        if line.strip().startswith("target triple")
    ]

    if triples and triples != [TRIPLE]:
        raise ValueError("TARGET_CONTRACT_MISMATCH")

    body = "\n".join(
        line for line in lines
        if not line.strip().startswith("target triple")
    ).strip()

    if body.count(OLD_HEADER) == 1:

        body = body.replace(
            OLD_HEADER,
            NEW_HEADER,
            1,
        )

    elif body.count(NEW_HEADER) != 1:

        raise ValueError("FUNCTION_CONTRACT_MISMATCH")

    return TRIPLE + "\n\n" + body + "\n"
