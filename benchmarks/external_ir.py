import re
from benchmarks.import_contract import check_header, strip_comments
import hashlib
import pathlib

OPERATORS = {
    "add":"+",
    "sub":"-",
    "mul":"*",
    "and":"&",
    "or":"|",
    "xor":"^",
}

VALUE = r"(?:%[-\w.$]+|-?\d+)"

FUNCTION = re.compile(
    r"^[ \t]*define\s+([^{}@]*?)"
    r"@([-\w.$]+)\s*"
    r"\(([^()]*)\)"
    r"([^{}]*)\{([^{}]*)\}",
    re.S | re.M,
)


def extract_functions(text):

    for match in FUNCTION.finditer(strip_comments(text)):

        return_type,name,args,attrs,body = (
            match.groups()
        )

        yield {
            "return_type":return_type.strip(),
            "name":name,
            "arguments":args,
            "attributes":attrs,
            "body":body,
        }


def translate(function):

    if function["return_type"] != "i64":
        raise ValueError("UNSUPPORTED_RETURN_TYPE")

    check_header(function["return_type"], function["attributes"], 64)

    arguments = [
        item.strip()
        for item in function["arguments"].split(",")
    ]

    if not 1 <= len(arguments) <= 3:
        raise ValueError("UNSUPPORTED_PARAMETER_COUNT")

    names = ("x","y","z")[:len(arguments)]

    registers = {}

    for name,argument in zip(names,arguments):

        match = re.fullmatch(
            r"i64\s+(?:noundef\s+)?"
            r"(%[-\w.$]+)",
            argument,
        )

        if not match:
            raise ValueError("UNSUPPORTED_ARGUMENT")

        if match.group(1) in registers:
            raise ValueError("DUPLICATE_ARGUMENT")
        registers[match.group(1)] = name

    instructions = []

    returned = None
    label_seen = False

    def value(token):

        if token.startswith("%"):

            if token not in registers:
                raise ValueError("UNKNOWN_REGISTER")

            return registers[token]

        number = int(token)
        if not -(1 << 63) <= number < (1 << 64):
            raise ValueError("CONSTANT_RANGE")
        return str(number & ((1 << 64)-1))

    for raw in function["body"].splitlines():

        line = raw.split(";",1)[0].strip()

        if not line:
            continue

        if line == "entry:":
            if label_seen or instructions:
                raise ValueError("MULTIPLE_BLOCKS")
            label_seen = True
            continue

        if returned is not None:
            raise ValueError("EXTRA_INSTRUCTIONS")

        ret = re.fullmatch(
            rf"ret i64 ({VALUE})",
            line,
        )

        if ret:

            returned = value(ret.group(1))
            instructions.append(line)
            continue

        match = re.fullmatch(
            rf"(%[-\w.$]+)\s*=\s*"
            rf"(add|sub|mul|and|or|xor)\s+"
            rf"i64\s+({VALUE}),\s*({VALUE})",
            line,
        )

        if not match:
            raise ValueError("UNSUPPORTED_INSTRUCTION")

        register,op,left,right = match.groups()

        if register in registers:
            raise ValueError("DUPLICATE_REGISTER")

        expression = (
            f"({value(left)}"
            f"{OPERATORS[op]}"
            f"{value(right)})"
        )

        if len(expression) > 2048:
            raise ValueError("EXPRESSION_LIMIT")

        registers[register] = expression

        instructions.append(line)

        if len(instructions) > 32:
            raise ValueError("INSTRUCTION_LIMIT")

    if returned is None:
        raise ValueError("MISSING_RETURN")

    if not any(
        name in returned
        for name in names
    ):
        raise ValueError("CONSTANT_RESULT")

    if not any(
        op in returned
        for op in OPERATORS.values()
    ):
        raise ValueError("TRIVIAL_RESULT")

    # The standalone reference uses the exact original
    # supported instructions, not the translated AST.
    # Both sides have an explicit defined-input contract.

    signature = []

    for argument in arguments:

        match = re.search(
            r"(%[-\w.$]+)$",
            argument,
        )

        signature.append(
            "i64 noundef "+match.group(1)
        )

    llvm = (
        'target triple = "x86_64-pc-linux-gnu"\n\n'
        "define i64 @superopt("
        + ", ".join(signature)
        + ") {\nentry:\n  "
        + "\n  ".join(instructions)
        + "\n}\n"
    )

    return returned,names,llvm
