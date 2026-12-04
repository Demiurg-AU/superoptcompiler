import re

WIDTHS = {8,16,32,64}

OPS = {
    "add":"+",
    "sub":"-",
    "mul":"*",
    "and":"&",
    "or":"|",
    "xor":"^",
}

VALUE = r"(?:%[-\w.$]+|-?\d+)"

FUNCTION = re.compile(
    r"define\s+([^{}@]*?)"
    r"@([-\w.$]+)\s*"
    r"\(([^()]*)\)"
    r"([^{}]*)\{([^{}]*)\}",
    re.S,
)

TRIPLE = 'target triple = "x86_64-pc-linux-gnu"'


def extract(text):

    for match in FUNCTION.finditer(text):

        header,name,args,attrs,body = match.groups()

        yield {
            "header":header.strip(),
            "name":name,
            "args":args,
            "attrs":attrs,
            "body":body,
        }


def translate(function):

    match = re.search(
        r"\bi(\d+)$",
        function["header"],
    )

    if not match:
        raise ValueError("RETURN_TYPE")

    width = int(match.group(1))

    if width not in WIDTHS:
        raise ValueError("INTEGER_WIDTH")

    typ = f"i{width}"

    mask = (1 << width)-1

    args = [
        a.strip()
        for a in function["args"].split(",")
    ]

    if not 1 <= len(args) <= 3:
        raise ValueError("ARITY")

    parameters = ("x","y","z")[:len(args)]

    registers = {}

    signature = []

    for index,(argument,name) in enumerate(
        zip(args,parameters)
    ):

        if not re.match(
            rf"^{typ}\b",
            argument,
        ):
            raise ValueError("ARGUMENT_TYPE")

        # Accept only explicitly supported
        # attributes. Never silently drop
        # semantic restrictions such as range.

        argument = argument[len(typ):].strip()

        tokens = argument.split()

        original = None

        if tokens and tokens[-1].startswith("%"):
            original = tokens.pop()

        for token in tokens:

            if token not in {
                "noundef",
                "zeroext",
                "signext",
            }:
                raise ValueError(
                    "ARGUMENT_ATTRIBUTE"
                )

        # Anonymous arguments are numbered
        # by LLVM. Ambiguous forms are rejected
        # later by register and LLVM validation.

        if original is None:
            original = f"%{index}"

        if original in registers:
            raise ValueError("ARGUMENT_DUPLICATE")

        registers[original] = (
            name,f"%arg{index}"
        )

        signature.append(
            f"{typ} noundef %arg{index}"
        )

    lines = []

    result = None

    def lookup(token):

        if token.startswith("%"):

            if token not in registers:
                raise ValueError("UNKNOWN_REGISTER")

            return registers[token]

        number = int(token)

        if not -(1 << (width-1)) <= number <= mask:
            raise ValueError("CONSTANT_RANGE")

        number &= mask

        return str(number),str(number)

    counter = 0

    label_seen = False

    for raw in function["body"].splitlines():

        line = raw.split(";",1)[0].strip()

        if not line:
            continue

        if re.fullmatch(
            r"[-\w.$]+:",
            line,
        ):

            if label_seen or lines:
                raise ValueError("MULTIPLE_BLOCKS")

            label_seen = True
            continue

        if result is not None:
            raise ValueError("AFTER_RETURN")

        ret = re.fullmatch(
            rf"ret {typ} ({VALUE})",
            line,
        )

        if ret:

            expression,operand = lookup(
                ret.group(1)
            )

            result = expression

            lines.append(
                f"ret {typ} {operand}"
            )

            continue

        operation = re.fullmatch(
            rf"(%[-\w.$]+)\s*=\s*"
            rf"(add|sub|mul|and|or|xor)\s+"
            rf"{typ}\s+({VALUE}),\s*({VALUE})",
            line,
        )

        if not operation:
            raise ValueError("INSTRUCTION")

        register,op,left,right = operation.groups()

        if register in registers:
            raise ValueError("SSA_DUPLICATE")

        lexpr,lvalue = lookup(left)

        rexpr,rvalue = lookup(right)

        expression = (
            f"({lexpr}{OPS[op]}{rexpr})"
        )

        if len(expression) > 2048:
            raise ValueError("EXPRESSION_LIMIT")

        counter += 1

        if counter > 32:
            raise ValueError("INSTRUCTION_LIMIT")

        renamed = f"%v{counter}"

        lines.append(
            f"{renamed} = {op} "
            f"{typ} {lvalue}, {rvalue}"
        )

        registers[register] = (
            expression,renamed
        )

    if result is None:
        raise ValueError("NO_RETURN")

    if counter == 0:
        raise ValueError("TRIVIAL_FUNCTION")

    llvm = (
        TRIPLE+"\n\n"
        f"define {typ} @superopt("
        +", ".join(signature)
        +") {\nentry:\n  "
        +"\n  ".join(lines)
        +"\n}\n"
    )

    return {
        "width":width,
        "expression":result,
        "parameters":parameters,
        "reference_llvm":llvm,
    }
