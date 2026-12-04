import functools
import pathlib
import re
import subprocess
import tempfile

from superopt import (
    MASK, const, cost, verify,
    emit_llvm, optimize
)

from optimizer.cegis import synthesize
from optimizer.parametric import (
    synthesize_parameters
)

from verifier.ir_verify import verify_ir

CPU = "tigerlake"


def demanded_bits(node, width=64):

    op = node[0]

    if op == "var":
        return node

    if op == "const":
        return const(
            node[1] & ((1 << width)-1)
        )

    a, b = node[1:]

    if op == "and":

        if a[0] == "const":
            a, b = b, a

        if b[0] == "const":

            mask = b[1] & ((1 << width)-1)

            if mask == 0:
                return const(0)

            required = mask.bit_length()

            return (
                "and",
                demanded_bits(a, required),
                const(mask),
            )

    return (
        op,
        demanded_bits(a, width),
        demanded_bits(b, width),
    )


def normalize(source):

    candidate = optimize(
        demanded_bits(source)
    )

    if verify(source, candidate) != "PASS":
        return source

    if verify_ir(
        emit_llvm(source),
        emit_llvm(candidate)
    )["verdict"] != "PASS":
        return source

    return candidate


def run(args):

    return subprocess.run(
        [str(x) for x in args],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    ).stdout


@functools.lru_cache(maxsize=512)
def machine_cost(node):

    with tempfile.TemporaryDirectory(
        prefix="superopt-machine-"
    ) as tmp:

        directory = pathlib.Path(tmp)

        ll = directory / "kernel.ll"
        asm = directory / "kernel.s"
        obj = directory / "kernel.o"

        ll.write_text(
            'target triple = '
            '"x86_64-pc-linux-gnu"\n\n'
            + emit_llvm(node)
        )

        flags = [
            "-O3",
            f"-march={CPU}",
        ]

        run([
            "clang-22", *flags,
            "-S", ll, "-o", asm
        ])

        run([
            "clang-22", *flags,
            "-c", ll, "-o", obj
        ])

        assembly = asm.read_text()

        body = []

        in_function = False

        for line in assembly.splitlines():

            if re.match(
                r"^superopt:", line
            ):
                in_function = True
                continue

            if not in_function:
                continue

            text = line.split("#", 1)[0].strip()

            if not text:
                continue

            if text.startswith(
                (".", "#")
            ):
                continue

            if text.startswith("ret"):
                break

            body.append(text)

        mca_input = directory / "mca.s"

        mca_input.write_text(
            ".text\n"
            + "\n".join(body)
            + "\n"
        )

        throughput = 0.0
        uops = 0

        if body:

            mca = run([
                "llvm-mca-22",
                f"-mcpu={CPU}",
                "-iterations=100",
                mca_input,
            ])

            t = re.search(
                r"Block RThroughput:\s*"
                r"([0-9.]+)",
                mca
            )

            u = re.search(
                r"Total uOps:\s*(\d+)",
                mca
            )

            if not t or not u:
                raise RuntimeError(
                    "MCA_OUTPUT_UNSUPPORTED"
                )

            throughput = float(t.group(1))
            uops = int(u.group(1))/100

        disassembly = run([
            "llvm-objdump-22",
            "--disassemble-symbols=superopt",
            obj
        ])

        size = 0

        for line in disassembly.splitlines():

            match = re.match(
                r"^\s*[0-9a-f]+:\s+"
                r"((?:[0-9a-f]{2}\s+)+)",
                line,
                re.I
            )

            if match:
                size += len(
                    match.group(1).split()
                )

        if size == 0:
            raise RuntimeError(
                "MACHINE_SIZE_NOT_MEASURED"
            )

        return {
            "cpu": CPU,
            "instructions_without_ret":
                len(body),
            "code_bytes": size,
            "estimated_throughput_cycles":
                throughput,
            "estimated_uops": uops,
            "assembly": body,
            "ast_operations": cost(node),
        }


def rank(metrics):

    return (
        metrics["estimated_throughput_cycles"],
        metrics["estimated_uops"],
        metrics["code_bytes"],
        metrics["ast_operations"],
    )


def machine_optimize(source):

    enumerated, enum_trace = synthesize(source)

    parametric, param_trace = (
        synthesize_parameters(source)
    )

    candidates = [
        source,
        enumerated,
        parametric,
        normalize(enumerated),
        normalize(parametric),
    ]

    accepted = []
    rejected = []
    seen = set()

    baseline_metrics = machine_cost(source)

    for candidate in candidates:

        if candidate in seen:
            continue

        seen.add(candidate)

        if verify(
            source, candidate
        ) != "PASS":

            rejected.append({
                "candidate": candidate,
                "reason": "AST_NOT_VERIFIED",
            })
            continue

        if verify_ir(
            emit_llvm(source),
            emit_llvm(candidate)
        )["verdict"] != "PASS":

            rejected.append({
                "candidate": candidate,
                "reason": "IR_NOT_VERIFIED",
            })
            continue

        try:

            metrics = machine_cost(candidate)

        except (
            OSError,
            subprocess.SubprocessError,
            RuntimeError,
        ) as exc:

            rejected.append({
                "candidate": candidate,
                "reason": str(exc),
            })
            continue

        accepted.append({
            "candidate": candidate,
            "metrics": metrics,
            "verification": "PASS",
        })

    if not accepted:
        raise RuntimeError(
            "NO_VERIFIED_CANDIDATE"
        )

    best = min(
        accepted,
        key=lambda item: rank(
            item["metrics"]
        )
    )

    return best["candidate"], {
        "baseline": baseline_metrics,
        "selected": best["metrics"],
        "candidates": accepted,
        "rejected": rejected,
        "estimated_improvement": (
            rank(best["metrics"])
            < rank(baseline_metrics)
        ),
        "enumeration_generated":
            enum_trace["generated"],
        "parametric_solver_calls":
            param_trace["solver_calls"],
        "performance_claim":
            "MODEL_ESTIMATE_ONLY",
    }
