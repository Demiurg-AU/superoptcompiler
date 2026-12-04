import hashlib
import json
import os
import pathlib
import re
import subprocess

ROOT = pathlib.Path.cwd()

OUT = pathlib.Path(os.environ["EVIDENCE"])

BASE = pathlib.Path(os.environ["BASELINE"])

DRIVER = OUT/"sanitizer-driver"

report = {
    "project":"SuperOptCompiler",
    "version":"0.16.5",
    "architecture":"standalone",
    "canaries":[],
    "instrumentation":[],
    "native_checks":[],
    "failures":0,
    "full_memory_formal_proof":"NOT_IMPLEMENTED",
    "ubsan_scope":"C_TEST_HARNESS_ONLY",
    "global_target_110":"NOT_PROVEN",
    "production_release":"HOLD",
}


def save():

    (OUT/"report.json").write_text(
        json.dumps(report,indent=2)+"\n"
    )


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def execute(args,timeout=120):

    try:

        result = subprocess.run(
            list(map(str,args)),
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        return {
            "exit_code":result.returncode,
            "stdout":result.stdout,
            "stderr":result.stderr,
        }

    except subprocess.TimeoutExpired:

        return {
            "exit_code":None,
            "stdout":"",
            "stderr":"TIMEOUT",
        }


def require(args,name):

    result = execute(args)

    (OUT/f"{name}.log").write_text(
        json.dumps(result,indent=2)+"\n"
    )

    if result["exit_code"] != 0:

        raise RuntimeError(
            name+":"+result["stderr"]
        )

    return result


def build_driver():

    require([
        "clang-22",
        "-std=c17",
        "-O1",
        "-g",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fno-omit-frame-pointer",
        "-fsanitize=address,undefined",
        "-fno-sanitize-recover=all",
        ROOT/"benchmarks/sanitizer_heap.c",
        "-ldl",
        "-o",DRIVER,
    ],"driver-build")


def instrument_ir(original,directory):

    directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    text = original.read_text()

    # Normalize the target BEFORE ASan selects
    # its shadow-memory mapping.

    target_triple = (
        'target triple = "x86_64-pc-linux-gnu"'
    )

    triple_lines = [
        line for line in text.splitlines()
        if line.strip().startswith("target triple")
    ]

    if len(triple_lines) > 1:
        raise RuntimeError("MULTIPLE_TARGET_TRIPLES")

    original_triple = (
        triple_lines[0]
        if triple_lines
        else "ABSENT"
    )

    if triple_lines:

        text = text.replace(
            triple_lines[0],
            target_triple,
            1,
        )

    else:

        text = target_triple + "\n" + text

    target_report = {
        "original_target":original_triple,
        "normalized_target":target_triple,
        "original_sha256":sha(original),
        "stage":"BEFORE_ASAN",
    }

    (directory/"target-normalization.json").write_text(
        json.dumps(target_report,indent=2)+"\n"
    )

    print(
        "TARGET_NORMALIZED:",
        directory.name,
        original_triple,
        "->",
        target_triple,
        flush=True,
    )


    lines = []

    annotated = 0

    # Clang's ASan pipeline requires the
    # sanitize_address function attribute.

    for line in text.splitlines():

        if line.lstrip().startswith("define "):

            if "sanitize_address" not in line:

                match = re.search(
                    r"\{\s*$",line
                )

                if not match:
                    raise RuntimeError(
                        "UNSUPPORTED_FUNCTION_HEADER"
                    )

                pos = match.start()

                line = (
                    line[:pos].rstrip()
                    +" sanitize_address "
                    +line[pos:]
                )

            annotated += 1

        lines.append(line)

    if annotated == 0:

        raise RuntimeError(
            "NO_FUNCTIONS_ANNOTATED"
        )

    annotated_ir = directory/"annotated.ll"

    annotated_ir.write_text(
        "\n".join(lines)+"\n"
    )

    require([
        "opt-22",
        "-passes=verify",
        "-disable-output",
        annotated_ir,
    ],directory.name+"-ir-verify")

    # Generate instrumented IR explicitly,
    # rather than relying on a linker flag.

    instrumented = directory/"instrumented.ll"

    require([
        "opt-22",
        "-passes=asan",
        "-S",
        annotated_ir,
        "-o",instrumented,
    ],directory.name+"-asan-pass")

    transformed = instrumented.read_text()

    load_calls = len(re.findall(
        r"\bcall\b[^\n]*@__asan_(?:report_load|load)",
        transformed,
    ))

    store_calls = len(re.findall(
        r"\bcall\b[^\n]*@__asan_(?:report_store|store)",
        transformed,
    ))

    if load_calls+store_calls == 0:

        raise RuntimeError(
            "NO_ASAN_MEMORY_CHECKS_IN_IR"
        )

    binary = directory/"kernel.so"

    require([
        "clang-22",
        "-O0",
        "-g",
        "-shared",
        "-fPIC",
        instrumented,
        "-o",binary,
    ],directory.name+"-native-build")

    symbols = require([
        "nm","-D",binary,
    ],directory.name+"-symbols")

    if "__asan_" not in symbols["stdout"]:

        raise RuntimeError(
            "ASAN_RUNTIME_SYMBOLS_MISSING"
        )

    witness = {
        "name":directory.name,
        "source_ir_sha256":sha(original),
        "annotated_functions":annotated,
        "asan_load_calls":load_calls,
        "asan_store_calls":store_calls,
        "instrumented_ir_sha256":sha(instrumented),
        "binary_sha256":sha(binary),
        "verdict":"PASS",
    }

    report["instrumentation"].append(witness)

    print(
        json.dumps(witness),
        flush=True,
    )

    save()

    return binary


def canary(name,args,markers):

    result = execute(args)

    text = result["stderr"]

    matched = (
        result["exit_code"] not in (0,None)
        and all(marker in text for marker in markers)
    )

    item = {
        "name":name,
        "matched":matched,
        "result":result,
    }

    report["canaries"].append(item)

    print(
        name,
        "PASS" if matched else "FAIL",
        flush=True,
    )

    if not matched:

        report["failures"] += 1

    save()


try:

    print("=== SANITIZER TOOLCHAIN PREFLIGHT ===")

    build_driver()

    print("SANITIZER_DRIVER_BUILD: PASS")

    print("=== NEGATIVE SANITIZER CANARIES ===")

    bad_ir = OUT/"bad-load.ll"

    bad_ir.write_text(
        '''
target triple = "x86_64-pc-linux-gnu"

define i64 @bad_load(ptr %p) {
entry:
  %q = getelementptr i64, ptr %p, i64 1
  %v = load volatile i64, ptr %q, align 8
  ret i64 %v
}
'''.lstrip()
    )

    bad_binary = instrument_ir(
        bad_ir,
        OUT/"asan-canary",
    )

    canary(
        "llvm_ir_heap_out_of_bounds",
        [
            DRIVER,
            "asan-ir-canary",
            bad_binary,
        ],
        [
            "AddressSanitizer",
            "heap-buffer-overflow",
        ],
    )

    canary(
        "c_signed_integer_overflow",
        [
            DRIVER,
            "ubsan-canary",
        ],
        [
            "runtime error",
            "signed integer overflow",
        ],
    )

    if report["failures"]:

        raise RuntimeError(
            "SANITIZER_CANARY_GATE_FAILED"
        )

    print("SANITIZER_CANARIES: PASS")

    print("=== REAL KERNEL INSTRUMENTATION ===")

    libraries = {}

    for name,mode in [
        ("array","array64"),
        ("vector","vector32"),
    ]:

        previous = json.loads(
            (BASE/name/"report.json").read_text()
        )

        native = pathlib.Path(
            previous["native_binary"]
        )

        assert sha(native) == (
            previous["native_sha256"]
        )

        bindings = json.loads(
            (OUT/"kernel-ir-binding.json").read_text()
        )

        binding = bindings[name]

        if binding["verdict"] != "PASS":
            raise RuntimeError("IR_BINDING_NOT_VERIFIED")

        source = pathlib.Path(binding["source_ir"])

        if sha(source) != binding["source_ir_sha256"]:
            raise RuntimeError("SOURCE_IR_HASH_MISMATCH")

        if sha(native) != binding["original_binary_sha256"]:
            raise RuntimeError("NATIVE_HASH_MISMATCH")

        print(
            "VERIFIED_KERNEL_IR:",
            name,
            source,
            flush=True,
        )

        binary = instrument_ir(
            source,
            OUT/mode,
        )

        witness = report["instrumentation"][-1]

        if not witness["asan_load_calls"]:

            raise RuntimeError(
                "LOAD_INSTRUMENTATION_MISSING"
            )

        if not witness["asan_store_calls"]:

            raise RuntimeError(
                "STORE_INSTRUMENTATION_MISSING"
            )

        libraries[mode] = binary

    sizes = sorted(set([
        *range(0,40),
        63,64,65,
        127,128,129,
        255,256,257,
        511,512,513,
        1023,1024,1025,
        2047,2048,2049,
        4095,4096,4097,
        65535,65536,65537,
        1000000,
    ]))

    print("=== INSTRUMENTED NATIVE EXECUTION ===")

    for mode,binary in libraries.items():

        for n in sizes:

            result = execute([
                DRIVER,
                binary,
                mode,
                n,
            ])

            passed = (
                result["exit_code"] == 0
                and result["stdout"].startswith("PASS ")
                and not result["stderr"]
            )

            item = {
                "mode":mode,
                "size":n,
                "verdict":"PASS" if passed else "FAIL",
                "result":result,
            }

            report["native_checks"].append(item)

            if not passed:

                report["failures"] += 1

                print(
                    json.dumps(item),
                    flush=True,
                )

            save()

        print(
            mode,
            "CHECKS_COMPLETED:",
            len(sizes),
            flush=True,
        )

    report["native_checks_total"] = len(
        report["native_checks"]
    )

    report["native_checks_passed"] = sum(
        item["verdict"] == "PASS"
        for item in report["native_checks"]
    )

    report["native_elements_checked"] = sum(
        item["size"]
        for item in report["native_checks"]
        if item["verdict"] == "PASS"
    )

    report["canaries_passed"] = sum(
        item["matched"]
        for item in report["canaries"]
    )

    report["verdict"] = (
        "PASS_CORE_V0165_SANITIZERS"
        if (
            report["failures"] == 0
            and report["canaries_passed"] == 2
            and len(report["instrumentation"]) == 3
            and report["native_checks_passed"]
                == len(sizes)*2
        )
        else "HOLD_SANITIZER_ACCEPTANCE"
    )

except Exception as exc:

    report["error"] = repr(exc)

    report["verdict"] = (
        "HOLD_SANITIZER_INFRA_OR_ACCEPTANCE"
    )

save()

print("\n=== SANITIZER SUMMARY ===")

for key in [
    "native_checks_total",
    "native_checks_passed",
    "native_elements_checked",
    "canaries_passed",
    "failures",
    "ubsan_scope",
    "full_memory_formal_proof",
    "error",
    "verdict",
]:

    if key in report:

        print(key+":",report[key])

raise SystemExit(
    0 if report["verdict"] ==
    "PASS_CORE_V0165_SANITIZERS"
    else 3
)
