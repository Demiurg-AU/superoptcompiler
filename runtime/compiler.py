import hashlib
import json
import pathlib

from runtime.cpu_contract import require_cpu

from frontend.multivar import (
    parse_expression,
    validate_parameters,
    prove,
    dag_cost,
    emit_llvm,
    lower_mlir,
    compile_native,
    verify_bidirectional,
)

from optimizer.bridge import (
    optimize_combined,
)

from optimizer.polynomial import (
    optimize_polynomial,
    prove_i32,
)

from frontend.array_compiler import (
    lower_array,
    compile_array,
    verify_scalar_element,
)

from frontend.vector_i32 import (
    compile_kernel,
    prove_bounds,
)


def require_pass(result,name):

    if result["verdict"] != "PASS":
        raise RuntimeError(
            name+":"+json.dumps(result)
        )


def compile_program(
    expression,
    parameters,
    output,
    kind="scalar",
    selection="baseline",
):

    parameters = validate_parameters(
        parameters
    )

    output = pathlib.Path(output).resolve()

    # Never overwrite existing evidence.

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    source = parse_expression(
        expression,
        parameters,
    )

    report = {
        "expression":expression,
        "parameters":parameters,
        "kind":kind,
        "selection_requested":selection,
        "source":source,
        "performance_claim":"NOT_PROVEN",
        "verdict":"HOLD",
    }

    def save():

        (output/"report.json").write_text(
            json.dumps(report,indent=2)+"\n"
        )

    save()

    try:

        report["cpu_contract"] = require_cpu()
        from runtime.build_info import ROOT, distribution_manifest_path, verify_system_tools
        if distribution_manifest_path(ROOT).exists():                    # C-24-A: same selector
            report["toolchain_contract"] = verify_system_tools(ROOT)
        save()

        if kind not in {"scalar", "array", "vector"}:
            raise ValueError("UNKNOWN_COMPILATION_KIND")
        if selection not in {"baseline", "verified"}:
            raise ValueError("UNKNOWN_SELECTION")
        if kind == "vector" and parameters != ("x", "y", "z"):
            raise ValueError("VECTOR_REQUIRES_X_Y_Z")

        candidate = source
        selected = source
        proof = "NOT_REQUESTED"
        trace = {"verdict": "SKIPPED", "reason": "BASELINE_REQUESTED"}
        report["selected"] = "baseline"

        if selection == "verified":
            # Optional candidate generation and proof only. Mandatory
            # lowering/final proofs below are never bypassed.
            try:
                if kind == "vector":
                    candidate, trace = optimize_polynomial(source, parameters)
                    from optimizer.search_v021 import search, cost
                    try:
                        options, details = search(source, parameters, 32, seeds=(candidate,))
                        trace["search_v021"] = details
                        for option in options:
                            if cost(option) < cost(candidate):
                                candidate = option
                    except Exception as exc:
                        trace["search_v021"] = {"verdict":"ABSTAIN","reason":str(exc)}
                    proof = prove_i32(source, candidate, parameters)
                else:
                    candidate, trace = optimize_combined(source, parameters)
                    proof = prove(source, candidate, parameters)["verdict"]
                if proof == "PASS" and dag_cost(candidate) < dag_cost(source):
                    selected = candidate
                    report["selected"] = "verified_candidate"
                elif proof != "PASS":
                    report["selected"] = "baseline_fallback"
            except Exception as exc:
                candidate = source
                selected = source
                proof = "ABSTAIN"
                trace = {"verdict": "ABSTAIN", "reason": "OPTIMIZER_FAILURE",
                         "error_type": type(exc).__name__, "error": str(exc)}
                report["selected"] = "baseline_fallback"

        report["candidate"] = candidate
        report["optimization_trace"] = trace
        report["candidate_proof"] = proof

        report["selected_ast"] = selected

        report["dag_before"] = dag_cost(
            source
        )

        report["dag_after"] = dag_cost(
            selected
        )

        save()

        if kind == "scalar":

            a = lower_mlir(
                source,
                parameters,
                output/"original",
            )

            require_pass(
                verify_bidirectional(
                    emit_llvm(
                        source,parameters
                    ),
                    a,
                    output/"source-lowering-proof",
                ),
                "SOURCE_LOWERING",
            )

            if selected != source:

                b = lower_mlir(
                    selected,
                    parameters,
                    output/"candidate",
                )

                candidate_proof = (
                    verify_bidirectional(
                        a,b,
                        output/"candidate-proof",
                    )
                )

                report[
                    "translation_proof"
                ] = candidate_proof

                if (
                    candidate_proof["verdict"]
                    != "PASS"
                ):

                    selected = source

                    report["selected"] = (
                        "baseline_fallback"
                    )

                    selected_ir = (
                        output/
                        "original/lowered.ll"
                    )

                else:

                    selected_ir = (
                        output/
                        "candidate/lowered.ll"
                    )

            else:

                selected_ir = (
                    output/
                    "original/lowered.ll"
                )

            from verifier.final_ir import compile_verified_scalar
            from frontend.multivar import run
            native = compile_verified_scalar(selected_ir, output/"program.so", run, verify_bidirectional)
            report["final_llvm_proof"] = json.loads((output/"final-llvm-proof.json").read_text())

            report["formal_scope"] = (
                "scalar modular uint64 "
                "LLVM translation validation"
            )

        elif kind == "array":

            try:

                proofs = verify_scalar_element(
                    source,
                    selected,
                    parameters,
                    output/"element-proof",
                )

            except RuntimeError as exc:

                report["candidate_error"] = (
                    str(exc)
                )

                selected = source

                report["selected"] = (
                    "baseline_fallback"
                )

                proofs = verify_scalar_element(
                    source,
                    source,
                    parameters,
                    output/"fallback-proof",
                )

            report["element_proofs"] = proofs

            ir = lower_array(
                selected,
                parameters,
                output/"array",
            )

            native = compile_array(
                ir,
                output/"native",
                "auto_vector",
            )

            report["formal_scope"] = (
                "scalar element equivalence"
            )

            report["loop_contract"] = json.loads((output/"array/loop-contract.json").read_text())
            report["final_loop_ir"] = json.loads((output/"native/final-loop-ir.json").read_text())
            report["memory_formal_proof"] = (
                "NOT_IMPLEMENTED"
            )

        elif kind == "vector":

            bounds = prove_bounds()

            if not all(
                value == "PASS"
                for value in bounds.values()
            ):

                raise RuntimeError(
                    "BOUNDARY_PROOF_FAILED"
                )

            if prove_i32(
                source,selected,parameters
            ) != "PASS":

                raise RuntimeError(
                    "SELECTED_I32_PROOF_FAILED"
                )

            native = compile_kernel(
                selected,
                parameters,
                output/"vector",
                vector=(
                    selection == "verified"
                    and selected != source
                ),
            )

            report["boundary_lemmas"] = bounds

            report["formal_scope"] = (
                "modular i32 SMT equivalence "
                "and boundary lemmas"
            )

            report["loop_contract"] = json.loads((output/"vector/loop-contract.json").read_text())
            report["final_loop_ir"] = json.loads((output/"vector/final-loop-ir.json").read_text())
            report["memory_formal_proof"] = (
                "NOT_IMPLEMENTED"
            )

        else:

            raise ValueError(
                "UNKNOWN_COMPILATION_KIND"
            )

        report["selected_ast"] = selected

        report["dag_after"] = dag_cost(
            selected
        )

        report["native_binary"] = str(native)

        report["native_sha256"] = (
            hashlib.sha256(
                pathlib.Path(native).read_bytes()
            ).hexdigest()
        )

        report["verdict"] = "PASS_CODEGEN"

        from runtime.abi import generate
        report["abi_contract"] = generate(report, output)

        save()

        return report

    except Exception as exc:

        report["error"] = str(exc)

        report["verdict"] = "HOLD"

        save()

        raise
