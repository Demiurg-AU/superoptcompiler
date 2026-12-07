# SuperOptCompiler P7 candidate

This standalone 0.24.0 P7 candidate is for review. Production HOLD; independent external review PENDING. GNN_MCTS FROZEN; ALISA_INTEGRATION NO; HERMES_INTEGRATION NO. See evidence/p7/CANDIDATE_PROVENANCE.json for the actual candidate identity, rather than treating inherited DISTRIBUTION.json as a new build claim.

## Quick Start

From the isolated source root with its existing offline prerequisites:

```sh
./superoptc compile '(x+y)*z' --params x,y,z --kind scalar --output build/my-kernel
cat build/my-kernel/kernel.abi.json
bash scripts/build_interop.sh build/my-kernel build/my-adapter
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1
export SUPEROPT_ADAPTER="$PWD/build/my-adapter/libsuperopt_adapter.so"
# Copy the digest from the trusted compile report/header, not an untrusted download.
DIGEST=$(sed -n 's/^#define SUPEROPT_KERNEL_SHA256 "\(.*\)"/\1/p' build/my-kernel/kernel.h)
printf '1 2 3\n' | build/my-adapter/client-c "$PWD/build/my-kernel/program.so" "$DIGEST" 1
```

Expected output: `9`. The output directory must be new. A report must say PASS_CODEGEN before using its artifact. Headers and ABI JSON are generated for scalar, array and vector kinds. Only scalar adapters have multilingual execution evidence.

## Public API

`runtime.compiler.compile_program(expression, parameters, output, kind="scalar", selection="baseline")` accepts an arithmetic expression and a tuple of parameter names, creates artifacts in the output directory, and returns a report. Kinds are scalar (uint64), array (uint64) and vector (uint32). `selection="verified"` enables verified selection. Inspect verdict, native_binary, native_sha256, proof fields and abi_contract; compilation can reject unsupported syntax or fail a proof. Integer arithmetic wraps modulo the element width.

`runtime.abi.generate(report, directory)` verifies the successful report, optimized IR digest/signature and binary digest/exports before writing kernel.h and kernel.abi.json. Reports are trusted build inputs, not authenticated certificates.

`runtime.abi.open_scalar(path, trusted_digest, arity, abi_version)` checks ABI version, CPU and sealed binary bytes and returns a ctypes callable. Arity must come from the trusted generated contract: a digest alone cannot identify a function signature. Use `runtime.abi.call_scalar(fn, values)` for checked Python inputs (exact count, Python integers in [0, 2^64)). Do not directly invoke the unchecked ctypes callable on unvalidated inputs.

The C adapter in runtime/interop.h binds digest and argument count at build time using kernel.h. `so_open(path, digest, abi, &handle)` clears the output handle and checks ABI, digest, CPU and artifact. `so_call(handle, values, count, &result)` checks pointers/count and executes the scalar function. `so_close(handle)` releases ownership; NULL is accepted. Handles are opaque; never forge, reuse after close, or close twice. Callers own argument/result storage. Numeric results are separate from status codes.

Raw scalar export: `uint64_t superopt(uint64_t, ...)`, with the exact fixed declaration in kernel.h. Raw array/vector export: `void _mlir_ciface_kernel(...)`, taking pointers to generated rank-one memref descriptors, inputs followed by output. Caller retains allocations. Buffers must have equal lengths, stride 1, offset 0, natural element alignment, correct dtype and valid allocation bounds; output must be writable and disjoint from inputs. No concurrent mutation/resize. Inputs may alias. See generated contract for length/byte limits. Raw exports do not validate arbitrary foreign pointers. Use existing Python buffer wrappers for checked arrays. Scalar tests do not establish array FFI interoperability.

## Language examples

All examples in examples/interop consume lines of three uint64 decimals and print one result per line. All call the same adapter and the same artifact; none rebuilds a language-specific kernel.

```sh
printf '1 2 3\n' | build/my-adapter/client-c "$PWD/build/my-kernel/program.so" "$DIGEST" 1
printf '1 2 3\n' | build/my-adapter/client-cpp "$PWD/build/my-kernel/program.so" "$DIGEST" 1
printf '1 2 3\n' | .venv/bin/python examples/interop/client.py "$PWD/build/my-kernel/program.so" "$DIGEST" 1
printf '1 2 3\n' | build/my-adapter/client-rust "$PWD/build/my-kernel/program.so" "$DIGEST" 1
printf '1 2 3\n' | build/my-adapter/client-go "$PWD/build/my-kernel/program.so" "$DIGEST" 1
```

The build script builds C/C++ and builds Rust/Go only if their tools exist. Missing tools mean ABSTAIN. No system package installation is required or attempted by these instructions. Go requires cgo and a native C compiler; its build uses GOPROXY=off. The historical four executed languages each passed 1005 cases; consult INTEROPERABILITY_RESUME.json for Go's actual status.

## CPython embedding and concurrency

The adapter links the system `python3-config --embed --ldflags` library and compiles with its matching headers. It is not a standalone dependency-free C runtime. runtime.abi and its imports must be available on a trusted Python module path, and the Python library/stdlib must match the embedding build. Do not mix incompatible Python versions in a process. The adapter is itself trusted code; the artifact is checked against the trusted header digest.

Call so_open on one initialization thread before creating application workers. If Python is absent, it initializes CPython and releases the initial GIL; if Python is already initialized, the host owns interpreter lifetime. Each operation acquires the GIL using PyGILState_Ensure. Only the main interpreter is supported; subinterpreters, concurrent first initialization and interpreter finalization are outside the contract. Never call Py_Finalize while handles or adapter calls exist. Calls may be concurrent after initialization, with separate caller-owned result storage. Close must not race with any call/open using that handle. The GIL does not make handle lifetime safe. Successful sealed loader descriptors remain live for process lifetime to avoid dynamic-loader pathname reuse.

## Build, install and remove

Existing full offline build mechanism:

```sh
bash scripts/build_v0183.sh SOURCE_COMMIT SEALED_DEPENDENCY_DIRECTORY NEW_WORK_DIRECTORY NEW_ARCHIVE
```

It requires a clean pinned local Alive2 checkout, LLVM 21/22 tools, CMake/Ninja, Rust vendor dependencies and hash-locked Python wheels; inspect the script for exact inputs. It uses a local clone internally, so it was not invoked during this no-clone resume. No fresh full source rebuild is claimed. The P7 snapshot script `python -m scripts.p7_candidate` copies actual sources, identifies inherited prerequisites, and reuses scripts/seal_package_v0183.py to seal a separately named candidate. It refuses to overwrite an existing stage/archive. Candidate content manifests verify bytes, not reproducible native build provenance. The source-to-binary HOLD cannot be repaired merely by editing DISTRIBUTION.json.

Install only a locally trusted candidate to a new isolated directory using the existing installer:

```sh
bash packaging/install-superoptc.sh build/superoptcompiler-0.24.0-p7-resume-rc3.tar.gz "$PWD/build/p7-review-install"
```

The installer validates archive structure, manifest, CPU and dependency integrity. Do not target the installed 0.18.3 directory. There is no system service or system package to remove: remove only the chosen isolated install directory after stopping its processes, and remove any PATH/environment entries you added for it. Keep review evidence before deleting candidate build directories. Never remove the original repository, sealed archive, or unrelated installations.

## CPU compatibility

Linux x86_64, GenuineIntel family 6 model 141, with all flags in runtime/cpu_contract.py and the generated kernel.abi.json on every reported processor. Both AVX2 and AVX-512 routes use the Tiger Lake backend target; AVX2-only hardware is not supported. OS vector state is inferred from Linux cpuinfo. Stable feature reporting, scheduler/VM behavior and loader/kernel correctness are assumptions. Unsupported CPU tests use mocks, not another physical machine.

## Guarantees and diagnostics

Z3 expression proofs cover all bit-vector inputs for the supported expression and width. Alive2 must report the accepted successful transformation; only ABSTAIN may enter the restricted QF_BV fallback. FAIL/unknown/rejected syntax do not authorize a new transformation. Optimized LLVM bytes are hashed and checked before code generation. Loop/reduction proofs cover documented index, partition and modular algebra contracts, not full LLVM loop-memory lowering. Machine-code proof is NOT_IMPLEMENTED. Compiler/toolchain trust, trusted expected digests, non-hostile build directories and valid/stable memory remain assumptions. See FORMAL_AUDIT.md for complete boundaries.

Adapter statuses: 0 SO_OK; 1 SO_ABI (wrong ABI version); 2 SO_INPUT (NULL pointers or wrong count; examples also reject malformed/out-of-range input); 3 SO_VERIFY (digest, CPU, import or loading failure; inspect stderr); 4 SO_RUNTIME (allocation or call failure). Python errors include ABI_INCOMPATIBLE, ABI_PARAMETER_COUNT, INVALID_INPUT, ABI_IR_SIGNATURE_MISMATCH, ABI_IR_INTEGRITY_FAILURE and BACKEND_INTEGRITY_FAILURE. CPU_COMPATIBILITY_HOLD identifies platform/model/flag failures. TOOLCHAIN_DRIFT means a required tool differs from recorded bytes. Resolve the cause and rebuild/reverify; do not bypass the checks or substitute an untrusted digest. Kernel exports themselves have no error return.

Performance is measurement, not a formal guarantee. PERFORMANCE.json is preserved; PERFORMANCE_SUMMARY.json derives geometric means from its full-precision six-task medians. Negative speedups remain included. Adapter timing is separate in INTEROPERABILITY_RESUME.json. GLOBAL_110_PERCENT and single-request reuse >=5x remain NOT_PROVEN.

## Reproduction for independent review

Verify SOURCE_SHA256SUMS at the source root and SHA256SUMS at evidence/p7. Candidate stage PACKAGE_SHA256SUMS covers packaged bytes. Review original and resume provenance together. Run targeted `source scripts/environment.sh; .venv/bin/python -m pytest -q tests/test_p7.py -ra` or final `SUPEROPT_V021_EGRAPH="$PWD/engine/egraph/target/release/superopt-egraph" bash scripts/test.sh -ra`. TEST_RESULTS.log records the actual final command/count/exit. Historical benchmarks must not be rerun to reproduce the arithmetic summary. The review archive includes source, contracts, raw evidence, negative results and these instructions; third-party review is still pending.
