# SuperOptCompiler

Standalone verified CPU superoptimizer.

## Active scope

- Integer arithmetic and bitwise optimization
- E-graph and CEGIS
- Parametric synthesis
- SMT and Alive2 verification
- MLIR and LLVM code generation
- Multivariable DAG
- Array and SIMD kernels
- Hardware-dependent candidate selection
- Unified CLI
- Independent benchmarks and fuzzing
- Reproducible CPU release

## Acceptance requirements

- All regression tests pass
- Verified transformations only
- Unproven candidates fall back to baseline
- Independent benchmark evidence
- Reproducible dependency versions
- No known critical defects
- Performance claims supported by measurements

## Deferred

- SuperOptCompiler 2.0 research
- Floating-point tensor verification
- Neural search architecture
- Quantum and FPGA backends
- ALISA and Hermes integration

## Current evidence

- Regression: 150 tests passed
- CPU and integer correctness: historical PASS
- Global performance target 1.10x: NOT PROVEN
- Full memory semantic proof: NOT IMPLEMENTED
- Production release: HOLD
