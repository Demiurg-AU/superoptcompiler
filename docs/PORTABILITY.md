# Portability program (SUPEROPT-PORTABILITY v1.2.1)

Status of this branch: **PORT-00 done, PORT-01 `PASS_SCOPED`**. PORT-02 to PORT-14 are locked
until the owner approves. Evidence is in `evidence/portability/PORT-00/` and `PORT-01/`, each with `SHA256SUMS`.

## What PORT-01 adds

`runtime/hw/` is a capability layer that does not depend on a CPU model:

| Module | Role |
| --- | --- |
| `probe_x86.c` | CPUID/XGETBV probe, built for baseline x86-64 only (no `-march=tigerlake`, no AVX, no LTO, no auto-vectorisation) |
| `discovery.py` | Decodes CPU features, OS register state (XCR0), Linux AMX permission (`arch_prctl`), ARM64 HWCAPs; `/proc/cpuinfo` is only a cross-check |
| `contracts.py` | Numerical contracts and their partial order (`BIT_EXACT@cross`, `BIT_EXACT@backend`, `PROVEN_BOUNDED`, `ESTIMATED_BOUNDED`, `UNVERIFIED`, `CONTRACT_UNRESOLVED`) |
| `registry.py` | Requirements of each kernel artifact (ISA, OS, ABI, contract, provenance) |
| `dispatch.py` | `Eligible(K, H, c)`; selection by a fixed order; `SUPEROPT_BACKEND` can only narrow the choice, never bypass it |

What PORT-01 deliberately does **not** change: `runtime/cpu_contract.py` still guards every existing
call site. The artifacts are built with `-march=tigerlake` and no inventory of the instructions they
contain exists yet, so their Tiger Lake restriction stays until PORT-05 (PORT-R13).

## Reproduce

```bash
python3 scripts/portability/port00_registries.py --junit BASELINE.xml   # registries + baseline
python3 -m pytest -q tests/test_port01_hw_contract.py                   # 22 deterministic tests
python3 scripts/portability/port01_evidence.py --out DIR --env-label LABEL   # native + QEMU + SIGILL control
python3 scripts/portability/port01_gate.py --junit AFTER.xml             # delta vs preregistration
```

`port01_evidence.py` uses `qemu-x86_64`, `qemu-aarch64` and `aarch64-linux-gnu-gcc` when present and
records `NOT_TESTED` otherwise. It never changes yama/SELinux; Intel SDE is not used locally (PORT-R11).

## Owner check on the original hardware

```bash
python3 scripts/portability/owner_native_check.py --env-label "NATIVE (owner Tiger Lake, WSL2)"
```

Verifies the committed checksums, writes new evidence to `evidence/portability/PORT-01-native-owner/`
(never over the committed `PORT-01/`), checks that the legacy contract and the new evaluator agree,
and runs the full test suite on this branch and on the base commit `8e463b9` to show 0 transitions
and which AVX-512 kernel tests actually execute and pass on both.

## PORT-02 и PORT-X (ветка port/02-next)

- **PORT-02** — `runtime/paths.py`: пути данных без жёсткого `~/SUPEROPT_*`
  (порядок: `SUPEROPT_DATA_DIR` → унаследованный `~/SUPEROPT_SAVED_WORK/LATEST`, если есть → XDG).
- **PORT-X1** — обнаружение AVX10 (CPUID.7.1:EDX[19], версия из листа 0x24) и APX_F (EDX[21], XCR0 бит 19).
- **PORT-X2** — `lean/SuperOpt/DispatchContract.lean`: порядок контрактов и корректность выбора доказаны в Lean;
  тест сверяет таблицу Python `satisfies` с Lean на 361 паре.
- **PORT-X3** — `runtime/hw/isa_inventory.py`: инвентарь ISA бинарника через ассемблер-оракул
  (knock-out `as -march=generic64+all+noX`).
- `.github/workflows/portability.yml` — Ubuntu 22.04/24.04 x86_64 и `ubuntu-24.04-arm` (нативный ARM64).

Ворота: `evidence/portability/PORT-02/gate-result.json` (PASS_SCOPED, 0 переходов, 20 новых тестов PASS).

**PORT-02a (owner gate).** `owner_native_check.py` пишет каждый запуск в новый `RUN-*`, выдаёт отдельные статусы (EVIDENCE_INTEGRITY, DISPATCH_AGREEMENT, NATIVE_ELIGIBILITY, NATIVE_EXECUTION, PYTEST_RUNS, REGRESSION, PREREGISTRATION) и PASS только если все PASS. Негативные контроли: `tests/test_port_owner_gate.py`.
