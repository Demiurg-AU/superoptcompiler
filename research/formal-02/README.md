# SUPEROPT-FORMAL-02 — independent x86 model research

Base: the scoped FORMAL-01 closure, b2d325eb7514dff3ec5a946555fe0106c3037143.
This branch contains research source only; it is not a production gate.
No main, compiler, workflow, existing toolchain or old evidence change.

## 02.02: isolated preparation

The runner takes the exact research commit and stage:
```
python3 -B research/formal-02/run.py 02.02 --commit <approved-commit> --jobs 2
```

Use a dedicated WSL checkout of research/formal-02, not the existing
production or FORMAL-01 checkout. The preceding local FORMAL-01.11 evidence
is verified, not rebuilt. Expected working Lean 4.37.1 binary is hashed
before and after. The runner fetches both models at exact commits,
with no upstream patches. It downloads/validates Lean 4.33.1, opam 2.4.1
and Z3 4.15.4 against release-asset SHA256 digests. Sail 0.20.3 is
installed with OCaml 5.4.1 using an isolated opam root and a pinned opam
repository snapshot; checksums are required. No sudo, apt install,
global switch, shell startup changes, or sandbox disabling. The separate
build home is not an OS security sandbox. Package compilation still
runs under the local user's rights; opam's own sandbox is not disabled.
Required system prerequisites must already be present (including
zstd, GCC/C++23, CMake >= 3.20, GMP dev headers, pkg-config, bwrap,
rsync). A missing or incompatible prerequisite is an ABSTAIN for that
model, not permission to change system tools.

Rattle: build the pinned package with `lake build --wfail`; recheck X86
using `lake env leanchecker X86`; check import; capture exact outputs.
Sail: build only upstream CMake target `sail-x86-user`; compile the
upstream AVX test with the upstream flags and execute via the emulator;
require zero failures and a positive test count. The exact pick body
is not run at this stage. Neither successful build nor this test
establishes semantic equivalence, hardware correctness or a proof
bridge. Rattle's hardware correspondence is an explicit assumption;
Sail's external floating-point implementations remain a trust boundary.

The runner uses at most two requested build jobs, nice 15, bounded
per-command timeouts and a local exclusive stage lock. A large
fresh compiler/model build may take hours and multiple GB of disk.
Both model attempts are independent; one model's ABSTAIN does not
prevent the other model's attempt.

Source checkout, full builds and isolated toolchains:
`~/workspace/SUPEROPT-FORMAL-02-WORK/build-*/`.
Sealed evidence (including command argv, exit codes, product hashes,
logs, source tree identities and a result.json):
`~/workspace/SUPEROPT-FORMAL-02-02.*/`.
Only both completed model checks permit the local current.json to
advance. Old attempt files are never amended. Reuse an already
successful component on a future diagnostic step only after binding
its sealed result and artifact hashes; do not relabel an unrun build.
The runner makes no remote writes or evidence uploads.

### Sources

- Rattle: anthropics/rattle @ 3237c1496bb7566637d2bacf51c67d8c984d4e56,
  x86-model/x86/README.md and lean/lean-toolchain, lake-manifest.json.
- Sail model: shina-lab/sail-x86 @ 124f885b4f71f077a7bf3f07cdb3bd060995b7ef,
  README.md, CMakeLists.txt, model/CMakeLists.txt, usermode-emu/CMakeLists.txt,
  test/CMakeLists.txt and test/avx-test.c.
- Sail compiler: rems-project/sail, release 0.20.3; upstream INSTALL.md.
- Exact opam repository snapshot:
  ocaml/opam-repository @ b828b52af69279577ae571d477e5f875661f4193,
  packages/sail/sail.0.20.3/opam. Asset and package checksum agree.
- Release asset digests: hardcoded in run.py, read from official GitHub
  releases. This is digest binding, not independent publisher signature
  verification or bit-identical reproduction.
