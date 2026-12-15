"""C-23: counterexamples for CHAR-PROVENANCE-01 (run against the code under test; writes only to a temp dir).

CE-1: the real old-environment expf_rel_rig file, metadata replaced by this host's conditions -> does load() accept
      it, and does softmax PROVEN build from it?
CE-2: the real x86-64 expf_rel measurement relabelled as the aarch64 target characterization -> does load_target
      accept a rho below the true aarch64 rho?"""
import json, shutil, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from runtime import numeric_characterization as ch  # noqa: E402

OLD, NEW = "27bb648d33e12c71", "215130c480d9ad22"


def main() -> dict:
    out = {}
    real = ch.DATA
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "data"
        d.mkdir()
        key, cur = ch.conditions_key(), ch.machine_conditions()
        rec = json.loads((real / f"expf_rel_rig-{OLD}.json").read_text())
        rec["conditions"] = dict(rec["conditions"], **{k: cur.get(k) for k in ("glibc", "libm_sha256", "cpu_fma", "numpy", "libm_path")})
        (d / f"expf_rel_rig-{key}.json").write_text(json.dumps(rec))
        ch.DATA = d
        try:
            got = ch.load("expf_rel_rig")
            out["CE-1"] = {"source": f"expf_rel_rig-{OLD}.json (libm {json.loads((real / f'expf_rel_rig-{OLD}.json').read_text())['conditions']['libm_sha256'][:16]})",
                           "accepted_by_load": got is not None}
            if got is not None:
                from runtime.hw.contracts import Contract
                from runtime.universal_dispatch import select_and_build_universal_kernel
                from runtime.universal_kernel import ComputeKernelSpec
                C = Contract("PROVEN_BOUNDED", eps_ulp=1e-5, reference="scalar_reference", error_kind="abs")
                try:
                    k = select_and_build_universal_kernel(ComputeKernelSpec(name="ce1", op="softmax", dtype="float32",
                                                          shape=(18,), contract=C), Path(td) / "k").compiled
                    out["CE-1"]["softmax_certified"] = k.certified_contract.mode
                except Exception as e:  # noqa: BLE001
                    out["CE-1"]["softmax_certified"] = f"REFUSED:{type(e).__name__}:{str(e)[:120]}"
        finally:
            ch.DATA = real
        # CE-2
        tri = "aarch64-linux-gnu"
        tc = ch.target_conditions(tri)
        if tc is None:
            out["CE-2"] = {"status": "NOT_TESTED:CROSS_TOOLCHAIN_MISSING"}
        else:
            true = json.loads(next(real.glob(f"expf_rel-target-{tri}-*.json")).read_text())
            x86 = json.loads((real / f"expf_rel-{NEW}.json").read_text())
            forged = dict(x86, conditions=tc)
            d2 = Path(td) / "data2"
            shutil.copytree(real, d2)
            for f in d2.glob(f"expf_rel-target-{tri}-*.json"):
                f.unlink()
            (d2 / f"expf_rel-target-{tri}-{ch.target_key(tc)}.json").write_text(json.dumps(forged))
            ch.DATA = d2
            try:
                got = ch.load_target("expf_rel", tri)
            finally:
                ch.DATA = real
            out["CE-2"] = {"true_target_rho": true["max_rel_error"], "relabelled_x86_rho": x86["max_rel_error"],
                           "underestimate": x86["max_rel_error"] < true["max_rel_error"],
                           "accepted_by_load_target": got is not None}
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
