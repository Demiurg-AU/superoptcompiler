"""C-21: ranged characterization — split, parallel, partial files, resume, per-shard check, coverage, merge."""
import json
from pathlib import Path

import pytest

from runtime.numeric_characterization import ranged as rg

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "evidence/portability/CLOUD2/C-21/ranged-numpy-expf32-64.json"
OLD = ROOT / "runtime/numeric_characterization/data"
DOM = [(0x3F800000, 0x3F83FFFF), (0xBF800000, 0xBF83FFFF)]       # 2 x 2^18 inputs around +-1
LOG2 = 14


def _clean(kind, tmp_path, workers=1):
    return rg.execute(kind, tmp_path / "w", DOM, LOG2, workers)


@pytest.mark.parametrize("kind", rg.KINDS)
def test_complete_run_covers_every_input(kind, tmp_path):
    r = _clean(kind, tmp_path)
    assert r["status"] == "COMPLETE" and r["inputs"] == 2 * 2 ** 18 and r["shards"] == 32


def test_result_does_not_depend_on_worker_count(tmp_path):
    a = rg.execute("numpy_expf32", tmp_path / "a", DOM, LOG2, 1)
    b = rg.execute("numpy_expf32", tmp_path / "b", DOM, LOG2, 2)
    for k in ("inputs", "max_rel_error", "at", "shard_digest"):
        assert a[k] == b[k]


def test_interrupted_run_leaves_partials_and_resume_matches_uninterrupted(tmp_path):
    work = tmp_path / "w"
    fail = DOM[1][0] + 3 * (1 << LOG2)                                    # a shard in the second interval
    with pytest.raises(RuntimeError, match="INJECTED_INTERRUPT"):
        rg.execute("numpy_expf32", work, DOM, LOG2, 1, fail_at=fail)
    part = rg.merge("numpy_expf32", work, DOM, LOG2)
    assert part["status"] == "INCOMPLETE" and part["missing_count"] > 0           # no result from a partial run
    done = len(list((work / rg.plan("numpy_expf32", DOM, LOG2)["spec_id"]).glob("*.json")))
    assert 0 < done < 32
    resumed = rg.execute("numpy_expf32", work, DOM, LOG2, 1)
    assert resumed["recomputed_shards"] == 32 - done
    ref = _clean("numpy_expf32", tmp_path / "ref")
    for k in ("status", "inputs", "max_rel_error", "at", "shard_digest"):
        assert resumed[k] == ref[k]


def _shard_file(tmp_path, kind="numpy_expf32"):
    pl = rg.plan(kind, DOM, LOG2)
    return pl, tmp_path / "w" / pl["spec_id"] / f"{pl['shards'][5][0]:08x}.json"


@pytest.mark.parametrize("edit", ["inputs", "spec_id", "garbage", "at_bits"])
def test_tampered_shard_is_not_trusted(tmp_path, edit):
    _clean("numpy_expf32", tmp_path)
    pl, f = _shard_file(tmp_path)
    rec = json.loads(f.read_text())
    if edit == "garbage":
        f.write_text("{not json")
    else:
        rec[edit] = {"inputs": rec["inputs"] - 1, "spec_id": "0" * 16, "at_bits": 0}[edit]
        f.write_text(json.dumps(rec))
    assert rg.merge("numpy_expf32", tmp_path / "w", DOM, LOG2)["status"] == "INCOMPLETE"
    again = rg.execute("numpy_expf32", tmp_path / "w", DOM, LOG2, 1)
    assert again["status"] == "COMPLETE" and again["recomputed_shards"] == 1


def test_lowered_maximum_in_a_shard_cannot_lower_the_merge_below_the_recheck(tmp_path):
    r = _clean("numpy_expf32", tmp_path)
    pl = rg.plan("numpy_expf32", DOM, LOG2)
    worst = tmp_path / "w" / pl["spec_id"] / f"{int(r['worst_shard'], 16):08x}.json"
    rec = json.loads(worst.read_text())
    assert rg.recheck_shard_worst(rec)["ok"]
    rec["max_rel_error"] = rec["max_rel_error"] / 2                      # a forged, smaller maximum
    assert not rg.recheck_shard_worst(rec)["ok"]                        # independent recheck exposes it


def test_every_shard_worst_point_rechecked_independently(tmp_path):
    _clean("glibc_expf32", tmp_path)
    pl = rg.plan("glibc_expf32", DOM, LOG2)
    for a, _ in pl["shards"]:
        rec = json.loads((tmp_path / "w" / pl["spec_id"] / f"{a:08x}.json").read_text())
        assert rg.recheck_shard_worst(rec)["ok"], f"{a:08x}"


def test_merge_is_the_exact_maximum(tmp_path):
    r = _clean("numpy_expf32", tmp_path)
    pl = rg.plan("numpy_expf32", DOM, LOG2)
    ms = [json.loads((tmp_path / "w" / pl["spec_id"] / f"{a:08x}.json").read_text())["max_rel_error"]
          for a, _ in pl["shards"]]
    assert r["max_rel_error"] == max(ms) and all(r["max_rel_error"] >= m for m in ms)


@pytest.mark.parametrize("shards,why", [
    ([(0, 9), (11, 20)], "GAP"),
    ([(0, 10), (10, 20)], "OVERLAP"),
    ([(1, 20)], "GAP_AT_EDGE"),
    ([(0, 15)], "GAP_AT_EDGE"),
    ([(0, 20), (30, 31)], "OUTSIDE")])
def test_coverage_detects_gaps_overlaps_and_strays(shards, why):
    ok, reason = rg.coverage([(0, 20)], shards)
    assert not ok and reason.startswith(why)
    assert rg.coverage([(0, 20)], [(0, 7), (8, 15), (16, 20)]) == (True, "OK")


def test_full_domain_reproduces_the_committed_monolithic_numpy_result():
    """Cross-check (evidence file): the ranged run over [-64,64] equals the C-16 single-run characterization."""
    rep = json.loads(EVID.read_text())
    old = json.loads(next(OLD.glob("np_expf32_rel_wide_rig-*.json")).read_text())
    assert rep["status"] == "COMPLETE" and rep["inputs"] == old["inputs"] == 2_231_369_730
    assert rep["max_rel_error"] == old["max_rel_error"]


def test_merge_takes_the_maximum_wherever_it_lies(tmp_path):
    _clean("numpy_expf32", tmp_path)
    pl = rg.plan("numpy_expf32", DOM, LOG2)
    mid = tmp_path / "w" / pl["spec_id"] / f"{pl['shards'][7][0]:08x}.json"
    rec = json.loads(mid.read_text())
    rec["max_rel_error"] = 1.0                       # valid record, now the largest by far, in the middle
    mid.write_text(json.dumps(rec))
    m = rg.merge("numpy_expf32", tmp_path / "w", DOM, LOG2)
    assert m["max_rel_error"] == 1.0 and m["worst_shard"] == f"{pl['shards'][7][0]:08x}"


def test_merge_refuses_a_plan_whose_gap_and_overlap_cancel_in_the_count(tmp_path, monkeypatch):
    real = rg.plan
    size = 1 << LOG2

    def bad(kind, dom, log2):
        p = real(kind, dom, log2)
        s = list(p["shards"])
        a, b = s[3]
        s[3] = (a + size // 2, b)                    # gap of size/2 ...
        s[5] = (s[5][0] - size // 2, s[5][1])        # overlap of size/2 with shard 4: total count unchanged
        return p | {"shards": s}
    monkeypatch.setattr(rg, "plan", bad)
    r = rg.execute("numpy_expf32", tmp_path / "w", DOM, LOG2, 1)
    assert r["status"] == "COVERAGE_FAIL" and r["reason"].split(":")[0] in ("GAP", "OVERLAP", "GAP_AT_EDGE")
