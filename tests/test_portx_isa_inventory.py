"""PORT-X3: assembler-oracle ISA inventory of built artifacts."""
import shutil
import subprocess
from pathlib import Path

import pytest

from runtime.hw.isa_inventory import inventory

pytestmark = pytest.mark.skipif(not (shutil.which("gcc") and shutil.which("as") and shutil.which("objdump")),
                                reason="needs gcc, as, objdump (gate counts SKIP as not passed)")

LOOP = "void add(int *a, const int *b, int n){ for(int i=0;i<n;i++) a[i]+=b[i]; }\n"
VP2 = ("#include <immintrin.h>\nvoid f(__m512i a, __m512i b, __mmask16 *k0, __mmask16 *k1)"
       "{ _mm512_2intersect_epi32(a,b,k0,k1); }\n")
GF = ("#include <immintrin.h>\n__m128i g(__m128i a, __m128i b){ return _mm_gf2p8mul_epi8(a,b); }\n"
      "int pc(unsigned long x){ return __builtin_popcountl(x); }\n")


def _obj(tmp: Path, name: str, src: str, flags: list[str]) -> Path:
    c, o = tmp / f"{name}.c", tmp / f"{name}.o"
    c.write_text(src)
    subprocess.run(["gcc", "-c", *flags, str(c), "-o", str(o)], check=True)
    return o


@pytest.mark.parametrize("name,src,flags,need,absent", [
    ("base", LOOP, ["-O3"], set(), {"avx", "avx2", "avx512f"}),
    ("avx2", LOOP, ["-O3", "-mavx2"], {"avx", "avx2"}, {"avx512f"}),
    ("a512", LOOP, ["-O3", "-mavx512f", "-mprefer-vector-width=512"], {"avx512f", "avx2"}, {"avx512_vp2intersect"}),
    ("vp2", VP2, ["-O2", "-mavx512vp2intersect"], {"avx512_vp2intersect", "avx512f"}, set()),
    ("gf", GF, ["-O2", "-mgfni", "-mpopcnt"], {"gfni", "popcnt"}, {"avx"}),
], ids=["base", "avx2", "a512", "vp2", "gf"])   # PORT-02e F14: explicit ids, independent of the pytest version
def test_inferred_requirements(tmp_path, name, src, flags, need, absent):
    inv = inventory(_obj(tmp_path, name, src, flags))
    assert not (absent & inv.required), sorted(inv.required)
    if inv.complete:
        assert need <= inv.required, sorted(inv.required)
    else:
        # only acceptable when this binutils cannot knock out a needed extension (e.g. 2.38):
        # then every needed flag is either attributed or its instructions are UNKNOWN.
        assert inv.unknown and need - inv.required, (inv.unknown, sorted(inv.required))


def test_march_tigerlake_object_needs_less_than_march(tmp_path):
    """The point of PORT-05: -march=tigerlake does not mean the artifact uses every Tiger Lake extension."""
    inv = inventory(_obj(tmp_path, "tgl", LOOP, ["-O3", "-march=tigerlake", "-mprefer-vector-width=512"]))
    assert inv.complete and "avx512f" in inv.required
    assert "avx512_vp2intersect" not in inv.required


def test_unknown_extension_fails_closed(tmp_path, monkeypatch):
    """An instruction whose extension is not in the known table must be UNKNOWN.
    No SKIP (PORT-02 requires PASS for every new test): on binutils that cannot assemble
    AVX-VNNI-INT8 the same property is checked with AVX2 removed from the table."""
    s, o = tmp_path / "u.s", tmp_path / "u.o"
    s.write_text("vpdpbssd %ymm1,%ymm2,%ymm3\n")        # AVX-VNNI-INT8: not in the known table
    if subprocess.run(["as", "--64", str(s), "-o", str(o)], capture_output=True).returncode != 0:
        import runtime.hw.isa_inventory as m
        table = {k: v for k, v in m.GAS2LINUX.items() if k != "avx2"}
        monkeypatch.setattr(m, "GAS2LINUX", table)
        s.write_text("vpaddd %ymm1,%ymm2,%ymm3\n")      # needs AVX2, now unknown to the table
        subprocess.run(["as", "--64", str(s), "-o", str(o)], check=True)
        inv = m.inventory(o)
    else:
        inv = inventory(o)
    assert not inv.complete and inv.unknown


def test_old_assembler_fails_closed(monkeypatch, tmp_path):
    """Simulate binutils that does not know AVX-512: AVX-512 code must become UNKNOWN
    (inventory incomplete), never be reported as needing only AVX2."""
    import runtime.hw.isa_inventory as inv
    real = inv._supported_extensions
    def old(w):
        known, knock, bad = real(w)
        drop = [x for x in known if x.startswith("avx512") or x.startswith("amx")]
        return ([x for x in known if x not in drop], [x for x in knock if x not in drop], bad + drop)
    monkeypatch.setattr(inv, "_supported_extensions", old)
    src = tmp_path / "k.s"
    src.write_text(".text\n.globl f\nf:\n vpaddd %zmm1,%zmm2,%zmm3\n vpaddd %ymm1,%ymm2,%ymm3\n ret\n")
    obj = tmp_path / "k.o"
    subprocess.run(["as", "--64", "-o", str(obj), str(src)], check=True)
    r = inv.inventory(obj)
    assert not r.complete and any("zmm" in u for u in r.unknown)
    assert "avx512f" in r.assembler_unsupported


def test_binutils_238_like_no_knockout_is_exact_or_fail_closed(monkeypatch, tmp_path):
    """Simulate gas 2.38: popcnt/gfni are known but have no +noX form. Their instructions
    must still be attributed (single-extension fallback), and AVX2 still via knock-out."""
    import runtime.hw.isa_inventory as inv
    real = inv._supported_extensions
    no_knock = {"popcnt", "lzcnt", "bmi", "bmi2", "movbe", "adx", "aes", "pclmul", "sha", "gfni",
                "rdrnd", "rdseed", "rdpid", "clflushopt", "clwb", "fma", "f16c", "vaes", "vpclmulqdq"}
    def old(w):
        known, knock, bad = real(w)
        return known, [x for x in knock if x not in no_knock], bad
    monkeypatch.setattr(inv, "_supported_extensions", old)
    src = tmp_path / "k.s"
    src.write_text(".text\nf:\n popcnt %rdi,%rax\n gf2p8mulb %xmm1,%xmm0\n vpaddd %ymm1,%ymm2,%ymm3\n ret\n")
    obj = tmp_path / "k.o"
    subprocess.run(["as", "--64", "-o", str(obj), str(src)], check=True)
    r = inv.inventory(obj)
    assert {"gfni", "avx2"} <= r.required
    assert r.per_instruction["gf2p8mulb %xmm1,%xmm0"]["method"] == "single_extension_fallback"
    # popcnt is also accepted by +sse4.2 alone in gas -> ambiguous -> must be UNKNOWN
    # (inventory incomplete, caller keeps old restriction), never silently dropped.
    assert "popcnt" in r.required or ("popcntq %rdi,%rax" in r.unknown and not r.complete)


MIXED = (".text\n popcnt %rdi,%rax\n gf2p8mulb %xmm1,%xmm0\n vpaddd %ymm1,%ymm2,%ymm3\n"
         " vpaddd %zmm1,%zmm2,%zmm3\n vp2intersectd %zmm1,%zmm2,%k2\n ret\n")


def test_missing_table_entry_cannot_under_report(monkeypatch, tmp_path):
    """Regression for the hole found by a negative control: with avx2 absent from the table,
    gas still lets vaes/avx512* imply AVX2, and knock-out alone attributed vpaddd ymm to
    'avx' only. The sufficiency witness must turn that into UNKNOWN."""
    import runtime.hw.isa_inventory as m
    s, o = tmp_path / "m.s", tmp_path / "m.o"
    s.write_text(MIXED)
    subprocess.run(["as", "--64", "-o", str(o), str(s)], check=True)
    full = dict(m.GAS2LINUX)
    ref = m.inventory(o)     # may itself be incomplete on old binutils (popcnt ambiguous)
    for x in ("avx2", "avx512f", "avx512_vp2intersect", "gfni", "popcnt", "avx512vl"):
        monkeypatch.setattr(m, "GAS2LINUX", {k: v for k, v in full.items() if k != x})
        r = m.inventory(o)
        for ins, ref_rec in ref.per_instruction.items():
            if ins in r.per_instruction:
                # per instruction: the only allowed loss is x itself (gas-implied by the rest)
                lost = set(ref_rec["needs"]) - set(r.per_instruction[ins]["needs"])
                assert lost <= {full[x]}, (x, ins, lost)
            else:
                assert ins in r.unknown, (x, ins)
