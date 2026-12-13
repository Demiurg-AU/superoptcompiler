import shutil
from frontend.array_compiler import run
from optimizer.rule_generalizer import emit_speculate_if_pac_mlir, generalize_peephole_rule_hydra
from verifier.lean4_proof_exporter import export_lean4_certificate

def test_v230_lean4_cert_hydra_generalization_and_mlir_speculate_if(tmp_path):
    lean_file = tmp_path / 'ArgmaxPacProof.lean'
    l_res = export_lean4_certificate(
        theorem_name='superopt_pac_argmax_preservation',
        lean_statement='(z1 z2 eps : Int) (h : z1 - z2 > 2 * eps) : z1 - eps > z2 + eps',
        lean_proof_tactic='omega',
        out_lean_path=lean_file,
    )
    if shutil.which('lean'):
        assert l_res['verdict'] == 'PASS'
        assert l_res['lean4_verification'] == 'LEAN4_KERNEL_TYPECHECKED_OK'
    else:
        assert l_res['verdict'] == 'ABSTAIN'
    assert 'theorem superopt_pac_argmax_preservation' in lean_file.read_text()

    g_res = generalize_peephole_rule_hydra(bit_width=32)
    assert g_res['verdict'] == 'PASS'
    assert g_res['synthesized_precondition'] == 'C1 == C2'
    assert g_res['independent_verification']['verdict'] == 'PASS'

    mlir_file = tmp_path / 'speculate_if.mlir'
    mlir_file.write_text(emit_speculate_if_pac_mlir(epsilon=1e-3), encoding='utf-8')
    run(['mlir-opt-22', mlir_file, '--verify-each', '--canonicalize'])
