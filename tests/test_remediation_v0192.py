import json
from pathlib import Path
import tempfile
import unittest

from verifier.final_ir import compile_verified_scalar


class FinalIRContract(unittest.TestCase):
    def test_proof_gate(self):
        for verdict in ("FAIL", "ABSTAIN", "PASS"):
            with self.subTest(verdict=verdict), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root/"source.ll"
                source.write_text("original")
                output = root/"program.so"
                calls = []
                def run(argv):
                    calls.append(argv[0])
                    if "-o" in argv:
                        Path(argv[-1]).write_text("optimized")
                def proof(a,b,directory):
                    self.assertEqual((a,b),("original","optimized"))
                    return {"verdict":verdict}
                if verdict == "PASS":
                    compile_verified_scalar(source, output, run, proof)
                    self.assertTrue(output.exists())
                    self.assertIn("llc-22", calls)
                else:
                    with self.assertRaisesRegex(RuntimeError,"FINAL_LLVM_PROOF_NOT_ESTABLISHED"):
                        compile_verified_scalar(source, output, run, proof)
                    self.assertFalse(output.exists())
                    self.assertNotIn("llc-22",calls)


class RealFinalIRContract(unittest.TestCase):
    def test_alive2_rejects_wrong_final_ir(self):
        from frontend.multivar import emit_llvm, parse_expression, verify_bidirectional
        from frontend.mlir_frontend import run
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/"source.ll"
            source.write_text(emit_llvm(parse_expression("x+1", ("x",)), ("x",)))
            real_verify = lambda a,b,d: verify_bidirectional(a,b,d)
            def corrupted_run(argv):
                run(argv)
                if argv[0] == "clang-22" and "-emit-llvm" in argv:
                    final = Path(argv[-1])
                    import re
                    text = final.read_text()
                    text, count = re.subn(r"ret i64 [^\n]+", "ret i64 0", text)
                    self.assertEqual(count,1)
                    final.write_text(text)
            with self.assertRaisesRegex(RuntimeError,"FINAL_LLVM_PROOF_NOT_ESTABLISHED"):
                compile_verified_scalar(source,root/"program.so",corrupted_run,real_verify)
            self.assertFalse((root/"program.so").exists())
            report = json.loads((root/"final-llvm-proof.json").read_text())
            self.assertEqual(report["verdict"],"FAIL")


class LoopContract(unittest.TestCase):
    def test_smt(self):
        from verifier.loop_contract import prove_partition
        for width,lanes in ((8,1),(4,1),(4,8)):
            self.assertTrue(all(value == "PASS" for value in prove_partition(width,lanes).values()))

    def test_mutated_template(self):
        from frontend.vector_i32 import emit
        from frontend.array_compiler import emit_array_mlir
        from verifier.loop_contract import validate_template
        node = ("add",("var","y"),("var","z"))
        inputs = ("x","y","z")
        for vector in (False,True):
            source = emit(node,inputs,vector)
            lanes = 8 if vector else 1
            validate_template(source,4,lanes,inputs)
            for bad in (source.replace("step %one","step %eight"),
                        source.replace("%out[%i]","%out[%zero]"),
                        source.replace("to %n","to %end"),
                        source.replace("%y[%i]","%y[%zero]")):
                with self.assertRaises(ValueError):
                    validate_template(bad,4,lanes,inputs)
        source = emit_array_mlir(node,inputs)
        validate_template(source,8,1,("a0","a1","a2"))
        with self.assertRaises(ValueError):
            validate_template(source.replace("memref.store","memref.atomic_rmw"),8,1,("a0","a1","a2"))
