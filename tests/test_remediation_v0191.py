"""Self-contained negative canaries; also discoverable by the full pytest suite."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import external_integer, external_ir
from runtime import build_info, verified_library


class ImportContract(unittest.TestCase):
    def check(self, text, accepted):
        for module, extract in ((external_integer, external_integer.extract),
                                (external_ir, external_ir.extract_functions)):
            with self.subTest(importer=module.__name__, text=text):
                funcs = list(extract(text))
                if accepted:
                    self.assertEqual(len(funcs), 1)
                    module.translate(funcs[0])
                else:
                    for fn in funcs:
                        with self.assertRaises(ValueError):
                            module.translate(fn)

    def test_positive(self):
        self.check("define i64 @f(i64 noundef %x) {\nentry:\n%r = add i64 %x, 1\nret i64 %r\n}", True)

    def test_negative(self):
        for header, arg, attrs, op, extra in [
            ("fastcc i64","i64 %x","","add",""),
            ("noundef i64","i64 %x","","add",""),
            ("i64","i64 signext %x","","add",""),
            ("i64","i64 zeroext %x","","add",""),
            ("i64","i64 %x","#0","add",""),
            ("i64","i64 %x","noreturn","add",""),
            ("i64","i64 %x","","add nsw",""),
            ("i64","i64 %x","","add","entry:\n"),
            ("i64","i64 %x","","add","ret i64 %x\n"),
            ("i64","i64 %x, i64 %x","","add",""),
        ]:
            self.check(f"define {header} @f({arg}) {attrs} {{\nentry:\n%r = {op} i64 %x, 1\n{extra}ret i64 %r\n}}", False)
        self.check("define i64 @f(i64 %x) {\n%r = add i64 %x, 18446744073709551616\nret i64 %r\n}", False)

    def test_comment_not_function(self):
        text = "; define i64 @f(i64 %x) { ret i64 %x }"
        self.assertEqual(list(external_integer.extract(text)), [])
        self.assertEqual(list(external_ir.extract_functions(text)), [])


class LoaderContract(unittest.TestCase):
    def test_replacement_and_inplace_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good, bad = root/"good.so", root/"bad.so"
            for path, value in ((good, 17), (bad, 99)):
                subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-",
                                "-o", str(path)], input=f"int witness(void) {{return {value};}}",
                               text=True, check=True)
            expected = build_info.digest(good)
            original = ctypes.CDLL
            def swapped(path):
                # Race exactly between verification and dlopen.
                good.write_bytes(bad.read_bytes())
                with self.assertRaises(OSError):
                    with open(path, "wb") as f:
                        f.write(b"mutate")
                return original(path)
            with patch.object(verified_library.ctypes, "CDLL", side_effect=swapped):
                library = verified_library.load_verified(good, expected)
            self.assertEqual(library.witness(), 17)
            with patch.object(verified_library.ctypes, "CDLL") as loader:
                with self.assertRaisesRegex(RuntimeError, "BACKEND_INTEGRITY_FAILURE"):
                    verified_library.load_verified(good, expected)
                loader.assert_not_called()
            second = verified_library.load_verified(good, build_info.digest(good))
            self.assertEqual(second.witness(), 99)


class ToolchainContract(unittest.TestCase):
    def test_shadowed_z3(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            system = root/"system"
            venv = root/"venv"
            system.mkdir()
            venv.mkdir()
            records = {}
            for name in build_info.SYSTEM_TOOLS:
                path = system/name
                path.write_text("#!/bin/sh\nexit 0\n")
                path.chmod(0o700)
                records[name] = {"path": str(path), "sha256": build_info.digest(path)}
            shadow = venv/"z3"
            shadow.write_text("#!/bin/sh\nexit 1\n")
            shadow.chmod(0o700)
            (root/"DISTRIBUTION.json").write_text(json.dumps({
                "version": build_info.VERSION, "system_tools": records}))
            with patch.dict(os.environ, {"PATH": f"{venv}:{system}"}):
                with self.assertRaisesRegex(RuntimeError, "TOOLCHAIN_DRIFT:IDENTITY:z3"):
                    build_info.verify_system_tools(root)
            with patch.dict(os.environ, {"PATH": f"{system}:{venv}"}):
                self.assertEqual(build_info.verify_system_tools(root)["tools_checked"], 13)

    def test_launchers_system_path_precedes_venv(self):
        source = Path(__file__).resolve().parents[1]
        for relative in ("scripts/environment.sh", "packaging/environment.sh"):
            with self.subTest(launcher=relative), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                launcher = root/relative
                launcher.parent.mkdir()
                launcher.write_bytes((source/relative).read_bytes())
                (root/"toolchain").mkdir()
                (root/".venv/bin").mkdir(parents=True)
                for executable in (root/"toolchain/alive-tv", root/".venv/bin/python"):
                    executable.write_text("#!/bin/sh\nexit 0\n")
                    executable.chmod(0o700)
                output = subprocess.check_output(
                    ["bash", "-c", 'source "$1" && printf "%s" "$PATH"', "bash", str(launcher)],
                    text=True)
                self.assertEqual(output, f"/usr/bin:/bin:{root}/.venv/bin")


    def test_inventory_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = {}
            for name in build_info.SYSTEM_TOOLS:
                path = root/name
                path.write_text("#!/bin/sh\nexit 0\n")
                path.chmod(0o700)
                records[name] = {"path": str(path), "sha256": build_info.digest(path)}
            manifest = root/"DISTRIBUTION.json"
            data = {"version": build_info.VERSION, "system_tools": records}
            manifest.write_text(json.dumps(data))
            with patch.dict(os.environ, {"PATH": str(root)}):
                self.assertEqual(build_info.verify_system_tools(root)["verdict"], "PASS")
                tool = root/"clang-22"
                tool.write_text("#!/bin/sh\nexit 1\n")
                with self.assertRaisesRegex(RuntimeError, "TOOLCHAIN_DRIFT:IDENTITY"):
                    build_info.verify_system_tools(root)
                tool.unlink()
                with self.assertRaisesRegex(RuntimeError, "TOOLCHAIN_DRIFT:MISSING"):
                    build_info.verify_system_tools(root)
                del records["clang-22"]
                manifest.write_text(json.dumps(data))
                with self.assertRaisesRegex(RuntimeError, "TOOLCHAIN_DRIFT:INVALID_INVENTORY"):
                    build_info.verify_system_tools(root)


if __name__ == "__main__":
    unittest.main()
