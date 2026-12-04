"""Generate fresh dispatch assets; no historical evidence or inherited speed claims."""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import numpy as np
from frontend.vector_i32 import prepare
from runtime.compiler import compile_program
from runtime.build_info import VERSION, digest

root = pathlib.Path.cwd()
work = pathlib.Path(os.environ['WORK'])
deps = pathlib.Path(os.environ['DEPS'])
params = ('x', 'y', 'z')
# Preserve the original dispatch ABI and expression. Baseline skips optimizers.
expression = 'x*y+x*z-(y+z)*(x-1)'
report = compile_program(expression, params, work/'dispatch-build', 'vector', 'baseline')
assert report['verdict'] == 'PASS_CODEGEN' and report['selected'] == 'baseline'
source = pathlib.Path(report['native_binary'])
assert digest(source) == report['native_sha256']
assets = root/'runtime/assets'
backend = assets/'llvm_baseline/kernel.so'
backend.parent.mkdir(parents=True, exist_ok=False)
shutil.copy2(source, backend)
rng = np.random.default_rng(20261204)
for n in (0, 1, 7, 8, 17, 33, 1024, 10009):
    x, y, z = [rng.integers(0, 2**32, n, dtype=np.uint32) for _ in params]
    out = np.empty_like(x)
    prepare(backend, (x, y, z), out)()
    assert np.array_equal(out, y+z)
policy = {'scope':'polynomial_i32_v013', 'default_backend':'llvm_baseline',
          'default_binary_sha256':digest(backend), 'entries':[],
          'performance_claim':'NOT_MEASURED_FOR_NEW_BUILD'}
policy_path = assets/'dispatch-policy.json'
policy_path.write_text(json.dumps(policy, sort_keys=True, indent=2)+'\n')
# Record the exact system toolchain used, without volatile build paths.
tools = {}
for tool in ('clang-21','clang++-21','llvm-config-21','clang-22','opt-22',
             'llc-22','llvm-mca-22','llvm-objdump-22','mlir-opt-22','mlir-translate-22','cmake','ninja','z3'):
    path = pathlib.Path('/usr/bin')/tool
    if not path.exists():
        path = pathlib.Path(shutil.which(tool) or '')
    assert path.is_file(), tool
    tools[tool] = {'sha256':digest(path), 'path':str(path.resolve())}
metadata = {'version':VERSION, 'source_commit':os.environ['REVISION_SOURCE'],
            'source_tree':subprocess.check_output(['git','-C',os.environ['ROOT'],'rev-parse',os.environ['REVISION_SOURCE']+'^{tree}'],text=True).strip(),
            'alive2_revision':'913e1556032ee70a9ebf147b5a0c7e10086b7490',
            'alive2_sha256':digest(root/'toolchain/alive-tv'),
            'egraph_sha256':digest(root/'engine/egraph/target/release/superopt-egraph'),
            'dispatch_policy_sha256':digest(policy_path), 'baseline_sha256':digest(backend),
            'dependency_manifest_sha256':digest(deps/'DEPENDENCIES_SHA256SUMS'),
            'python_hash_lock_sha256':digest(deps/'requirements.hashed.lock'),
            'cargo_lock_sha256':digest(root/'engine/egraph/Cargo.lock'),
            'python_version':sys.version.split()[0], 'system_tools':tools,
            'source_rebuild':'ALIVE2_EGRAPH_RUNTIME_FROM_SOURCE_PYTHON_HASH_LOCKED_WHEELS',
            'global_target_110':'NOT_PROVEN', 'production_release':'HOLD'}
(root/'DISTRIBUTION.json').write_text(json.dumps(metadata,sort_keys=True,indent=2)+'\n')
shutil.copy2(deps/'requirements.hashed.lock',root/'requirements.hashed.lock')
print('REGENERATED_BASELINE: PASS (8 native checks)')
