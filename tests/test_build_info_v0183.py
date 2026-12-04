import json
import pytest
from runtime import build_info


def fixture_assets(root):
    paths = ("toolchain/alive-tv", "engine/egraph/target/release/superopt-egraph",
             "runtime/assets/dispatch-policy.json", "runtime/assets/llvm_baseline/kernel.so")
    keys = ("alive2_sha256", "egraph_sha256", "dispatch_policy_sha256", "baseline_sha256")
    data = {"version": build_info.VERSION}
    for path, key in zip(paths, keys):
        file = root/path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(path.encode())
        data[key] = build_info.digest(file)
    (root/"DISTRIBUTION.json").write_text(json.dumps(data))
    return paths


def test_assets_valid(tmp_path):
    fixture_assets(tmp_path)
    assert build_info.verify_assets(tmp_path)["version"] == build_info.VERSION


@pytest.mark.parametrize("index", range(4))
def test_assets_tampering(tmp_path, index):
    paths = fixture_assets(tmp_path)
    (tmp_path/paths[index]).write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="ASSET_INTEGRITY_FAILURE"):
        build_info.verify_assets(tmp_path)


def test_version_mismatch(tmp_path):
    (tmp_path/"DISTRIBUTION.json").write_text('{"version":"0.14"}')
    with pytest.raises(RuntimeError, match="DISTRIBUTION_VERSION_MISMATCH"):
        build_info.provenance(tmp_path)


def dispatch_fixture(root, monkeypatch):
    from runtime import dispatch
    fixture_assets(root)
    assets = root/'runtime/assets'
    data = build_info.provenance(root)
    policy = {'scope':'polynomial_i32_v013', 'default_backend':'llvm_baseline',
              'default_binary_sha256':data['baseline_sha256'], 'entries':[]}
    p = assets/'dispatch-policy.json'
    p.write_text(json.dumps(policy))
    data['dispatch_policy_sha256'] = build_info.digest(p)
    (root/'DISTRIBUTION.json').write_text(json.dumps(data))
    monkeypatch.setattr(dispatch, 'ROOT', root)
    monkeypatch.setattr(dispatch, 'SOURCE', assets)
    monkeypatch.setattr(dispatch, 'AUDIT', assets)
    monkeypatch.setattr(dispatch, 'require_cpu', lambda: None)
    return dispatch, assets, data, policy


def test_fresh_baseline_dispatch(tmp_path, monkeypatch):
    dispatch, assets, data, _ = dispatch_fixture(tmp_path, monkeypatch)
    assert dispatch.select_backend(17)['sha256'] == data['baseline_sha256']
    assert dispatch.select_backend(17)['backend'] == 'llvm_baseline'


def test_dispatch_rejects_tampered_policy(tmp_path, monkeypatch):
    dispatch, assets, _, _ = dispatch_fixture(tmp_path, monkeypatch)
    (assets/'dispatch-policy.json').write_text('{}')
    with pytest.raises(RuntimeError, match='DISPATCH_POLICY_INTEGRITY_FAILURE'):
        dispatch.select_backend(17)


def test_dispatch_rejects_unproven_entries(tmp_path, monkeypatch):
    dispatch, assets, data, policy = dispatch_fixture(tmp_path, monkeypatch)
    policy['entries'] = [{'size':17,'selected_backend':'superopt_explicit'}]
    p = assets/'dispatch-policy.json'
    p.write_text(json.dumps(policy))
    data['dispatch_policy_sha256'] = build_info.digest(p)
    (tmp_path/'DISTRIBUTION.json').write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match='UNSUPPORTED_DISPATCH_POLICY'):
        dispatch.select_backend(17)
