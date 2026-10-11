"""Verify downloads and model lifecycle selection without a GPU or Docker daemon."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import shutil
import tempfile
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("arena_download", ROOT / "docker/arena/download_model.py")
download = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download)


def payloads():
    files = {name: b"{}" for name in ("config.json", "tokenizer_config.json", "preprocessor_config.json", "vocab.json")}
    files.update({"merges.txt": b"#version: 0.2", "model-00001.safetensors": b"weights",
                  "model.safetensors.index.json": json.dumps({"weight_map": {"layer": "model-00001.safetensors"}}).encode()})
    return {download.MODELS[0][0]: files,
            download.MODELS[1][0]: {download.MODELS[1][3]: b"depth-weights"}}


def fake_hub(root):
    data = payloads()
    calls = []

    class API:
        def model_info(self, repo, *, revision, files_metadata):
            expected = next(m[1] for m in download.MODELS if m[0] == repo)
            assert revision == expected and files_metadata
            siblings = []
            for name, content in data[repo].items():
                lfs = SimpleNamespace(sha256=hashlib.sha256(content).hexdigest()) if name.endswith((".pth", ".safetensors")) else None
                blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
                siblings.append(SimpleNamespace(rfilename=name, size=len(content), lfs=lfs, blob_id=blob))
            return SimpleNamespace(sha=revision, siblings=siblings)

    def fetch(*, repo_id, revision, filename, local_dir, force_download):
        assert revision == next(m[1] for m in download.MODELS if m[0] == repo_id)
        calls.append((repo_id, filename, force_download))
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data[repo_id][filename])
        return str(path)

    return API(), fetch, calls


def test_pinned_download_reuses_verified_files(tmp_path):
    api, fetch, calls = fake_hub(tmp_path)
    reports = download.fetch_models(tmp_path, api, fetch)
    assert all(r["downloaded"] > 0 for r in reports)
    count = len(calls)
    reports = download.fetch_models(tmp_path, api, fetch, verify_only=True)
    assert len(calls) == count
    assert all(r["downloaded"] == 0 and r["reused"] > 0 for r in reports)


def test_corrupt_same_size_file_is_redownloaded(tmp_path):
    api, fetch, calls = fake_hub(tmp_path)
    download.fetch_models(tmp_path, api, fetch)
    path = tmp_path / download.MODELS[0][2] / "model-00001.safetensors"
    path.write_bytes(b"WEIGHTS")
    with pytest.raises(ValueError, match="corrupt"):
        download.fetch_models(tmp_path, api, fetch, verify_only=True)
    calls.clear()
    download.fetch_models(tmp_path, api, fetch)
    assert calls == [(download.MODELS[0][0], "model-00001.safetensors", True)]


def test_truncated_download_is_not_accepted(tmp_path):
    api, fetch, _ = fake_hub(tmp_path)

    def broken(**kwargs):
        result = fetch(**kwargs)
        Path(result).write_bytes(b"")
    with pytest.raises(ValueError, match="integrity"):
        download.fetch_models(tmp_path, api, broken)


def test_wrong_remote_revision_is_rejected(tmp_path):
    api = SimpleNamespace(model_info=lambda *a, **kw: SimpleNamespace(sha="wrong"))
    with pytest.raises(ValueError, match="revision mismatch"):
        download.fetch_models(tmp_path, api, lambda **kw: pytest.fail("must not download"))


def test_missing_shard_blocks_startup(tmp_path):
    api, fetch, _ = fake_hub(tmp_path)
    download.fetch_models(tmp_path, api, fetch)
    (tmp_path / download.MODELS[0][2] / "model-00001.safetensors").unlink()
    with pytest.raises(ValueError, match="model shard"):
        download.check_local_weights(tmp_path)


@pytest.fixture
def model_cli(tmp_path, request):
    weights = tmp_path / "weights"
    api, fetch, _ = fake_hub(weights)
    download.fetch_models(weights, api, fetch)
    # Docker mounts /tmp noexec; executable test doubles use the writable log mount.
    executable_root = Path(os.environ.get("ROS_LOG_DIR", str(tmp_path)))
    executable_root.mkdir(parents=True, exist_ok=True)
    tools = Path(tempfile.mkdtemp(prefix="deployment-bin-", dir=executable_root))
    request.addfinalizer(lambda: shutil.rmtree(tools))
    stub = tools / "docker"
    stub.write_text("""#!/usr/bin/env python3
import json,os,sys
with open(os.environ['DOCKER_CALLS'], 'a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')
if sys.argv[1:3]==['image','inspect'] and os.environ.get('MISSING_IMAGE')=='1': sys.exit(1)
if sys.argv[1:3]==['volume','inspect'] and os.environ.get('MISSING_VOLUME')=='1': sys.exit(1)
""")
    stub.chmod(0o755)
    log = tmp_path / "docker.jsonl"
    env = dict(os.environ, PATH=str(tools) + ":" + os.environ["PATH"], DOCKER_CALLS=str(log),
               INTERNNAV_MODEL_DIR=str(weights), INTERNNAV_ARENA_OUTPUT_DIR=str(tmp_path / "outputs"),
               INTERNNAV_MODEL_PROJECT="only-this-project", INTERNNAV_MODEL_CONTAINER="only-this-container",
               BASH_ENV="", ENV="")
    for name in ("INTERNNAV_MODEL_RUNTIME", "INTERNNAV_MODEL_IMAGE", "MISSING_IMAGE", "MISSING_VOLUME"):
        env.pop(name, None)

    def run(verb, *, mode=None, extra=None, args=()):
        if log.exists():
            log.unlink()
        actual = dict(env, **(extra or {}))
        if mode is not None:
            actual["INTERNNAV_MODEL_RUNTIME"] = mode
        result = subprocess.run([str(ROOT / "scripts/internnav-arena-model"), verb, *args],
                                env=actual, capture_output=True, text=True)
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return result, calls
    return run


def test_standalone_needs_no_external_volumes(model_cli):
    result, calls = model_cli("start", mode="standalone")
    assert result.returncode == 0, result.stderr
    assert calls[0] == ["image", "inspect", "internnav-arena-model:py312-cu124"]
    assert not any(c[:2] == ["volume", "inspect"] for c in calls)
    assert "only-this-project" in calls[-1]
    assert calls[-1][-5:] == ["-d", "--no-build", "--pull", "never", "model"]
    assert not any("preinstalled.yaml" in arg for arg in calls[-1])


def test_preinstalled_remains_default(model_cli):
    result, calls = model_cli("start")
    assert result.returncode == 0, result.stderr
    assert calls[0] == ["image", "inspect", "arena_internnav"]
    assert sum(c[:2] == ["volume", "inspect"] for c in calls) == 3
    assert any("compose.model.preinstalled.yaml" in arg for arg in calls[-1])


@pytest.mark.parametrize("failure", ["MISSING_IMAGE", "MISSING_VOLUME"])
def test_missing_environment_blocks_start(model_cli, failure):
    result, calls = model_cli("start", extra={failure: "1"})
    assert result.returncode == 2
    assert not any(c[0] == "compose" for c in calls)


def test_invalid_mode_does_not_touch_docker(model_cli):
    result, calls = model_cli("start", mode="invalid")
    assert result.returncode == 2 and not calls


def test_missing_weights_never_starts_service(model_cli, tmp_path):
    result, calls = model_cli("start", mode="standalone", extra={"INTERNNAV_MODEL_DIR": str(tmp_path / "absent")})
    assert result.returncode == 2
    assert not any(c[0] == "compose" for c in calls)


@pytest.mark.parametrize("verb", ["stop", "restart", "status", "logs"])
def test_lifecycle_is_scoped_to_one_project_and_service(model_cli, verb):
    result, calls = model_cli(verb, mode="standalone")
    assert result.returncode == 0, result.stderr
    assert calls[-1][0] == "compose" and calls[-1][-1] == "model"
    assert "only-this-project" in calls[-1]
    assert not any(c[0] in ("stop", "rm", "kill", "system") for c in calls)


def test_build_targets_standalone_even_with_default_mode(model_cli):
    result, calls = model_cli("build")
    assert result.returncode == 0, result.stderr
    assert calls[0][0] == "build" and "internnav-arena-model:py312-cu124" in calls[0]


def test_verify_only_mounts_weights_read_only(model_cli):
    result, calls = model_cli("download", args=("--verify-only",))
    assert result.returncode == 0, result.stderr
    assert calls[-1][0] == "run" and calls[-1][-1] == "--verify-only"
    assert any(arg.endswith(":/models:ro") for arg in calls[-1])
