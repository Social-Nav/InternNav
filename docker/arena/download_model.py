"""Download immutable model revisions, reusing only complete, verified files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

MODELS = (
    ("InternRobotics/InternVLA-N1-DualVLN", "a698a9e898b4001621a319e1bc89f02ec715cc86",
     "InternVLA-N1-DualVLN", None),
    ("depth-anything/Depth-Anything-V2-Metric-Hypersim-Small",
     "3bc65d4e14a6786a61acec16453c50e12bf5f338",
     "depth-anything-v2-metric-hypersim-small", "depth_anything_v2_metric_hypersim_vits.pth"),
)


def check_local_weights(root: Path):
    """Check the exact files required by the deployed processor and model loader."""
    checkpoint = root / MODELS[0][2]
    required = ["config.json", "model.safetensors.index.json", "tokenizer_config.json",
                "preprocessor_config.json", "vocab.json", "merges.txt"]
    for name in required:
        path = checkpoint / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty model file: {path}")
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    shards = set(index.get("weight_map", {}).values())
    if not shards:
        raise ValueError("Model index has no weight shards")
    for name in shards:
        path = checkpoint / name
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid model shard path: {name}")
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty model shard: {path}")
    depth = root / MODELS[1][2] / MODELS[1][3]
    if not depth.is_file() or not depth.stat().st_size:
        raise ValueError(f"Missing or empty depth checkpoint: {depth}")


def file_matches(path: Path, sibling):
    if not path.is_file() or path.stat().st_size != sibling.size:
        return False
    lfs = getattr(sibling, "lfs", None)
    sha256 = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
    expected = sha256 or getattr(sibling, "blob_id", None)
    if not expected:
        raise ValueError(f"No integrity hash for {sibling.rfilename}")
    digest = hashlib.sha256() if sha256 else hashlib.sha1()
    if not sha256:
        digest.update(f"blob {sibling.size}\0".encode())
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def fetch_models(root: Path, api, download, *, verify_only=False):
    reports = []
    for repo, revision, directory, selected_file in MODELS:
        info = api.model_info(repo, revision=revision, files_metadata=True)
        if info.sha != revision:
            raise ValueError(f"Model revision mismatch: {repo}: {info.sha}")
        siblings = [s for s in info.siblings if selected_file is None or s.rfilename == selected_file]
        if not siblings:
            raise ValueError(f"No checkpoint files found: {repo}")
        report = {"repo": repo, "revision": revision, "reused": 0, "downloaded": 0, "files": {}}
        for sibling in siblings:
            name = sibling.rfilename
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"Invalid model file path: {name}")
            path = root / directory / name
            if file_matches(path, sibling):
                report["reused"] += 1
            else:
                if verify_only:
                    raise ValueError(f"Missing or corrupt file at pinned revision: {path}")
                download(repo_id=repo, revision=revision, filename=name,
                         local_dir=root / directory, force_download=path.is_file())
                if not file_matches(path, sibling):
                    raise ValueError(f"Downloaded model file failed integrity check: {path}")
                report["downloaded"] += 1
            report["files"][name] = {"size": sibling.size, "blob_id": sibling.blob_id,
                                     "sha256": getattr(getattr(sibling, "lfs", None), "sha256", None)}
        reports.append(report)
    check_local_weights(root)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Verify pinned remote hashes without downloading")
    parser.add_argument("--check-local", action="store_true", help="Check startup files locally without network or SDK")
    args = parser.parse_args()
    root = Path(os.environ.get("INTERNNAV_MODEL_DIR", "/models"))
    if args.check_local:
        check_local_weights(root)
        print(f"Local InternNav checkpoints complete: {root}")
        return
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError
    try:
        models = fetch_models(root, HfApi(), hf_hub_download, verify_only=args.verify_only)
    except HfHubHTTPError as exc:
        if exc.response is not None and exc.response.status_code in (401, 403):
            raise SystemExit("Hugging Face access denied; obtain model access and pass HF_TOKEN, then retry.") from exc
        raise
    output = Path(os.environ.get("INTERNNAV_DOWNLOAD_REPORT", "/outputs/download.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".tmp")
    pending.write_text(json.dumps({"models": models, "verify_only": args.verify_only}, indent=2) + "\n")
    pending.replace(output)
    print(json.dumps({"report": str(output), "models": [{k: v for k, v in r.items() if k != "files"} for r in models]}))


if __name__ == "__main__":
    main()
