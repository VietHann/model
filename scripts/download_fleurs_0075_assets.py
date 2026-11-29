#!/usr/bin/env python3
"""Download and hash-check the two pinned official FLEURS 0040/0075 assets."""
import argparse
import hashlib
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download


REPO = "google/fleurs"
REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FILES = {
    "test.tsv": {
        "repo_path": "data/vi_vn/test.tsv",
        "size": 613728,
        "sha256": "eb744c2be5f677b49c35527d428a4f647294bd0f67abd790c296e91efaaffb93",
    },
    "test.tar.gz": {
        "repo_path": "data/vi_vn/audio/test.tar.gz",
        "size": 544139865,
        "sha256": "b359261216ef14b8eea159abce794e270c2a0be903218cf1e1e8f7c7c1565b5c",
    },
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for filename, expected in FILES.items():
        destination = args.output_dir / filename
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite existing asset: {destination}")
        cached = Path(hf_hub_download(
            repo_id=REPO,
            repo_type="dataset",
            filename=expected["repo_path"],
            revision=REVISION,
        ))
        size = cached.stat().st_size
        file_hash = digest(cached)
        if size != expected["size"] or file_hash != expected["sha256"]:
            raise RuntimeError(
                f"integrity mismatch for {filename}: size={size}, sha256={file_hash}"
            )
        shutil.copyfile(cached, destination)
        summary.append({"file": filename, "bytes": size, "sha256": file_hash})
    print({"repo": REPO, "revision": REVISION, "assets": summary})


if __name__ == "__main__":
    main()
