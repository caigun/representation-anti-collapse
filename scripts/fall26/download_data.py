"""Download and verify the official, pinned Active Matter HDF5 splits."""
import argparse
import hashlib
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def checksum(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            sha.update(chunk)
    return sha.hexdigest()


def fetch(root, url, entry):
    path = root / entry["path"]
    if path.exists() and path.stat().st_size == entry["bytes"]:
        if checksum(path) == entry["sha256"]:
            print(f"Verified {entry['path']}", flush=True)
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    cmd = ["curl", "--fail", "--location", "--silent", "--show-error",
           "--retry", "3", "--connect-timeout", "20", "--speed-time", "60",
           "--speed-limit", "16384", "--output", str(partial), url + entry["path"]]
    if not partial.exists() or partial.stat().st_size != entry["bytes"]:
        result = subprocess.run(cmd + ["--continue-at", "-"], check=False)
        if result.returncode == 33:
            subprocess.run(cmd, check=True)
        else:
            result.check_returncode()
    if partial.stat().st_size != entry["bytes"] or checksum(partial) != entry["sha256"]:
        partial.unlink()
        raise ValueError(f"Dataset integrity check failed for {entry['path']}")
    partial.replace(path)
    print(f"Downloaded and verified {entry['path']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_directory", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("active_matter_manifest.json").read_text())
    url = f"https://huggingface.co/datasets/{manifest['repository']}/resolve/{manifest['revision']}/"
    root = args.data_directory
    root.mkdir(parents=True, exist_ok=True)
    stamp = root / "dataset-revision.txt"
    stamp.unlink(missing_ok=True)
    entries = sorted(manifest["shards"], key=lambda e: e["path"].startswith("data/test/"))
    outstanding = 0
    for entry in entries:
        path = root / entry["path"]
        partial = path.with_suffix(".partial")
        if not path.exists():
            outstanding += max(0, entry["bytes"] - (partial.stat().st_size if partial.exists() else 0))
    if shutil.disk_usage(root).free < outstanding:
        raise OSError("Insufficient scratch space for the remaining Active Matter shards")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda entry: fetch(root, url, entry), entries))
    temporary = stamp.with_suffix(".tmp")
    temporary.write_text(manifest["revision"] + "\n")
    temporary.replace(stamp)


if __name__ == "__main__":
    main()
