"""Fetch and verify the unmodified pinned upstream checkout."""

import argparse
import errno
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / ".upstream" / "physical-representation-learning"
URL = "https://github.com/helenqu/physical-representation-learning.git"
REVISION = "bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db"


def git(directory, *args):
    result = subprocess.run(["git", "-C", directory, *args], text=True, capture_output=True)
    if result.returncode:
        raise SystemExit(result.stderr.strip() or f"Git command failed: {' '.join(args)}")
    return result.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the existing checkout without fetching.")
    args = parser.parse_args()
    if not UPSTREAM.exists():
        if args.check:
            raise SystemExit("Upstream source is missing. Run python3 scripts/bootstrap-upstream.py.")
        UPSTREAM.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=UPSTREAM.parent) as temporary:
            checkout = Path(temporary)
            git(checkout, "init", "-q")
            git(checkout, "fetch", "--depth=1", URL, REVISION)
            git(checkout, "checkout", "--detach", "-q", "FETCH_HEAD")
            try:
                checkout.rename(UPSTREAM)
            except OSError as error:
                if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not UPSTREAM.is_dir():
                    raise

    if git(UPSTREAM, "rev-parse", "HEAD") != REVISION:
        raise SystemExit("Upstream source has an unexpected revision. Restore the pinned checkout.")
    if git(UPSTREAM, "status", "--porcelain"):
        raise SystemExit("Upstream source has local changes. Use an unmodified pinned checkout.")
    print(f"Upstream source ready at {REVISION}.")


if __name__ == "__main__":
    main()
