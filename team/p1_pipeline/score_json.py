"""Run the course's score.py on exported codes and save the numbers as JSON (owner: P1).

    python -m team.p1_pipeline.score_json RUN_DIR/embeddings.npz            # val (every run)
    python -m team.p1_pipeline.score_json RUN_DIR/embeddings.npz --test     # test (Day 6, final models only)

team/p1_pipeline/score.py is an unmodified copy of the course file; this wrapper
only calls its score() function, so the numbers are identical to running
`python team/p1_pipeline/score.py FILE`. With --test it also runs the course CLI
itself and saves its receipt lines, which go into the submission.
Output: score-val.json or score-test.json (+ score-test.txt) next to the .npz.
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

SCORE_PY = Path(__file__).with_name("score.py")


def official():
    spec = importlib.util.spec_from_file_location("course_score", SCORE_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("npz", type=Path)
    parser.add_argument("--test", action="store_true", help="test split: final models only, once")
    parser.add_argument("--data", help="active_matter folder (default: $THE_WELL_DATA_DIR/active_matter)")
    args = parser.parse_args()
    data_dir = args.data or Path(os.environ.get("THE_WELL_DATA_DIR", ".")) / "active_matter"
    split = "test" if args.test else "val"

    score = official()
    (frames, dim), (penalty, linear), (k, knn) = score.score(str(args.npz), data_dir, split)
    result = {
        "file": str(args.npz), "split": split, "num_frames": frames, "dimension": dim,
        "linear": {"alpha": float(linear[0]), "zeta": float(linear[1]), "mse": float(linear.mean()),
                   "ridge_penalty": float(penalty)},
        "knn": {"alpha": float(knn[0]), "zeta": float(knn[1]), "mse": float(knn.mean()), "k": int(k)},
        "mean_of_linear_and_knn": float((linear.mean() + knn.mean()) / 2),
        "score_py_fingerprint": score.fingerprint(SCORE_PY),
    }
    out = args.npz.with_name(f"score-{split}.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)

    if args.test:  # the official CLI prints the receipt lines for the submission
        cli = [sys.executable, str(SCORE_PY), "--test", "--data", str(data_dir), str(args.npz)]
        receipt = subprocess.run(cli, check=True, capture_output=True, text=True).stdout
        args.npz.with_name("score-test.txt").write_text(receipt)
        print(receipt, flush=True)


if __name__ == "__main__":
    main()
