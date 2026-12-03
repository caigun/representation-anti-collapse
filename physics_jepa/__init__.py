"""Baseline entry points layered on the pinned upstream physics_jepa package."""

from pathlib import Path

_upstream = (
    Path(__file__).resolve().parents[1] / ".upstream" / "physical-representation-learning"
    / "physics_jepa"
)
if not _upstream.is_dir():
    raise ImportError("Upstream source is missing. Run python3 scripts/bootstrap-upstream.py.")
__path__.append(str(_upstream))
