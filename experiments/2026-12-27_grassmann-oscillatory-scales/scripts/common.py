"""Shared paths and existing ADP implementations. No simulator imports."""
# ruff: noqa: E402

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE.parent / "2026-12-26_grassmann-windows/scripts")]
from pooled import _evaluate_hermites, _hermite_indices, refine

from ADP.solver.grassman import solve

__all__ = ["HERE", "ROOT", "_evaluate_hermites", "_hermite_indices", "refine", "solve"]
