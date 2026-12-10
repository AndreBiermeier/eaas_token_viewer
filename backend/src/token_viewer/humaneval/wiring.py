"""Which controller the comparison uses: the one place to plug in your own.

The token viewer keeps its own wiring.py. This module does the same for the
comparison, so that adding the comparison changes no line of the other one.
"""

from pathlib import Path

from token_viewer.humaneval.controller import ComparisonController
from token_viewer.humaneval.store import (
    PATH_TO_CUSTOM_TASKS,
    PATH_TO_TASKS,
    RUNS_DIRECTORY,
    RunStore,
)
from token_viewer.humaneval.store_controller import StoreComparisonController


def build_comparison_controller() -> ComparisonController:
    """Return a new controller for the comparison, with its model."""
    backend = Path(__file__).resolve().parents[3]
    return StoreComparisonController(
        RunStore(
            backend / RUNS_DIRECTORY,
            backend / PATH_TO_TASKS,
            backend / PATH_TO_CUSTOM_TASKS,
        )
    )
