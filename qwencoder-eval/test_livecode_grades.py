import runpy
from pathlib import Path

import pytest


@pytest.mark.parametrize("runner", [
    "instruct/livecode_bench/lcb_runner",
    "reasoning/livecode_bench_cot/lcb_runner_cq",
])
def test_no_test_outcomes_cannot_pass(runner):
    path = Path(__file__).parent / runner / "evaluation" / "pass_k_utils.py"
    grading = runpy.run_path(str(path))
    results = {0: [[], [1, 1], [-1]]}
    grades = grading["extract_instance_results"](results)
    assert grades == [[False, True, False]]
    metrics = grading["compute_metrics_from_results"](results, k_list=[1, 3])
    assert metrics["pass@1"] == pytest.approx(1 / 3)
    assert metrics["detail"]["pass@3"] == {0: 1.0}
