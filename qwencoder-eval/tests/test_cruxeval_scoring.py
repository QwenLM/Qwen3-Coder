import runpy
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from numpy.testing import assert_allclose


class CruxEvalScoringTest(unittest.TestCase):
    def test_rejected_generations_count_as_failed_attempts(self):
        root = Path(__file__).resolve().parents[1]
        reference = ("def f(x): return x + 1", "1", "2")
        for prefix in ("base/benchmarks", "instruct"):
            path = root / prefix / "cruxeval/evaluation/utils_general.py"
            for mode in ("input", "output"):
                with self.subTest(prefix=prefix, mode=mode):
                    executor = Mock()
                    executor.check_correctness.return_value = True
                    with patch.dict("sys.modules", {"utils_execute": executor}):
                        scoring = runpy.run_path(str(path))
                    results = scoring["evaluate_score"]((["2", "f(1)"], reference, mode))
                    expected = [False, True] if mode == "input" else [True, False]
                    self.assertEqual(results, expected)
                    assert_allclose(scoring["pass_at_k"](len(results), sum(results), 1), 0.5)
                    executor.check_correctness.assert_called_once()


if __name__ == "__main__":
    unittest.main()
