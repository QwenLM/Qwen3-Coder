import random
from unittest.mock import patch

import pytest

from tau_bench.envs.base import Env
from tau_bench.types import Task


@pytest.mark.parametrize("initial_index", [None, 0])
def test_random_task_selection_stays_inside_single_task_split(initial_index):
    task = Task(user_id="u", actions=[], instruction="hello", outputs=[])
    with patch("tau_bench.envs.base.load_user") as load_user, \
            patch("tau_bench.envs.base.random", random.Random(0)):
        load_user.return_value.reset.return_value = "hello"
        env = Env(dict, [], [task], "", [], "llm", "mock", task_index=initial_index)
        assert env.task_index == 0
        assert env.reset().info.task == task
        assert env.task_index == 0
