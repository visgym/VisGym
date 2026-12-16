"""Exercise actual parser, matrix update, renderer, and terminal reward."""
import ast

import numpy as np
import pytest

from gymnasium.envs.mental_rotation_3d_cube import MentalRotation3DCubeEnv


@pytest.mark.parametrize("seed", [660121, 660122, 660123])
@pytest.mark.parametrize("frame", ["object", "world"])
@pytest.mark.parametrize("strategy", ["by-axis", "pad1_by-axis", "pad3_by-axis", "axis-angle"])
def test_cube_solver_submits_legal_actions(frame, strategy, seed):
    env = MentalRotation3DCubeEnv(action_frame=frame)
    try:
        env.reset(seed=seed)
        actions = env.solve(strategy=strategy)
        assert actions[-1] == "('stop', 'stop')" and len(actions) <= 20
        if strategy == "by-axis":
            # A single-axis rotation cannot distinguish the frame conventions.
            assert len(actions[:-1]) >= 2
        for index, action in enumerate(actions):
            ast.literal_eval(action)
            _, reward, terminated, truncated, info = env.step(action)
            assert info["env_feedback"] == "Action executed successfully."
            assert not truncated
            assert terminated == (index == len(actions) - 1)
            assert reward == float(terminated)
        assert np.rad2deg(info["rotation_error"]) < 0.25
    finally:
        env.close()
