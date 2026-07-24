import math

from axiomrl.algorithms.muzero import _Node, _puct_score


def test_puct_score_includes_edge_reward_and_discounted_child_value() -> None:
    parent = _Node(prior=1.0, visit_count=4)
    child = _Node(prior=0.0, reward=2.0, visit_count=2, value_sum=6.0)

    score = _puct_score(parent, child, pb_c_base=1.0, pb_c_init=1.0, discount=0.5)

    assert math.isclose(score, 3.5)
