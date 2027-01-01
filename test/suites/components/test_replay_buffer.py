from typing import Optional

import pytest
import torch

from alphazoo.configs.replay_buffer_config import ReplayBufferConfig
from alphazoo.search.mcts.node import Node
from alphazoo.training.game_record import GameRecord
from alphazoo.training.replay_buffer import ReplayBuffer

from ...utils.mocks import MockGame


OLD_SAMPLE_COUNT = 1000
NEW_SAMPLE_COUNT = 30


@pytest.mark.parametrize(
    "merge_count_cap, expected_old_weight",
    [
        (None, OLD_SAMPLE_COUNT / (OLD_SAMPLE_COUNT + NEW_SAMPLE_COUNT)),
        (10, 0.9 ** NEW_SAMPLE_COUNT),
    ],
)
def test_merged_targets_weigh_old_samples(
    merge_count_cap: Optional[int],
    expected_old_weight: float,
) -> None:
    expected_value = -1.0 * expected_old_weight + 1.0 * (1 - expected_old_weight)
    expected_policy = torch.tensor([expected_old_weight, 1 - expected_old_weight])

    buffer = ReplayBuffer(ReplayBufferConfig(merge_count_cap=merge_count_cap))
    for iteration in range(OLD_SAMPLE_COUNT):
        buffer.save_game_record(_one_position_record(value=-1.0, visited_action=0), iteration)
    for iteration in range(OLD_SAMPLE_COUNT, OLD_SAMPLE_COUNT + NEW_SAMPLE_COUNT):
        buffer.save_game_record(_one_position_record(value=1.0, visited_action=1), iteration)

    buffer.shuffle()
    [(_, (value, policy))] = buffer.get_slice(0, 1)
    assert value == pytest.approx(expected_value)
    assert torch.allclose(policy, expected_policy)


def _one_position_record(value: float, visited_action: int) -> GameRecord:
    visited_child = Node(prior=1.0)
    visited_child.increment_visit_count()
    root = Node(prior=0.0)
    root.add_child(visited_action, visited_child)

    record = GameRecord(num_actions=2)
    record.store_step(MockGame(num_actions=2))
    record.store_visit_counts(root)
    record.set_terminal_value(value)
    return record
