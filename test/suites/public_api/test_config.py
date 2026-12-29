import pytest
from pydantic import ValidationError

from alphazoo import AlphaZooConfig


@pytest.mark.parametrize("data, location", [
    ({"verbos": False, "search": {}}, "verbos"),
    ({"scheduler": {"type": "step", "starting_lr": 0.001}, "search": {}}, "scheduler.step.starting_lr"),
    ({"search": {"simulation": {"mcts_simulation": 10}}}, "search.simulation.mcts_simulation"),
])
def test_an_unknown_key_is_rejected_with_its_location(data: dict, location: str) -> None:
    with pytest.raises(ValidationError, match=location):
        AlphaZooConfig.from_dict(data)


def test_known_keys_are_read() -> None:
    config = AlphaZooConfig.from_dict({"scheduler": {"type": "step", "start_lr": 0.001}, "search": {}})

    assert config.scheduler.start_lr == 0.001
