"""
Base class of assertions for end-to-end training tests. Each test runs the
training loop itself and then calls these to check the outcome.
"""

import torch


class EndToEndTest:

    def assert_run_completed(self, trainer, config) -> None:
        assert trainer.current_step == config.running.training_steps - 1, (
            f"expected to reach step {config.running.training_steps - 1}, got {trainer.current_step}"
        )
        assert len(trainer.replay_buffer) > 0, "expected self-play to fill the replay buffer"

    def assert_weights_changed(self, weights_before, weights_after) -> None:
        assert any(
            not torch.equal(weights_before[name], weights_after[name])
            for name in weights_after
        ), "expected at least one network weight to change during training"

    def assert_metrics_produced(self, metrics) -> None:
        assert metrics, "expected public metrics to be produced during training"
