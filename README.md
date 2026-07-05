# AlphaZoo

**Optimized, standalone AlphaZero implementation with native support for [PettingZoo](https://github.com/Farama-Foundation/PettingZoo) and [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) environments.**

AlphaZoo is a fast, easy-to-use AlphaZero engine written entirely in Python(3.14) and PyTorch. Hand it an environment and a network, call `train()`, and it learns the game from scratch through self-play. It was designed to be trainable on your home computer, but it can also adapt to multi-node clusters using [Ray](https://github.com/ray-project/ray).

## Games

AlphaZoo targets the setting AlphaZero was built for: **two-player zero-sum (or single-player), deterministic, fully-observable games with a discrete action space.**

Any [PettingZoo](https://pettingzoo.farama.org/) (AEC) or [Gymnasium](https://gymnasium.farama.org/) environment that fits works out of the box; for anything else, you implement the [`IAlphazooGame`](src/alphazoo/ialphazoo_game.py) interface directly. These environments are included in the test suite:

| Game | Players | Environment |
|------|:---:|------|
| Tic-Tac-Toe | 2 | `tictactoe_v3` (PettingZoo) |
| Connect Four | 2 | `connect_four_v3` (PettingZoo) |
| Go | 2 | `go_v5` (PettingZoo) |
| Chess | 2 | `chess_v6` (PettingZoo) |
| Frozen Lake | 1 | `FrozenLake-v1` (Gymnasium) |

## Features

### Performance
<dl>
<dt>✅ <strong>Inference cache</strong></dt>
<dd>Repeated positions skip the network entirely during search.</dd>
<dt>✅ <strong>Batched inference server</strong></dt>
<dd>Self-play workers pool their evaluations into GPU batches.</dd>
<dt>✅ <strong>Multi-GPU</strong></dt>
<dd>Inference is sharded across every GPU on the machine or cluster.</dd>
<dt>✅ <strong>Zero-copy shared memory</strong></dt>
<dd>On a single machine, workers exchange data with the inference server through shared memory, avoiding serialization overhead.</dd>
</dl>

### Data
<dl>
<dt>✅ <strong>Deduplicating replay buffer</strong></dt>
<dd>Identical positions are merged instead of stored repeatedly, improving data efficiency.</dd>
<dt>✅ <strong>Reanalyse</strong></dt>
<dd>Old positions are periodically re-searched with fresh MCTS to refresh their targets.</dd>
<dt>✅ <strong>Configurable value perspective</strong></dt>
<dd>Interpret values from the current player's side (as in AlphaZero) or from a fixed absolute side.</dd>
<dt>✅ <strong>Flexible batching and losses</strong></dt>
<dd>Sample-based or epoch-based data extraction, with a choice of policy and value losses (KL, cross-entropy, MSE, and more).</dd>
</dl>

### Search
<dl>
<dt>✅ <strong>Multi-threaded search</strong></dt>
<dd>Each search runs its simulations across multiple threads, using virtual loss to keep them exploring different paths.</dd>
<dt>✅ <strong>Configurable exploration</strong></dt>
<dd>Beyond the usual root noise and temperature schedule, it adds knobs like prior temperature and value scaling.</dd>
</dl>

### General
<dl>
<dt>✅ <strong>Any environment, any network</strong></dt>
<dd>Bring your own env and network, AlphaZoo handles the rest.</dd>
<dt>✅ <strong>Runs anywhere</strong></dt>
<dd>The same code runs on a single machine or scales across a multi-node cluster, sequentially or fully asynchronously.</dd>
<dt>✅ <strong>GPU-accelerated</strong></dt>
<dd>Both training and inference run on the GPU.</dd>
<dt>✅ <strong>Save and resume</strong></dt>
<dd>Thread-safe methods to snapshot and restore the full training state (weights, optimizer, scheduler, replay buffer), even mid-run.</dd>
<dt>✅ <strong>Learning-rate schedules</strong></dt>
<dd>Step, linear, or sine, with plenty of customization.</dd>
<dt>✅ <strong>Standalone MCTS utilities</strong></dt>
<dd>Utility functions to run a network-guided or network-free search on any environment in a single call.</dd>
</dl>

### Extras
A couple of more specialised features, carried over from the research project AlphaZoo grew out of:

<dl>
<dt>✅ <strong>Recurrent "thinking" networks</strong></dt>
<dd><a href="https://github.com/aks2203/deep-thinking">DeepThinking</a>-style nets (via <code>AlphaZooRecurrentNet</code>) that iterate on a hidden state and can run for more iterations at test time than in training.</dd>
<dt>✅ <strong>Progressive loss</strong></dt>
<dd>Also from DeepThinking; trains recurrent nets to produce good outputs at any iteration count.</dd>
</dl>

## Roadmap

Planned additions:

<dl>
<dt>⬜ <strong>Gumbel action selection</strong></dt>
<dd>The Gumbel AlphaZero method for stronger play at low simulation counts.</dd>
<dt>⬜ <strong>Network quantization</strong></dt>
<dd>Lower-precision inference for higher self-play throughput.</dd>
</dl>

## Installation

AlphaZoo isn't published on PyPI yet, but it is straightforward to install from source. The [installation guide](docs/install.md) walks through the full setup - Python 3.14, GPU drivers, and the package itself.

## Quick Start

Pass an environment, a network, and a config, then call `train()`.

A network is any `AlphaZooNet` - an `nn.Module` whose `forward(x)` returns `(policy_logits, value_estimate)`:

```python
import torch
import torch.nn as nn
from pettingzoo.classic import connect_four_v3

from alphazoo import AlphaZoo, AlphaZooConfig, AlphaZooNet
from alphazoo.configs.alphazoo_config import RunningConfig, SequentialConfig


class MyNet(AlphaZooNet):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(6 * 7 * 2, 64)
        self.policy_head = nn.Linear(64, 7)
        self.value_head = nn.Linear(64, 1)

    def forward(self, x):
        x = torch.relu(self.fc(x.flatten(1)))
        return self.policy_head(x), torch.tanh(self.value_head(x))


config = AlphaZooConfig(
    running=RunningConfig(
        running_mode="sequential",
        num_gamers=4,
        training_steps=500,
        sequential=SequentialConfig(num_games_per_step=12),
    ),
)

trainer = AlphaZoo(env=connect_four_v3.env(), config=config, model=MyNet())
trainer.train()
```

## Configuration

Every config field has a default, so you only specify what you want to change. See the [Configuration Reference](docs/configuration.md) for the complete tree, or the [example config](src/alphazoo/configs/examples/connect_four.yaml) for a full example.

## Advanced Usage

The [advanced usage guide](docs/details.md) covers recurrent networks, custom games, training callbacks and early stopping, and saving and resuming from checkpoints.


## Acknowledgements

AlphaZoo owes a lot to the open-source community around AlphaZero and MuZero. It drew inspiration and ideas from, among others:

- [AlphaZero.jl](https://github.com/jonathan-laurent/AlphaZero.jl)
- [KataGo](https://github.com/lightvector/KataGo)
- [LightZero](https://github.com/opendilab/LightZero)
- [alpha-zero-general](https://github.com/suragnair/alpha-zero-general)
- [muzero-general](https://github.com/werner-duvaud/muzero-general)

Thank you to everyone who built and shared them.

## References

- [PettingZoo documentation](https://pettingzoo.farama.org/index.html)
- [Gymnasium documentation](https://gymnasium.farama.org/)
- [AlphaZero (Silver et al., 2018)](https://www.science.org/doi/10.1126/science.aar6404)
- [Configuration Reference](docs/configuration.md)
