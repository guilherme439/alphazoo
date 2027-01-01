[Reference document for LLM agents. Human-facing docs live in README.md and the rest of docs/.]

# alphazoo — Project Overview

Standalone AlphaZero implementation with PettingZoo compatibility. Trains neural networks to play two-player zero-sum board games via MCTS-guided self-play. Built on Ray and PyTorch.

# Summary of the current codebase state:

## Entry Point

Used programmatically:
```python
from alphazoo import AlphaZoo, AlphaZooConfig
trainer = AlphaZoo(env=pettingzoo_aec_env, config=config, model=my_net)
trainer.train(on_step_end=callback)
```

`train(on_step_end=None, on_heartbeat=None)` accepts two optional callbacks, both cooperative stop hooks that return `False` to end the run:
- `on_step_end(az, step, public_metrics)` runs after each completed step.
- `on_heartbeat(az)` runs on every heartbeat poll: once at the top of each training step and once per early buffer-fill iteration, so it can stop the run during the fill phase as well as during training.

When either callback returns `False`, `train` raises the internal `_StopTraining` signal, which `ExceptionHandler` treats as a clean exit and routes into graceful shutdown. Any other return value continues.

The model must subclass either `AlphaZooNet` or `AlphaZooRecurrentNet` (both from `alphazoo.networks`):
- **`AlphaZooNet`**: standard network. `forward(x) -> (policy_logits, value_estimate)`.
- **`AlphaZooRecurrentNet`**: recurrent network. `forward(x, iters_to_do, interim_thought=None) -> ((policy_logits, value_estimate), interim_thought)`. Requires a `RecurrentConfig` in `AlphaZooConfig`.

## Architecture

### Training Orchestrator (`alphazoo.py`)

`AlphaZoo` class manages the full training loop:
1. **Self-play phase** (`_run_selfplay`): delegates to the `SelfPlayCoordinator`, which drives the `Gamer` actors (each connected to the inference server, see Inference) and returns the games played this step; their trajectories are stored in a `ReplayBuffer`.
2. **Network training phase** (`_train_network`): samples batches from replay buffer, computes policy + value loss, backprops
3. **Model distribution**: updated weights pushed to the inference server via `publish_model(state_dict)`. The state dict is sourced from `NetworkTrainer.get_state_dict()` so the orchestrator doesn't reach into the training-side `ModelHost` directly.

`_setup_actors` builds three coordinators and returns them to `train`, which starts them before the loop: the `SelfPlayCoordinator` (self-play), the `ReanalyseCoordinator` (reanalyse, a Ray actor, present only when reanalyse is enabled), and the `InferenceServer` (inference). Each exposes a uniform `alive()`; every step (and every early buffer-fill iteration) the driver calls `_heartbeat()`, which polls all three so that a worker which died inside an unawaited long-running future surfaces its exception in the main loop instead of hanging silently, and then invokes the `on_heartbeat` callback when one was passed to `train`.

The orchestrator creates two `ModelHost` instances at init: one with `training=True` (handed to `NetworkTrainer`) and one with `training=False` (handed to the inference server). See the Model Host section below.

**Checkpointing**: `AlphaZoo.save(path, save_model=True, iteration=None)` writes a checkpoint directory containing `optimizer.ckpt`, `scheduler.ckpt`, `replay_buffer.ckpt`, an optional `model.pt` (the TorchScript model, see below), and a `metadata.json` (`{format_version, iteration}`) written first. The metadata stamps the checkpoint with `iteration` (the current step when omitted) and is a label, not a completion marker: loads validate completeness through the presence of each requested component file. Each component is written atomically by `CheckpointUtils` - serialized into alphazoo's own temp directory (`$XDG_CACHE_HOME/alphazoo/tmp`, else `~/.cache/alphazoo/tmp`) and then `os.replace`d onto its destination, falling back to a non-atomic move when the temp directory and destination are on different filesystems - under its owner's `threading.Lock` (the `synchronized` decorator on `ReplayBuffer.write_to` / `NetworkTrainer.write_to`, both guarded against the per-step buffer mutations and the `optimizer.step()`/`scheduler.step()`), so `save` is thread-safe with no in-memory copy and can run from a background thread, though for point-in-time consistency across files it should be called between training steps (e.g. from `on_step_end`). `AlphaZoo.load(path, *, load_model, load_optimizer, load_scheduler, load_replay_buffer, load_iteration, model_strict)` restores the selected components into a constructed instance; `metadata.json` is required and its `format_version` validated. `AlphaZoo.from_checkpoint(path, env, config, model=None, **flags)` constructs then loads, reconstructing the network from `model.pt` when `model` is omitted (requires `save_model=True` at save time). The `get_*_state_dict` accessors remain as raw, non-thread-safe probes.

**Model serialization**: every network is held as a TorchScript module (see Model Host), so `model.pt` is a `torch.jit.save` archive rather than a pickle. It carries the compiled forward code alongside the weights, so `from_checkpoint(model=None)` reconstructs a working, trainable module through `torch.jit.load` without the original network class. Whether the network is recurrent is embedded in the archive's `_extra_files` (`is_recurrent`), since a scripted module no longer carries its base class; `CheckpointUtils.save_scripted_model` / `load_scripted_model` own that convention. A model that the TorchScript compiler rejects (e.g. a custom `autograd.Function`) must be checkpointed with `save_model=False`, letting the owner persist and rebuild the network itself.

TorchScript is in an upstream transition period: `torch.jit.save`/`load` emit a deprecation warning on Python 3.14+ that points at `torch.export` as the successor. As of torch 2.12, `torch.export` round-trips static networks as trainable modules but pins non-tensor forward arguments to their traced values, so a recurrent net exported with one `iters_to_do` rejects every other value - which is why serialization stays on TorchScript. Revisit if a torch release lifts that limitation or the jit path breaks.

Two execution modes, both implemented inside `SelfPlayCoordinator.play_step()`:
- **Sequential**: the coordinator submits `num_games_per_step` games to an internal `ray.util.ActorPool` of gamers and waits for all of them. Self-play and training never overlap.
- **Asynchronous**: gamers run `play_forever()`, pushing finished games onto an internal queue. Each step the coordinator polls `collect_completed_games()` until `update_delay` elapses, or - when `min_num_games` is set - until at least that many games have been collected (whichever comes first).

### MCTS (`search/`)

- `Explorer` (`explorer.py`): public facade. Lazily constructs an `AlphazeroMCTS` or `TraditionalMCTS` on first use of its two entry points: `run_alphazero_mcts(game, root_node, inference_clients, use_exploration_noise=False, use_action_exploration=False)` (network-guided, used by `Gamer` during self-play with subtree reuse across moves) and `run_traditional_mcts(game, root_node, use_action_exploration=False)` (uniform priors + random rollouts to terminal, no network).
- `MCTS` (`mcts/mcts.py`): abstract base holding the tree walk, PUCT scoring, virtual-loss bookkeeping, backprop, action selection, and root exploration noise. Subclasses implement `_expand_node(node, game) -> float`. `_run_search` takes `use_exploration_noise` and `use_action_exploration` flags so callers decide per run whether to perturb root priors and how to pick the final action.
- `AlphazeroMCTS` (`mcts/alphazero_mcts.py`): `_expand_node` queries an `IInferenceClient` (one per search thread, bound via the pool's `initializer`) for the policy prior and value estimate at the leaf.
- `TraditionalMCTS` (`mcts/traditional_mcts.py`): `_expand_node` installs uniform priors over legal actions and estimates the leaf's value with a random rollout to terminal.
- `select_action_with_alphazero_mcts(env, model, search_config, obs_space_format, is_recurrent, recurrent_iterations)` (`utils.py`): top-level one-shot helper for external consumers. Wraps a PettingZoo env, builds a `LpcInferenceReplica` around `model` (in-process, no Ray), runs a fresh network-guided tree, returns the action.
- `select_action_with_traditional_mcts(env, search_config, obs_space_format)` (`utils.py`): top-level one-shot helper for external consumers. Wraps a PettingZoo env, runs a fresh tree with uniform priors and random rollouts, returns the action. No network involved.
- `Node` (`mcts/node.py`): tree node with visit counts, values, children, priors
- Action selection: softmax over visit counts early (exploration), argmax late (exploitation), with epsilon fallback
- Dirichlet noise at root for training diversity (AlphaZero mode only)

### Game Interface (`ialphazoo_game.py`)

`IAlphazooGame` ABC defines the game interface AlphaZoo needs:
- `reset()`, `step(action)`, `clone()`
- `is_terminal()`, `terminal_value()`, `current_player()`, `move_count()`
- `encode_state()` (current position as a network-input tensor), `legal_actions_mask()` (1-D float32 mask over actions)
- `state_shape()` and `action_shape()` are implemented; `state_size()` and `action_size()` are concrete defaults (product of the corresponding shape)
- `serialize(game) -> bytes` and `deserialize(data) -> IAlphazooGame` (both `@staticmethod`; concrete defaults using `cloudpickle.dumps` / `cloudpickle.loads`; overridable for games whose state does not survive a cloudpickle round-trip). Used by `GameEncoder` on the reanalyse path.

Two built-in implementations of `IAlphazooGame` are provided. `AlphaZoo(env=...)` selects one through `EnvUtils.wrap` (`_internal_utils/env.py`): an `IAlphazooGame` is used as-is, a `gymnasium.Env` is wrapped in `GymWrapper`, and anything else is treated as a PettingZoo AECEnv and wrapped in `PettingZooWrapper`. Both wrappers share `EnvUtils.action_shape` and `EnvUtils.encode_observation` for their state/action conversion.
- `PettingZooWrapper` (`envs/pettingzoo_wrapper.py`): for PettingZoo AECEnv environments (two-player games).
- `GymWrapper` (`envs/gym_wrapper.py`): for single-agent Gymnasium environments with a `Discrete` action space. The agent is always player 1 (absolute value perspective); `terminal_value()` returns the reward of the terminating transition (suited to sparse, terminal-reward games); `Discrete` observations are one-hot encoded; `legal_actions_mask()` is all-ones.

### Self-Play Records (`training/game_record.py`, `training/replay_buffer.py`)

`GameRecord` stores per-game trajectories: internal arrays `_states`, `_players`, `_policies`, and (when reanalyse is enabled) `_games` carrying encoded `bytes` snapshots of the game taken before each MCTS run. The public surface is `store_step(game)`, `store_visit_counts(root_node)`, `set_terminal_value(value)`, `make_target(i)`, `get_state(i)`, `get_game(i)`, and `__len__`. `store_step` encodes the live game through the `GameEncoder` passed at construction; when no encoder is given, snapshots are skipped.

`ReplayBuffer` accumulates positions locally in the trainer process and serves training batches. The buffer is keyed by a deterministic 64-bit `blake2b` hash of each state's raw bytes. When the same state is encountered again, its `value` and `policy` targets are updated via a running mean rather than appended as a separate entry (in which a new sample never weighs less than `1 / merge_count_cap`, when it is set), and the entry is moved to the end of the buffer's FIFO order — so frequently-seen positions (typically openings) keep their accumulated stats and don't age out. `window_size` caps the number of unique positions, not raw observations; eviction is LRU on the merged-or-inserted timestamp.

Each `BufferEntry` has `state`, `value`, `policy`, `count`, `last_update`, and `game_snapshot: bytes | None` (the encoded game). The snapshot is populated only when reanalyse is enabled — `None` otherwise.

Two auxiliary structures keep sampling O(1): a parallel `_shuffled_keys` list (used for both `get_sample` and `get_slice`) and a `_key_to_shuffled_idx` reverse map used to do O(1) swap-and-pop on eviction. `shuffle()` randomizes `_shuffled_keys` in place and sets `_valid_shuffle = True`; any subsequent insert/evict flips that flag and `get_slice` emits a warning if called while invalid. `_evict_oldest` and `pop_oldest(n)` both go through `_pop_head` which performs the swap-and-pop.

### Reanalyse (`training/reanalyse/`)

When `learning.replay_buffer.reanalyse.enabled`, `_setup_actors` builds a `ReanalyseCoordinator` Ray actor that owns a pool of `num_workers` `Reanalyser` actors (`max_concurrency=2`, scheduled `SPREAD`) and an internal `queue.Queue` of pending work. The coordinator exposes `start()`, `enqueue(requests)`, `get_work()`, `collect_results()`, `alive()`, `get_pids()`, and `stop()`. On `start()` each worker runs a `run(coordinator)` loop: it pulls a batch of `ReanalyseRequest`s via `get_work()` (which blocks until at least one is queued, then drains a per-worker share of the queue), re-runs `Explorer.run_alphazero_mcts` on the game its `GameEncoder` decodes from each `request.entry.game_snapshot`, computes `policy = TrainingUtils.policy_from_root_visits(root, num_actions)` and `value = root.value()`, and buffers the resulting `ReanalyseResult` for the driver to collect.

At the start of each training step, `AlphaZoo._run_reanalyse`:
1. Collects any finished results from the coordinator (`collect_results()`) and applies each via `ReplayBuffer.apply_reanalyse_result`, decrementing the tracked `_reanalyse_backlog`.
2. If `positions_per_step > 0` and `ReplayBuffer.fill_ratio() >= min_buffer_fill_ratio`, calls `ReplayBuffer.pop_oldest(positions_per_step)`, wraps each popped entry in a `ReanalyseRequest`, and hands the batch to the coordinator via `enqueue(requests)` (adding to `_reanalyse_backlog`).

Popped entries are held out of the buffer while in flight — they cannot be sampled, evicted, or merged into by self-play. `apply_reanalyse_result` builds a "reanalysed" `BufferEntry` (count += 1, value running-mean-update with the MCTS value, policy replaced by the MCTS policy) and hands it to `ReplayBuffer._add_to_buffer`, which either re-inserts (if the key is no longer present) or count-weighted-merges with the current entry (if self-play has re-added the same state during the round-trip).

`reanalyse.search` is a `SearchConfig` whose default at yaml-load time is `OmegaConf.merge` of the top-level `search` block with any overrides specified under `reanalyse.search` — overrides win at every leaf. This lets reanalyse use a different MCTS budget (typically larger) without duplicating the rest of the search config.

`PettingZooWrapper.serialize` / `deserialize` (both `@staticmethod`) walk the env-wrapper chain layer-by-layer, dumping each layer's `(type, attrs)` plus the outer wrapper class to a plain dict, bypassing `EzPickle`'s `__getstate__` (which would otherwise discard the env's live runtime state on round-trip) so a snapshot resumes from the exact same position. In-process cloning (`__deepcopy__`) rebuilds every layer via `object.__new__`. Cross-process loading (`__setstate__`) rebuilds the base env through its real `__init__` from the stored EzPickle args - re-establishing any process-global state its `__init__` sets up so the env is valid in the receiving process - and the surrounding wrapper layers via `object.__new__`, then overlays the saved runtime attributes. `GameEncoder` (`training/game_encoder.py`) wraps these: `encode(game)` runs `serialize(game)`, optionally zlib-compresses it (selected by `learning.replay_buffer.reanalyse.compress_games`), and prefixes a one-byte header recording whether the payload is compressed; `decode(data)` reads that header, decompresses if needed, and calls `deserialize`. The driver builds one `GameEncoder` when reanalyse is enabled and hands it to the gamers and reanalysers. Games are encoded at capture in `GameRecord.store_step` and decoded in `Reanalyser._process`, so buffer snapshots travel across Ray as plain `bytes`.

`TrainingUtils.policy_from_root_visits` (`_internal_utils/training.py`) builds the visit-count-derived policy distribution from a search root; used by both `GameRecord.store_visit_counts` and `Reanalyser._process`.

### Distributed Architecture

Driver-side coordinators and the Ray actors they own:
- `SelfPlayCoordinator` (`training/selfplay/selfplay_coordinator.py`): a plain driver-side object that constructs and drives the `Gamer` actors. Exposes `start()`, `play_step() -> list[GameRecord]`, `collect_completed_games()`, `alive()`, `stop()`, `get_pids()`, and `get_metrics()`. Holds the sequential `ActorPool` or the async `play_forever()` futures depending on `running_mode`.
- `Gamer` (`training/selfplay/gamer.py`): each Gamer is a Ray actor that plays games using MCTS. Holds one or more `IInferenceClient` handles for neural network evaluations. `play_games(n) -> list[GameRecord]` returns records directly (used in sequential mode via `ActorPool`); `play_forever()` pushes records to an internal queue drained via `get_completed_games()` (used in async mode); `stop()` halts the async loop. Takes an optional `GameEncoder` which it passes to each `GameRecord` to perform snapshot capture.
- `ReanalyseCoordinator` (`training/reanalyse/reanalyse_coordinator.py`): a Ray actor that owns the `Reanalyser` pool and the pending-work queue (see Reanalyse). Created with `max_concurrency = num_workers + 2`.
- `Reanalyser` (`training/reanalyse/reanalyser.py`): each Reanalyser is a Ray actor (`max_concurrency=2`, scheduled `SPREAD`) running the coordinator-driven `run(coordinator)` loop and buffering `ReanalyseResult`s for `get_results()`. Holds its own `IInferenceClient` instances - provisioned alongside the gamer clients when the inference server is created.
- `InferenceServer` (`inference/server.py`): driver-side orchestrator over the inference replicas (see Inference).
- `ReplayBuffer`: shared training data store.

### Inference (`inference/`)

Inference is organised behind two interfaces and a base server. `IInferenceClient` is what consumers hold to evaluate a state. `IInferenceReplica` is one inference worker: it holds a model copy, mints the clients bound to it, and runs its own batching and cache. The base `InferenceServer` (`inference/server.py`) is the front the driver holds: it owns one or more replicas, hands out their clients as one flat list, and fans lifecycle calls (`start` / `stop` / `publish_model`) out to every replica, while one typed subclass per backend builds the replicas it needs. Inference never flows through the server - each client talks to its own replica directly.

Replicas come in three deployment modes, picked based on where the consumer runs relative to the model:

- **`lpc/`** — Local Procedure Call. `LpcInferenceReplica` holds a `ModelHost` and serves requests synchronously to in-process `LpcInferenceClient` instances. No Ray, no shared memory. Single-process only, since its clients hold a direct reference to it. Used for one-shot external entry points like `select_action_with_alphazero_mcts`.
- **`ipc/`** — Inter-Process Communication. `IpcInferenceReplica` is a Ray actor on the same machine as its clients. It reconstructs its `ModelHost` from the `SerializedModelHost` payload the server hands it and serves inference to `IpcInferenceClient`s in other processes. Transport is owned by `InferenceSlot`: named shared memory for zero-copy tensor passing and named FIFO pipes for ready/done signalling. Inference runs as a three-stage pipeline so I/O overlaps GPU compute: a collector thread waits on every slot's ready fd via `epoll` and answers cache hits directly, a GPU thread drains the misses into one stacked forward pass, and a writer thread returns results to their slots; the stages are connected by queues and stopped via a sentinel hand-off. Used by `AlphaZoo` for training-time self-play on a single machine.
- **`rpc/`** - Remote Procedure Call. `RpcInferenceReplica` is a Ray actor reachable from clients on any node. It reconstructs its `ModelHost` from the `SerializedModelHost` payload the server hands it and serves inference to `RpcInferenceClient`s through Ray method calls. A cache hit is answered inline on the calling thread; misses are enqueued and a single batcher thread drains them into one stacked forward pass, returning each result through a per-request event. Each client call occupies one actor-concurrency thread, so the actor is created with `max_concurrency = num_clients + reserve`. Used by `AlphaZoo` for training-time self-play across multiple nodes.

For the ipc and rpc actor replicas the orchestrator holds a `RemoteInferenceReplica` (`inference/remote_replica.py`): an in-process handle that forwards each `IInferenceReplica` call to the Ray actor and resolves it, so a local (lpc) replica and a remote one drive through the same synchronous surface.

`AlphaZoo` builds the training-time inference stack by constructing a typed server. `InferenceUtils.resolve_inference_backend` (`_internal_utils/inference.py`) maps `running.inference_backend` (`auto` / `ipc` / `rpc`) to a transport - `auto` selects `rpc` when Ray reports more than one live node and `ipc` otherwise, starting a local single-node Ray if none is running - and the driver constructs the matching `IpcInferenceServer` or `RpcInferenceServer`; the standalone MCTS util constructs `LpcInferenceServer`. `running.inference_gpus` sets the number of replicas, one per GPU: `None` uses every discrete GPU (integrated GPUs are skipped, since they cannot run the compute kernels), and an explicit value is capped at that count and at the worker count. Each self-play worker (a gamer or reanalyser, with all its search threads) is assigned whole to one replica, so its clients share that replica's cache and batch queue.

The interfaces are tiny: clients expose a single `inference(state)` returning `(policy_logits, value)`; replicas expose `get_clients()` and `publish_model(state_dict)` alongside lifecycle and metrics hooks, and the orchestrator presents the same `get_clients()` / `publish_model()` surface over the whole replica set. Whether the underlying model is recurrent and how many recurrent iterations to run are replica-side settings; callers don't need to know. Consumers (e.g. `Gamer`, `Explorer`) depend only on `IInferenceClient`.

Weight updates on the `IpcInferenceReplica` and `RpcInferenceReplica` are protected by a read-write lock: the inference thread takes the read lock around forward + cache put for each batch; `publish_model()` takes the write lock to swap weights and invalidate the cache atomically.

### Caching (`inference/caches/`)

Optional tensor caching to avoid redundant network evaluations during MCTS:
- `KeylessCache`: direct-mapped with blake2b hashing, no key storage. Uses a generation counter for O(1) `invalidate()` — incrementing the generation makes all existing entries invisible without touching them; old slots are lazily overwritten on subsequent puts. Thread-safe via a pool of striped locks sized to the client count (`STRIPE_FACTOR * num_clients`, capped to the table size). Exposes `hash_state` plus `hashed_get` / `hashed_put` so the inference pipeline hashes each state once and reuses the digest for both the lookup and the later insert.

### Configuration (`configs/`)

Dataclass hierarchy with defaults:
```
AlphaZooConfig
├── verbose (toggle training logs)
├── RunningConfig (sequential vs async, num gamers, training steps)
├── CacheConfig (enabled, max size)
├── RecurrentConfig | None  (required when using AlphaZooRecurrentNet)
│   ├── inference_iterations, train_iterations
│   ├── use_progressive_loss: bool  (whether to use progressive loss)
│   └── prog_alpha: float  (progressive loss blend weight, used when use_progressive_loss=True)
├── LearningConfig (buffer size, batch extraction, loss functions)
│   ├── player_dependent_value (bool, default True — see Value Perspective below)
│   ├── SamplesConfig / EpochsConfig
├── SchedulerConfig (LR schedule; type-discriminated: step | linear | sin)
├── OptimizerConfig (Adam/SGD)
└── SearchConfig (MCTS parameters)
    ├── SimulationConfig, UCTConfig, ExplorationConfig
```

`AlphaZooConfig.from_dict` loads the data with OmegaConf, folds the top-level `search` into the reanalyse search block, and converts it to a plain dict that a Pydantic `TypeAdapter(AlphaZooConfig)` validates into the typed tree (OmegaConf handles file loading, interpolation, and the search merge; Pydantic handles typing and discriminated-union dispatch). The scheduler config is a discriminated union: `BaseSchedulerConfig` carries `preview`; `StepSchedulerConfig` and `LinearSchedulerConfig` carry `start_lr` (the optimizer's base rate), and `SinSchedulerConfig` exposes `start_lr` as a fixed `1.0` so its `min_lr`, `max_lr`, and `floor` are absolute learning rates. The `scheduler` field is typed as the `SchedulerConfig` union (defaulting to a `StepSchedulerConfig` when the block is omitted) so the `TypeAdapter` dispatches the variant from its `type` key. `OptimizationUtils.create_scheduler` (`_internal_utils/optimization.py`) match/cases the variant onto a `MultiStepLR`, `LinearLR`, or a `LambdaLR` whose value is a frequency-swept sine that holds its last value once `steps_covered` is passed.

When `scheduler.preview` is set, `AlphaZoo.train` calls the private `_lr_schedule_preview` before any actors start. It renders the curve through `OptimizationUtils.render_lr_schedule_preview` (`_internal_utils/optimization.py`), which deepcopies the live scheduler, steps the copy over the run's remaining optimizer steps to record each lr, renders them against the training iteration, saves the plot to a temporary PNG file, and logs the file path. On an interactive terminal `_lr_schedule_preview` then waits for a keypress, continuing on any key and cancelling the run on Esc. Copying the actual scheduler rather than rebuilding from config keeps the preview faithful when a checkpoint's optimizer/scheduler state was loaded or training resumes from a non-zero iteration. matplotlib is imported only inside the render call, so a normal run never loads it. The preview is available only for the `samples` learning method, where the optimizer steps per iteration (`samples.num_samples`) are known ahead of the run. `alphazoo.utils.training.preview_lr_schedule(config)` exposes the same render from a config alone, building a fresh scheduler stepped from iteration 0.

Loss functions (`utils/functions/loss_functions.py`): KL divergence, cross-entropy, MSE, squared/absolute error for policy and value heads.

### Dynamic batch_size cap (`AlphaZoo._capped_batch_size`)

`_train_network` clamps the configured `batch_size` to `max(1, int(ratio * replay_size))` before handing it to the trainer. Ratios are class constants on `AlphaZoo`: `MAX_SAMPLES_BATCH_SIZE_RATIO = 0.05` and `MAX_EPOCHS_BATCH_SIZE_RATIO = 0.20`. In `samples` mode a warning is logged when `effective_batch_size * num_samples > replay_size`. The configured `LearningConfig` value is not mutated.

### Value Perspective (`player_dependent_value`)

Controls how the network's value output is interpreted relative to players.

- **`True`** (default): Observations are ego-centric (plane 0 = current player's pieces). The network learns to output values from the current player's perspective. Both network values and terminal values from `terminal_value()` are negated for player 2 before backpropagation (which stores values from player 1's perspective). Training targets are also flipped for player 2 positions.

- **`False`**: Observations are absolute (same channel layout regardless of player). The network learns to output values from player 1's perspective. No negation is applied during MCTS or target generation.

### Network Interfaces (`networks/interfaces.py`)

**`AlphaZooNet`** and **`AlphaZooRecurrentNet`** are abstract base classes (ABCs) that define the two network shapes AlphaZoo accepts. Users subclass one of these instead of `nn.Module` directly. Internal architecture is unconstrained — e.g., separate actor and critic heads with no shared trunk are valid.

### Model Host (`networks/model_host.py`)

**`ModelHost`** compiles a network to TorchScript and wraps it with device management and a fixed mode chosen at construction time:

- `ModelHost(model, is_recurrent, training=False, device=None)` — moves the model to `device` (auto-detects CUDA when omitted), `torch.jit.script`s it (a no-op if already scripted), and calls `model.train()` or `model.eval()` based on `training`. Forward methods wrap themselves in `torch.no_grad()` when `training=False`, and run with grads when `training=True`. `is_recurrent` is passed in rather than derived from the class, because a scripted module no longer carries its `AlphaZooNet` / `AlphaZooRecurrentNet` base; callers derive it once (`isinstance` at construction, or the flag read back from a checkpoint) - a model rejected by the TorchScript compiler raises here. Scripting shares parameter tensors with the input module, so a training host's weight updates remain visible through the caller's original network reference.

Exposes:
- `forward(state)` — for a standard network, returns `(policy_logits, value_estimate)`.
- `recurrent_forward(state, iters_to_do, interim_thought)` — for a recurrent network, returns `((policy_logits, value_estimate), interim_thought)`.
- `is_recurrent()` — branch on network type at call sites.
- `get_state_dict(device="cpu")` / `load_state_dict(state_dict)` — for weight publication between the training-side host and the inference-side host.
- `serialize()` / `deserialize(payload)` — reduce the host to a `SerializedModelHost` (the model as TorchScript bytes plus `is_recurrent` / `training` / `device`) and rebuild it. A `ScriptModule` cannot be pickled, so the `ipc` / `rpc` servers serialize the inference host to this payload before handing it to a Ray actor, which reconstructs the host in its own process.

`AlphaZoo` constructs two hosts up front: one with `training=True` handed to `NetworkTrainer`, one with `training=False` handed to the inference server.

### Metrics (`metrics/`)

Centralized metrics system with local recorders and typed aggregation.

- **`MetricsRecorder`** (`recorder.py`): lightweight, thread-safe recorder used in each component (Gamer, IpcInferenceReplica, NetworkTrainer, AlphaZoo). Records metrics with typed methods: `scalar`, `mean`, `counter`, `lifetime_counter`, `lifetime_scalar`. `drain()` returns a snapshot and resets per-step metrics (lifetime metrics persist).
- **`MetricsStore`** (`store.py`): central aggregator in the AlphaZoo main process. `ingest()` merges drained dicts from all components by metric type (last-write for scalar, sum for counter, weighted mean for mean). `get_public()` / `get_internal()` filter by visibility.
- **`MetricEntry`** (`types.py`): dataclass carrying `(type, visibility, value, count)`. The type tag travels with the data so the store merges without per-key logic.

Metric types: `scalar` (last value), `mean` (running average), `counter` (accumulated sum), `lifetime_counter` / `lifetime_scalar` (survive `clear()`). Public metrics go to the `on_step_end` callback; internal metrics are for debugging. Metrics use SB3-style namespaces: `rollout/`, `train/`, `cache/`, `time/`.

### Profiling (`profiling/`)

Optional wall-clock profiling of both the main process and Ray worker actors, activated by setting the `ALPHAZOO_PROFILE` environment variable.

- **`Profiler`** (`profiler.py`): attaches one `py-spy record` subprocess to each profiled process by PID, sampling every thread at 100 Hz into a speedscope file. `start_main()` attaches to the main process as training starts, and `_attach_profiler()` attaches each group of workers once their actors are up: `inference_server`, `gamer`, and `reanalyser` when reanalyse is enabled. `finish()` stops every py-spy with SIGINT, so that each flushes its file, then writes `{group}_all.speedscope.json` for each group with several processes, merging the thread profiles by Python thread name and adding up their samples. `save_metrics_to_file()` writes `summary.txt` with the total run time.

`_finalize_profiling()` runs at shutdown. Everything goes to a timestamped directory under `profiling/`: one `{name}.speedscope.json` and `{name}.py-spy.log` per process (`main`, `inference_server`, `gamer_0`, `gamer_1`, ...), the group aggregates, and `summary.txt`. Attaching to a process by PID needs ptrace permission, which on Linux means `cap_sys_ptrace` on the py-spy binary or `kernel.yama.ptrace_scope` set to 0. `test/suites/profiling/test_profiling.py` profiles a connect four training, and runs only when asked for, with `-m profiling`.

## Key Dependencies

- **PyTorch**: neural networks
- **Ray**: distributed self-play and replay buffer
- **PettingZoo**: game environment interface
- **SciPy**: softmax, Dirichlet noise
