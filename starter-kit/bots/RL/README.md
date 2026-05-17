# Stellatro RL Bot

This directory contains the reinforcement-learning components used by
`bots/RL_bot.py`.

The runtime bot is intentionally hybrid:

- A neural network chooses jokers during the draft phase.
- Exact brute-force scoring chooses the final 5-card hand.
- If PyTorch or a trained checkpoint is unavailable, `RLBot` falls back to
  `MCTSBot` for joker drafting so it still returns legal, competitive moves.

## Files

- `../RL_bot.py` - runtime bot loaded by the match runner.
- `encoding.py` - converts `GameState` into typed tensors.
- `model.py` - neural network architecture for joker drafting.
- `train.py` - imitation learning and self-play training script.

## Runtime Behavior

During joker selection, `RLBot` encodes the current game state and asks the
policy network to score every joker slot in the current pool. The highest
scoring legal joker index is returned.

During card selection, the bot does not use the neural network. It evaluates
every possible 5-card subset from the 10-card hand and returns the exact best
hand according to the real Stellatro scoring function.

This is a deliberate choice. There are only `C(10, 5) = 252` possible final
hands, so exact search is fast and stronger than a learned approximation. The
harder strategic problem is the joker draft, where early decisions affect both
players' final scoring potential.

## Model Design

The model in `model.py` is a DeepSets-style policy/value network.

It separately encodes:

- my 10 cards
- opponent's 10 cards
- available joker pool
- my selected jokers
- opponent selected jokers
- scalar draft context

Each group is pooled into a fixed-size embedding. The state embedding is then
combined with each available joker embedding to produce one logit per joker
slot.

This design was chosen over a plain flattened MLP because the game state is
made of different entity types. A flat vector makes it easier for the model to
confuse "a joker in the pool" with "a joker I already own", or "my card" with
"opponent card". Separate encoders and masks preserve those meanings.

The action head scores candidate jokers directly:

```text
score(state, candidate_joker) -> action logit
```

That makes variable-sized joker pools easy to handle. Invalid padded joker
slots are masked out before action selection.

## State Encoding

`encoding.py` represents cards with:

- rank one-hot
- suit multi-hot
- scored flag
- normalized trigger count
- normalized stella value

Jokers are represented as one-hot vectors over the known Stellatro joker
classes.

The encoder also adds scalar context:

- number of my drafted jokers
- number of opponent drafted jokers
- remaining joker pool size
- player seat
- current player scores

The encoder keeps each semantic group in a separate tensor. This is more robust
than concatenating all values into one anonymous input vector.

## Training Flow

The training script supports two stages.

### 1. Imitation Learning

The first stage trains the neural policy to imitate `MCTSBot` draft decisions.
This gives the model a useful starting policy before reinforcement learning.

Example:

```bash
python -m bots.RL.train imitation \
  --episodes 200 \
  --output bots/RL/checkpoints/rl_bot.pt
```

### 2. Self-Play Fine-Tuning

The second stage uses PPO-style self-play against a frozen copy of the model.
When the current model exceeds the configured win-rate threshold, the frozen
opponent is replaced.

Example:

```bash
python -m bots.RL.train self-play \
  --checkpoint bots/RL/checkpoints/rl_bot.pt \
  --output bots/RL/checkpoints/rl_bot.pt
```

The default replacement threshold is `0.55`, matching the idea that the current
model should demonstrate a meaningful edge before becoming the new training
opponent.

## Why This Hybrid Approach

Pure RL would need to learn both the joker draft and final card selection. That
is unnecessary here because final card selection is small enough to solve
exactly every turn.

The hybrid approach has better engineering tradeoffs:

- The learned model focuses on long-term joker draft strategy.
- The exact evaluator guarantees strong final hand play.
- MCTS provides a high-quality teacher for imitation learning.
- The fallback keeps `RLBot` usable before training is complete.
- The network is small enough for the 200 ms move budget.

## Running the Bot

After training a checkpoint:

```bash
python scripts/run_bot_match.py bots.RL_bot:RLBot greedy --rounds 10
```

Without a checkpoint or without PyTorch installed, the bot still runs, but its
joker draft decisions use the MCTS fallback.

## Dependencies

Training and neural inference require PyTorch. The project `requirements.txt`
already lists `torch`, but the package must be installed in the Python
environment used to run training or matches.

