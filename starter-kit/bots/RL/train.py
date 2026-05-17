"""Training utilities for the Stellatro RL bot.

This script supports two stages:
1. Imitation learning from a teacher bot, defaulting to MCTS.
2. PPO-style self-play fine-tuning against a frozen opponent checkpoint.

Examples:
    python -m bots.RL.train imitation --episodes 200 --output bots/RL/checkpoints/rl_bot.pt
    python -m bots.RL.train self-play --checkpoint bots/RL/checkpoints/rl_bot.pt --episodes 500
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.optim import Adam

SCRIPT_DIR = Path(__file__).resolve().parent
STARTER_ROOT = SCRIPT_DIR.parents[1]
REPO_ROOT = STARTER_ROOT.parent
for path in (STARTER_ROOT, REPO_ROOT / "stellatro-common", REPO_ROOT / "stellatro-game"):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from bots.MCTS_bot import MCTSBot
from bots.RL.encoding import batch_encoded_states, encode_state, move_batch_to_device
from bots.RL.model import DraftPolicyNet
from bots.RL_bot import RLBot
from bots.utils import best_hand_for_player
from stellatro_common import GameState, PlayerTurn
from stellatro_game import Game, Phase


@dataclass
class Transition:
    state: dict[str, torch.Tensor]
    action: int
    log_prob: torch.Tensor | None = None
    value: torch.Tensor | None = None
    reward: float = 0.0


def save_checkpoint(model: DraftPolicyNet, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "hidden_dim": model.hidden_dim,
        },
        output,
    )


def load_model(checkpoint: Path, device: torch.device) -> DraftPolicyNet:
    payload = torch.load(checkpoint, map_location=device)
    model = DraftPolicyNet(hidden_dim=int(payload.get("hidden_dim", 128))).to(device)
    model.load_state_dict(payload["model_state_dict"])
    return model


def exact_hand_action(state: GameState) -> list[int]:
    return list(best_hand_for_player(state, state.current_turn or PlayerTurn.PLAYER1).indices)


def play_final_hands(game: Game, player1, player2) -> GameState:
    state = game.get_game_state()
    ok, _ = game.step(1, hand_list=player1.pick_hand(state))
    if not ok:
        ok, _ = game.step(1, hand_list=exact_hand_action(state))
    state = game.get_game_state()
    ok, final_state = game.step(2, hand_list=player2.pick_hand(state))
    if not ok:
        ok, final_state = game.step(2, hand_list=exact_hand_action(state))
    return final_state


def collect_imitation_examples(
    episodes: int,
    seed_base: int,
    joker_pool_size: int,
    teacher_time_limit: float,
) -> tuple[list[dict[str, torch.Tensor]], list[int]]:
    teacher = MCTSBot(time_limit_seconds=teacher_time_limit)
    states: list[dict[str, torch.Tensor]] = []
    actions: list[int] = []

    for episode in range(episodes):
        game = Game(verbose=False)
        game.start_round(rng=random.Random(seed_base + episode))
        game.jokers = game.jokers[:joker_pool_size]
        while game.phase == Phase.DRAFT:
            state = game.get_game_state()
            action = teacher.pick_joker(state)
            states.append(encode_state(state, state.current_turn))
            actions.append(action)
            player = 1 if state.current_turn == PlayerTurn.PLAYER1 else 2
            ok, _ = game.step(player, action=action)
            if not ok:
                raise RuntimeError("Teacher produced an invalid draft action.")
    return states, actions


def train_imitation(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    model = DraftPolicyNet(hidden_dim=args.hidden_dim).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)

    states, actions = collect_imitation_examples(
        episodes=args.episodes,
        seed_base=args.seed_base,
        joker_pool_size=args.joker_pool_size,
        teacher_time_limit=args.teacher_time_limit,
    )
    action_tensor = torch.tensor(actions, dtype=torch.long, device=device)

    for epoch in range(args.epochs):
        permutation = torch.randperm(len(states))
        total_loss = 0.0
        for start in range(0, len(states), args.batch_size):
            batch_indices = permutation[start : start + args.batch_size].tolist()
            batch = batch_encoded_states([states[index] for index in batch_indices])
            batch = move_batch_to_device(batch, device)
            targets = action_tensor[batch_indices]
            logits, _ = model(batch)
            loss = F.cross_entropy(logits, targets)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_indices)
        print(f"epoch={epoch + 1} loss={total_loss / len(states):.4f}")

    save_checkpoint(model, args.output)
    print(f"saved {args.output}")


class TrainingPolicyBot:
    def __init__(self, model: DraftPolicyNet, device: torch.device, stochastic: bool = True):
        self.model = model
        self.device = device
        self.stochastic = stochastic
        self.transitions: list[Transition] = []
        self.fallback = MCTSBot(time_limit_seconds=0.03)

    def pick_joker(self, state: GameState) -> int:
        encoded = encode_state(state, state.current_turn)
        batch = move_batch_to_device(batch_encoded_states([encoded]), self.device)
        logits, value = self.model(batch)
        distribution = Categorical(logits=logits)
        if self.stochastic:
            action_tensor = distribution.sample()
        else:
            action_tensor = torch.argmax(logits, dim=-1)
        action = int(action_tensor.item())
        if action >= len(state.joker_pool):
            action = self.fallback.pick_joker(state)
        self.transitions.append(
            Transition(
                state=encoded,
                action=action,
                log_prob=distribution.log_prob(torch.tensor([action], device=self.device))[0],
                value=value[0],
            )
        )
        return action

    def pick_hand(self, state: GameState) -> list[int]:
        return exact_hand_action(state)


def _winner_reward(final_state: GameState, seat: int) -> float:
    my_score = final_state.player1_score if seat == 1 else final_state.player2_score
    opp_score = final_state.player2_score if seat == 1 else final_state.player1_score
    if my_score > opp_score:
        return 1.0
    if my_score < opp_score:
        return -1.0
    return 0.0


def run_self_play_episode(
    model: DraftPolicyNet,
    opponent_model: DraftPolicyNet,
    device: torch.device,
    seed: int,
    joker_pool_size: int,
) -> tuple[list[Transition], float]:
    game = Game(verbose=False)
    game.start_round(rng=random.Random(seed))
    game.jokers = game.jokers[:joker_pool_size]
    learner = TrainingPolicyBot(model, device, stochastic=True)
    opponent = TrainingPolicyBot(opponent_model, device, stochastic=False)
    learner_seat = 1 if seed % 2 == 0 else 2

    while game.phase == Phase.DRAFT:
        state = game.get_game_state()
        current_seat = 1 if state.current_turn == PlayerTurn.PLAYER1 else 2
        bot = learner if current_seat == learner_seat else opponent
        action = bot.pick_joker(state)
        ok, _ = game.step(current_seat, action=action)
        if not ok:
            action = 0
            ok, _ = game.step(current_seat, action=action)
        if not ok:
            raise RuntimeError("Draft move failed during self-play.")

    player1 = learner if learner_seat == 1 else opponent
    player2 = opponent if learner_seat == 1 else learner
    final_state = play_final_hands(game, player1, player2)
    reward = _winner_reward(final_state, learner_seat)
    return learner.transitions, reward


def train_self_play(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    model = load_model(args.checkpoint, device) if args.checkpoint.exists() else DraftPolicyNet(args.hidden_dim).to(device)
    opponent_model = copy.deepcopy(model).eval()
    optimizer = Adam(model.parameters(), lr=args.lr)

    for iteration in range(args.iterations):
        transitions: list[Transition] = []
        rewards: list[float] = []
        for episode in range(args.episodes_per_iteration):
            episode_transitions, reward = run_self_play_episode(
                model,
                opponent_model,
                device,
                args.seed_base + iteration * args.episodes_per_iteration + episode,
                args.joker_pool_size,
            )
            for transition in episode_transitions:
                transition.reward = reward
            transitions.extend(episode_transitions)
            rewards.append(reward)

        returns = torch.tensor([transition.reward for transition in transitions], dtype=torch.float32, device=device)
        old_log_probs = torch.stack([transition.log_prob.detach() for transition in transitions]).to(device)
        old_values = torch.stack([transition.value.detach() for transition in transitions]).to(device)
        advantages = returns - old_values
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / advantages.std().clamp_min(1e-6)

        for _ in range(args.ppo_epochs):
            for start in range(0, len(transitions), args.batch_size):
                batch_transitions = transitions[start : start + args.batch_size]
                batch = batch_encoded_states([transition.state for transition in batch_transitions])
                batch = move_batch_to_device(batch, device)
                action_tensor = torch.tensor([transition.action for transition in batch_transitions], dtype=torch.long, device=device)
                batch_slice = slice(start, start + len(batch_transitions))

                logits, values = model(batch)
                distribution = Categorical(logits=logits)
                log_probs = distribution.log_prob(action_tensor)
                entropy = distribution.entropy().mean()
                ratio = torch.exp(log_probs - old_log_probs[batch_slice])
                unclipped = ratio * advantages[batch_slice]
                clipped = torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip) * advantages[batch_slice]
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = F.mse_loss(values, returns[batch_slice])
                loss = policy_loss + args.value_coef * value_loss - args.entropy_coef * entropy
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        win_rate = sum(1 for reward in rewards if reward > 0) / max(1, len(rewards))
        print(f"iteration={iteration + 1} win_rate={win_rate:.3f} avg_reward={sum(rewards) / len(rewards):.3f}")
        if win_rate >= args.replace_threshold:
            opponent_model = copy.deepcopy(model).eval()
            print("replaced frozen opponent")
        save_checkpoint(model, args.output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the Stellatro RL draft bot.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    imitation = subparsers.add_parser("imitation", help="Imitation-train from MCTS draft choices.")
    imitation.add_argument("--episodes", type=int, default=200)
    imitation.add_argument("--epochs", type=int, default=8)
    imitation.add_argument("--batch-size", type=int, default=128)
    imitation.add_argument("--hidden-dim", type=int, default=128)
    imitation.add_argument("--lr", type=float, default=3e-4)
    imitation.add_argument("--seed-base", type=int, default=10_000)
    imitation.add_argument("--joker-pool-size", type=int, default=15)
    imitation.add_argument("--teacher-time-limit", type=float, default=0.06)
    imitation.add_argument("--device", default="cpu")
    imitation.add_argument("--output", type=Path, default=Path("bots/RL/checkpoints/rl_bot.pt"))
    imitation.set_defaults(func=train_imitation)

    self_play = subparsers.add_parser("self-play", help="PPO-style self-play against a frozen checkpoint.")
    self_play.add_argument("--checkpoint", type=Path, default=Path("bots/RL/checkpoints/rl_bot.pt"))
    self_play.add_argument("--output", type=Path, default=Path("bots/RL/checkpoints/rl_bot.pt"))
    self_play.add_argument("--iterations", type=int, default=20)
    self_play.add_argument("--episodes-per-iteration", type=int, default=64)
    self_play.add_argument("--ppo-epochs", type=int, default=4)
    self_play.add_argument("--batch-size", type=int, default=128)
    self_play.add_argument("--hidden-dim", type=int, default=128)
    self_play.add_argument("--lr", type=float, default=1e-4)
    self_play.add_argument("--clip", type=float, default=0.2)
    self_play.add_argument("--value-coef", type=float, default=0.5)
    self_play.add_argument("--entropy-coef", type=float, default=0.01)
    self_play.add_argument("--replace-threshold", type=float, default=0.55)
    self_play.add_argument("--seed-base", type=int, default=20_000)
    self_play.add_argument("--joker-pool-size", type=int, default=15)
    self_play.add_argument("--device", default="cpu")
    self_play.set_defaults(func=train_self_play)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

