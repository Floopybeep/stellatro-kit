"""Runtime bot using the RL draft policy."""

from __future__ import annotations

from pathlib import Path
from typing import List

from stellatro_common import GameState, PlayerTurn

from bots.MCTS_bot import MCTSBot
from bots.utils import best_hand_for_player

try:
    import torch

    from bots.RL.encoding import batch_encoded_states, encode_state, move_batch_to_device
    from bots.RL.model import DraftPolicyNet
except ModuleNotFoundError:
    torch = None
    DraftPolicyNet = None


DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "RL" / "checkpoints" / "rl_bot.pt"


class RLBot:
    """
    Neural draft bot with exact final hand selection.

    If no checkpoint is available, draft decisions fall back to the MCTS bot so
    the class remains legal and competitive before training.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_CHECKPOINT,
        device: str | None = None,
        fallback_time_limit: float = 0.12,
        **_: object,
    ) -> None:
        self.model_path = Path(model_path)
        self.device = torch.device(device or "cpu") if torch is not None else None
        self.model = None
        self.fallback = MCTSBot(time_limit_seconds=fallback_time_limit)
        self._load_model()

    def _load_model(self) -> None:
        if torch is None or DraftPolicyNet is None or not self.model_path.exists():
            return
        payload = torch.load(self.model_path, map_location=self.device)
        model = DraftPolicyNet(hidden_dim=int(payload.get("hidden_dim", 128))).to(self.device)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        self.model = model

    def pick_joker(self, state: GameState) -> int:
        if not state.joker_pool:
            return 0
        if torch is None or self.model is None:
            return self.fallback.pick_joker(state)

        encoded = encode_state(state, state.current_turn)
        batch = move_batch_to_device(batch_encoded_states([encoded]), self.device)
        with torch.no_grad():
            action = self.model.choose_action(batch)
        if 0 <= action < len(state.joker_pool):
            return action
        return self.fallback.pick_joker(state)

    def pick_hand(self, state: GameState) -> List[int]:
        player = state.current_turn or PlayerTurn.PLAYER1
        return list(best_hand_for_player(state, player).indices)


Bot = RLBot
