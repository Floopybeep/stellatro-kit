"""Neural-network model for the Stellatro RL draft policy."""

from __future__ import annotations

import torch
from torch import nn

from bots.RL.encoding import CARD_FEATURE_DIM, JOKER_FEATURE_DIM, SCALAR_FEATURE_DIM


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(values.dtype).unsqueeze(-1)
    summed = (values * weights).sum(dim=1)
    counts = weights.sum(dim=1).clamp_min(1.0)
    return summed / counts


class DraftPolicyNet(nn.Module):
    """
    DeepSets-style policy/value model.

    The model separately encodes cards and jokers, pools each semantic group,
    then scores every currently available joker as a candidate action.
    """

    def __init__(self, hidden_dim: int = 128) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.card_encoder = nn.Sequential(
            nn.Linear(CARD_FEATURE_DIM, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.joker_encoder = nn.Sequential(
            nn.Linear(JOKER_FEATURE_DIM, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        state_dim = hidden_dim * 5 + SCALAR_FEATURE_DIM
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
        )
        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        my_cards = self.card_encoder(batch["my_cards"])
        opp_cards = self.card_encoder(batch["opp_cards"])
        pool_jokers = self.joker_encoder(batch["pool_jokers"])
        my_jokers = self.joker_encoder(batch["my_jokers"])
        opp_jokers = self.joker_encoder(batch["opp_jokers"])

        state_parts = [
            _masked_mean(my_cards, batch["my_card_mask"]),
            _masked_mean(opp_cards, batch["opp_card_mask"]),
            _masked_mean(pool_jokers, batch["pool_mask"]),
            _masked_mean(my_jokers, batch["my_joker_mask"]),
            _masked_mean(opp_jokers, batch["opp_joker_mask"]),
            batch["scalars"],
        ]
        state_embedding = self.state_encoder(torch.cat(state_parts, dim=-1))
        batch_size, pool_size, _ = pool_jokers.shape
        expanded_state = state_embedding.unsqueeze(1).expand(batch_size, pool_size, -1)
        action_input = torch.cat([expanded_state, pool_jokers], dim=-1)
        logits = self.action_head(action_input).squeeze(-1)
        logits = logits.masked_fill(~batch["pool_mask"], -torch.inf)
        value = self.value_head(state_embedding).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def choose_action(self, batch: dict[str, torch.Tensor]) -> int:
        logits, _ = self.forward(batch)
        return int(torch.argmax(logits[0]).item())

