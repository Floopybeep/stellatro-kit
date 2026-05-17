"""State encoding helpers for the RL draft policy."""

from __future__ import annotations

from typing import Any

import torch

from stellatro_common import CardModel, GameState, JokerModel, PlayerTurn
from stellatro_game import JOKER_HAND_SIZE, JOKER_POOL_SIZE, PLAYER_CARDS
from stellatro_game.card import Suit
from stellatro_game.jokers import ALL_JOKER_CLASSES


RANKS = list(range(2, 15))
SUITS = [Suit.DIAMOND.value, Suit.HEART.value, Suit.CLUB.value, Suit.SPADE.value]
JOKER_NAME_TO_INDEX = {joker_cls.name: i for i, joker_cls in enumerate(ALL_JOKER_CLASSES)}

CARD_FEATURE_DIM = len(RANKS) + len(SUITS) + 3
JOKER_FEATURE_DIM = len(ALL_JOKER_CLASSES)
SCALAR_FEATURE_DIM = 6
MAX_POOL_SIZE = JOKER_POOL_SIZE


def opponent_of(player_turn: PlayerTurn) -> PlayerTurn:
    if player_turn == PlayerTurn.PLAYER1:
        return PlayerTurn.PLAYER2
    return PlayerTurn.PLAYER1


def _empty_card_tensor() -> torch.Tensor:
    return torch.zeros(PLAYER_CARDS, CARD_FEATURE_DIM, dtype=torch.float32)


def _empty_card_mask() -> torch.Tensor:
    return torch.zeros(PLAYER_CARDS, dtype=torch.bool)


def _empty_joker_tensor(size: int) -> torch.Tensor:
    return torch.zeros(size, JOKER_FEATURE_DIM, dtype=torch.float32)


def _empty_joker_mask(size: int) -> torch.Tensor:
    return torch.zeros(size, dtype=torch.bool)


def _encode_card(card: CardModel) -> torch.Tensor:
    encoded = torch.zeros(CARD_FEATURE_DIM, dtype=torch.float32)
    if card.rank in RANKS:
        encoded[RANKS.index(card.rank)] = 1.0

    suit_offset = len(RANKS)
    for suit in card.suits:
        if suit in SUITS:
            encoded[suit_offset + SUITS.index(suit)] = 1.0

    scalar_offset = len(RANKS) + len(SUITS)
    encoded[scalar_offset] = 1.0 if card.scored else 0.0
    encoded[scalar_offset + 1] = min(float(card.num_triggers), 5.0) / 5.0
    encoded[scalar_offset + 2] = min(float(getattr(card, "stella", 0)), 10.0) / 10.0
    return encoded


def _encode_cards(cards: list[CardModel]) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = _empty_card_tensor()
    mask = _empty_card_mask()
    for index, card in enumerate(cards[:PLAYER_CARDS]):
        encoded[index] = _encode_card(card)
        mask[index] = True
    return encoded, mask


def _encode_joker(joker: JokerModel) -> torch.Tensor:
    encoded = torch.zeros(JOKER_FEATURE_DIM, dtype=torch.float32)
    joker_index = JOKER_NAME_TO_INDEX.get(joker.name)
    if joker_index is not None:
        encoded[joker_index] = 1.0
    return encoded


def _encode_jokers(
    jokers: list[JokerModel],
    size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = _empty_joker_tensor(size)
    mask = _empty_joker_mask(size)
    for index, joker in enumerate(jokers[:size]):
        encoded[index] = _encode_joker(joker)
        mask[index] = True
    return encoded, mask


def encode_state(
    state: GameState,
    player_turn: PlayerTurn | None = None,
) -> dict[str, torch.Tensor]:
    """Encode `GameState` from one player's perspective."""

    player_turn = player_turn or state.current_turn or PlayerTurn.PLAYER1
    opponent_turn = opponent_of(player_turn)

    if player_turn == PlayerTurn.PLAYER1:
        my_cards_raw = state.player1_hand
        my_jokers_raw = state.player1_jokers
    else:
        my_cards_raw = state.player2_hand
        my_jokers_raw = state.player2_jokers

    if opponent_turn == PlayerTurn.PLAYER1:
        opp_cards_raw = state.player1_hand
        opp_jokers_raw = state.player1_jokers
    else:
        opp_cards_raw = state.player2_hand
        opp_jokers_raw = state.player2_jokers

    my_cards, my_card_mask = _encode_cards(my_cards_raw)
    opp_cards, opp_card_mask = _encode_cards(opp_cards_raw)
    pool_jokers, pool_mask = _encode_jokers(state.joker_pool, MAX_POOL_SIZE)
    my_jokers, my_joker_mask = _encode_jokers(my_jokers_raw, JOKER_HAND_SIZE)
    opp_jokers, opp_joker_mask = _encode_jokers(opp_jokers_raw, JOKER_HAND_SIZE)

    scalars = torch.tensor(
        [
            len(my_jokers_raw) / JOKER_HAND_SIZE,
            len(opp_jokers_raw) / JOKER_HAND_SIZE,
            len(state.joker_pool) / MAX_POOL_SIZE,
            1.0 if player_turn == PlayerTurn.PLAYER1 else 0.0,
            float(state.player1_score) / 100_000.0,
            float(state.player2_score) / 100_000.0,
        ],
        dtype=torch.float32,
    )

    return {
        "my_cards": my_cards,
        "my_card_mask": my_card_mask,
        "opp_cards": opp_cards,
        "opp_card_mask": opp_card_mask,
        "pool_jokers": pool_jokers,
        "pool_mask": pool_mask,
        "my_jokers": my_jokers,
        "my_joker_mask": my_joker_mask,
        "opp_jokers": opp_jokers,
        "opp_joker_mask": opp_joker_mask,
        "scalars": scalars,
    }


def batch_encoded_states(encoded_states: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Stack encoded states into a batch suitable for `DraftPolicyNet`."""

    return {
        key: torch.stack([encoded_state[key] for encoded_state in encoded_states], dim=0)
        for key in encoded_states[0]
    }


def move_batch_to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device | str,
) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def action_mask_from_state(state: GameState) -> torch.Tensor:
    mask = torch.zeros(MAX_POOL_SIZE, dtype=torch.bool)
    mask[: len(state.joker_pool)] = True
    return mask


def masked_argmax(logits: torch.Tensor, mask: torch.Tensor) -> int:
    masked_logits = logits.clone()
    masked_logits[~mask] = -torch.inf
    return int(torch.argmax(masked_logits).item())


def checkpoint_config() -> dict[str, Any]:
    return {
        "card_feature_dim": CARD_FEATURE_DIM,
        "joker_feature_dim": JOKER_FEATURE_DIM,
        "scalar_feature_dim": SCALAR_FEATURE_DIM,
        "max_pool_size": MAX_POOL_SIZE,
    }

