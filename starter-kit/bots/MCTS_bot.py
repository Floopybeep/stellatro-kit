"""
Time-budgeted MCTS bot for Stellatro.

The draft phase is treated as a zero-sum game over joker picks. Rollouts score
positions as "my best likely hand score - opponent best likely hand score".
The final card play is exact: all C(10, 5) hands are rescored with the drafted
jokers and the highest scoring hand is played.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import List, Sequence

from stellatro_common import GameState, PlayerTurn
from stellatro_game import JOKER_HAND_SIZE, PLAYER_CARDS, Card, Joker

from bots.utils import (
    hand_for_player,
    iter_5_card_indices,
    joker_from_model,
    jokers_for_player,
    opponent_of,
    score_hand,
)


DEFAULT_TIME_LIMIT_SECONDS = 0.16
DEFAULT_DRAFT_HAND_LIMIT = 5
EXPLORATION_CONSTANT = 1.35
ROLLOUT_GREEDY_PROBABILITY = 0.8


Hand = list[Card]
IndexTuple = tuple[int, ...]


def _best_score_for_candidates(
    hand: Hand,
    jokers: Sequence[Joker],
    candidates: Sequence[IndexTuple],
) -> int:
    best_score = 0
    for indices in candidates:
        cards = [hand[index] for index in indices]
        try:
            best_score = max(best_score, int(score_hand(cards, jokers)))
        except Exception:
            continue
    return best_score


def _best_indices_exact(hand: Hand, jokers: Sequence[Joker]) -> List[int]:
    best_score = -1
    best_indices: IndexTuple = ()

    for indices in iter_5_card_indices(hand):
        cards = [hand[index] for index in indices]
        try:
            score = int(score_hand(cards, jokers))
        except Exception:
            continue
        if score > best_score:
            best_score = score
            best_indices = indices

    return list(best_indices)


def _normalize_indices(indices: Sequence[int], hand_size: int) -> List[int]:
    playable_cards = min(PLAYER_CARDS, hand_size)
    normalized: list[int] = []

    for index in indices:
        if 0 <= index < playable_cards and index not in normalized:
            normalized.append(index)
        if len(normalized) == 5:
            return normalized

    for index in range(playable_cards):
        if index not in normalized:
            normalized.append(index)
        if len(normalized) == 5:
            break

    return normalized


def _draft_candidate_hands(
    hand: Hand,
    current_jokers: Sequence[Joker],
    available_jokers: Sequence[Joker],
    limit: int,
) -> tuple[IndexTuple, ...]:
    """
    Build a small hand candidate set for draft simulations.

    Using only the top hands for the current joker set is imperfect because some
    jokers make previously weak hand shapes valuable. Under the 200 ms move
    budget, evaluating every hand once for every available joker is too costly,
    so this cache keeps top hands from the current joker context plus a no-joker
    baseline. The final play phase still uses an exact all-hands search.
    """
    del available_jokers

    if limit <= 0:
        return tuple(iter_5_card_indices(hand))

    best_seen: dict[IndexTuple, int] = {}
    joker_scenarios = [tuple(current_jokers)]
    if current_jokers:
        joker_scenarios.append(())

    for jokers in joker_scenarios:
        scored: list[tuple[IndexTuple, int]] = []
        for indices in iter_5_card_indices(hand):
            cards = [hand[index] for index in indices]
            try:
                scored.append((indices, int(score_hand(cards, jokers))))
            except Exception:
                continue

        scored.sort(key=lambda item: item[1], reverse=True)
        for indices, score in scored[:limit]:
            if score > best_seen.get(indices, -1):
                best_seen[indices] = score

    ranked = sorted(best_seen.items(), key=lambda item: item[1], reverse=True)
    return tuple(indices for indices, _ in ranked[: max(1, limit)])


def _state_value(
    my_hand: Hand,
    opp_hand: Hand,
    my_jokers: Sequence[Joker],
    opp_jokers: Sequence[Joker],
    my_candidates: Sequence[IndexTuple],
    opp_candidates: Sequence[IndexTuple],
) -> float:
    my_score = _best_score_for_candidates(my_hand, my_jokers, my_candidates)
    opp_score = _best_score_for_candidates(opp_hand, opp_jokers, opp_candidates)
    return float(my_score - opp_score)


def _greedy_action_value(
    hand: Hand,
    own_jokers: Sequence[Joker],
    candidate_joker: Joker,
    candidates: Sequence[IndexTuple],
) -> int:
    return _best_score_for_candidates(hand, tuple(own_jokers) + (candidate_joker,), candidates)


@dataclass
class DraftNode:
    remaining: tuple[Joker, ...]
    my_picks: tuple[Joker, ...]
    opp_picks: tuple[Joker, ...]
    my_turn: bool
    parent: DraftNode | None = None
    action_from_parent: int | None = None
    visits: int = 0
    value_sum: float = 0.0
    children: dict[int, DraftNode] = field(default_factory=dict)
    untried_actions: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.untried_actions:
            self.untried_actions = list(range(len(self.remaining)))

    @property
    def average_value(self) -> float:
        if self.visits == 0:
            return 0.0
        return self.value_sum / self.visits

    def terminal(self) -> bool:
        return (
            len(self.my_picks) >= JOKER_HAND_SIZE
            and len(self.opp_picks) >= JOKER_HAND_SIZE
        ) or not self.remaining

    def child_for_action(self, action: int) -> DraftNode:
        joker = self.remaining[action]
        next_remaining = self.remaining[:action] + self.remaining[action + 1 :]

        if self.my_turn:
            next_my = self.my_picks + (joker,)
            next_opp = self.opp_picks
        else:
            next_my = self.my_picks
            next_opp = self.opp_picks + (joker,)

        child = DraftNode(
            remaining=next_remaining,
            my_picks=next_my,
            opp_picks=next_opp,
            my_turn=not self.my_turn,
            parent=self,
            action_from_parent=action,
        )
        self.children[action] = child
        return child


class MCTSBot:
    """
    Draft jokers with Monte Carlo tree search, then play the exact best hand.

    `time_limit_seconds` defaults below 200 ms to leave room for Python/runtime
    overhead in the tournament harness.
    """

    def __init__(
        self,
        time_limit_seconds: float = DEFAULT_TIME_LIMIT_SECONDS,
        draft_hand_limit: int = DEFAULT_DRAFT_HAND_LIMIT,
        exploration: float = EXPLORATION_CONSTANT,
        seed: int = 0,
        **_: object,
    ) -> None:
        self.time_limit_seconds = time_limit_seconds
        self.draft_hand_limit = draft_hand_limit
        self.exploration = exploration
        self.rng = random.Random(seed)

    def pick_joker(self, state: GameState) -> int:
        if not state.joker_pool:
            return 0
        if state.current_turn not in (PlayerTurn.PLAYER1, PlayerTurn.PLAYER2):
            return 0

        deadline = time.perf_counter() + max(0.001, self.time_limit_seconds)
        player = state.current_turn
        opponent = opponent_of(player)
        my_hand = hand_for_player(state, player)
        opp_hand = hand_for_player(state, opponent)
        my_picks = tuple(jokers_for_player(state, player))
        opp_picks = tuple(jokers_for_player(state, opponent))
        pool = tuple(joker_from_model(joker) for joker in state.joker_pool)

        my_candidates = _draft_candidate_hands(
            my_hand, my_picks, pool, self.draft_hand_limit
        )
        opp_candidates = _draft_candidate_hands(
            opp_hand, opp_picks, pool, self.draft_hand_limit
        )

        root = DraftNode(
            remaining=pool,
            my_picks=my_picks,
            opp_picks=opp_picks,
            my_turn=True,
        )
        iterations = 0

        while time.perf_counter() < deadline:
            node = self._select_or_expand(root)
            value = self._rollout(
                node,
                my_hand,
                opp_hand,
                my_candidates,
                opp_candidates,
                deadline,
            )
            self._backpropagate(node, value)
            iterations += 1

        if iterations == 0 or not root.children:
            return self._fallback_pick(
                my_hand,
                opp_hand,
                my_picks,
                opp_picks,
                pool,
                my_candidates,
                opp_candidates,
            )

        return self._best_root_action(root)

    def pick_hand(self, state: GameState) -> List[int]:
        player = state.current_turn or PlayerTurn.PLAYER1
        hand = hand_for_player(state, player)
        jokers = jokers_for_player(state, player)
        return _normalize_indices(_best_indices_exact(hand, jokers), len(hand))

    def _select_or_expand(self, root: DraftNode) -> DraftNode:
        node = root
        while not node.terminal():
            if node.untried_actions:
                action = self._pop_expansion_action(node)
                return node.child_for_action(action)
            node = self._uct_child(node)
        return node

    def _pop_expansion_action(self, node: DraftNode) -> int:
        # Expanding from the front makes the first few iterations cover every
        # root move once before deeper stochastic search dominates.
        if node.parent is None:
            return node.untried_actions.pop(0)
        index = self.rng.randrange(len(node.untried_actions))
        return node.untried_actions.pop(index)

    def _uct_child(self, node: DraftNode) -> DraftNode:
        log_parent = math.log(max(1, node.visits))

        def score(child: DraftNode) -> float:
            if child.visits == 0:
                return math.inf if node.my_turn else -math.inf
            exploration = self.exploration * math.sqrt(log_parent / child.visits)
            if node.my_turn:
                return child.average_value + exploration
            return child.average_value - exploration

        if node.my_turn:
            return max(node.children.values(), key=score)
        return min(node.children.values(), key=score)

    def _rollout(
        self,
        node: DraftNode,
        my_hand: Hand,
        opp_hand: Hand,
        my_candidates: Sequence[IndexTuple],
        opp_candidates: Sequence[IndexTuple],
        deadline: float,
    ) -> float:
        remaining = list(node.remaining)
        my_picks = list(node.my_picks)
        opp_picks = list(node.opp_picks)
        my_turn = node.my_turn

        while (
            time.perf_counter() < deadline
            and remaining
            and (
                len(my_picks) < JOKER_HAND_SIZE
                or len(opp_picks) < JOKER_HAND_SIZE
            )
        ):
            if my_turn and len(my_picks) >= JOKER_HAND_SIZE:
                my_turn = False
                continue
            if not my_turn and len(opp_picks) >= JOKER_HAND_SIZE:
                my_turn = True
                continue

            action = self._rollout_action(
                remaining,
                my_hand if my_turn else opp_hand,
                my_picks if my_turn else opp_picks,
                my_candidates if my_turn else opp_candidates,
            )
            joker = remaining.pop(action)
            if my_turn:
                my_picks.append(joker)
            else:
                opp_picks.append(joker)
            my_turn = not my_turn

        return _state_value(
            my_hand,
            opp_hand,
            my_picks,
            opp_picks,
            my_candidates,
            opp_candidates,
        )

    def _rollout_action(
        self,
        remaining: Sequence[Joker],
        hand: Hand,
        own_jokers: Sequence[Joker],
        candidates: Sequence[IndexTuple],
    ) -> int:
        if self.rng.random() > ROLLOUT_GREEDY_PROBABILITY:
            return self.rng.randrange(len(remaining))

        best_score = -1
        best_actions: list[int] = []
        for action, joker in enumerate(remaining):
            score = _greedy_action_value(hand, own_jokers, joker, candidates)
            if score > best_score:
                best_score = score
                best_actions = [action]
            elif score == best_score:
                best_actions.append(action)
        return self.rng.choice(best_actions)

    def _backpropagate(self, node: DraftNode, value: float) -> None:
        while node is not None:
            node.visits += 1
            node.value_sum += value
            node = node.parent

    def _best_root_action(self, root: DraftNode) -> int:
        def rank(item: tuple[int, DraftNode]) -> tuple[int, float]:
            _, child = item
            return child.visits, child.average_value

        return max(root.children.items(), key=rank)[0]

    def _fallback_pick(
        self,
        my_hand: Hand,
        opp_hand: Hand,
        my_picks: Sequence[Joker],
        opp_picks: Sequence[Joker],
        pool: Sequence[Joker],
        my_candidates: Sequence[IndexTuple],
        opp_candidates: Sequence[IndexTuple],
    ) -> int:
        base_opp_score = _best_score_for_candidates(opp_hand, opp_picks, opp_candidates)

        best_index = 0
        best_value = -math.inf
        for index, joker in enumerate(pool):
            my_score = _best_score_for_candidates(
                my_hand, tuple(my_picks) + (joker,), my_candidates
            )
            value = my_score - base_opp_score
            if value > best_value:
                best_value = value
                best_index = index
        return best_index


Bot = MCTSBot
