"""Neural-network-guided PUCT search for the rectangular Blockade engine."""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import random
from collections import deque
from typing import Optional, Callable

from blockade_game import State, Action, PawnAction, PAWN_DIRECTIONS
from blockade_network import BlockadeNNEvaluator, make_blockade_evaluator
from blockade_mcts import evaluate


@dataclass
class NeuralEdge:
    action: Action
    prior: float
    child: Optional['NeuralNode'] = None
    visits: int = 0
    value_sum: float = 0.0  # Always from root player's perspective.

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


@dataclass
class NeuralNode:
    state: State
    expanded: bool = False
    visits: int = 0
    edges: list[NeuralEdge] = field(default_factory=list)
    policy: list[tuple[Action, float]] = field(default_factory=list)


def _shortest_goal_distance(state: State, player: int) -> int:
    """Shortest orthogonal path to a player's goal, respecting placed walls."""
    start = state.player1pos if player == 1 else state.player2pos
    goal_row = state.height - 1 if player == 1 else 0
    queue = deque([(start[0], start[1], 0)])
    seen = {start}
    while queue:
        x, y, distance = queue.popleft()
        if y == goal_row:
            return distance
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nx, ny = x + dx, y + dy
            if not state._in_bounds(nx, ny) or state._is_edge_blocked(x, y, dx, dy):
                continue
            point = (nx, ny)
            if point not in seen:
                seen.add(point)
                queue.append((nx, ny, distance + 1))
    return state.width * state.height * 10


class NeuralMCTSAgent:
    """PUCT search guided by network legal-action priors and value estimates.

    The evaluator contract is (priors, value), where priors align with the
    supplied legal_actions and value is from the current player's perspective.
    """
    def __init__(self, evaluator: Callable, simulations: int = 160,
                 exploration: float = 1.35, max_children: int = 24,
                 seed: Optional[int] = None):
        self.evaluator = evaluator
        self.simulations = max(1, int(simulations))
        self.exploration = float(exploration)
        self.max_children = max(2, int(max_children))
        self.rng = random.Random(seed)
        self.last_analysis: list[dict] = []
        self.last_root_value: float = 0.0
        self.last_policy: list[dict] = []

    @classmethod
    def from_checkpoint(cls, checkpoint, device=None, **kwargs):
        return cls(make_blockade_evaluator(checkpoint, device=device), **kwargs)

    def _expand(self, node: NeuralNode, root_player: int) -> float:
        state = node.state
        if state.is_finished():
            node.expanded = True
            return evaluate(state, root_player)
        legal = state.get_legal_actions()
        if not legal:
            node.expanded = True
            return 0.0
        priors, value = self.evaluator(state, legal)
        ranked_all = sorted(zip(priors, legal), key=lambda item: float(item[0]), reverse=True)
        node.policy = [(action, max(0.0, float(prior))) for prior, action in ranked_all]
        ranked = ranked_all[:self.max_children]
        total = sum(max(0.0, float(p)) for p, _ in ranked)
        if total <= 0 or not math.isfinite(total):
            ranked = [(1.0 / len(ranked), a) for _, a in ranked]
        else:
            ranked = [(max(0.0, float(p)) / total, a) for p, a in ranked]
        node.edges = [NeuralEdge(a, p) for p, a in ranked]
        node.expanded = True
        # Network value is from the side-to-move perspective.
        return float(value) if state.get_current_player() == root_player else -float(value)

    def _select(self, node: NeuralNode, root_player: int) -> NeuralEdge:
        sign = 1.0 if node.state.get_current_player() == root_player else -1.0
        scale = math.sqrt(max(1, node.visits))
        return max(node.edges, key=lambda e: sign * e.q + self.exploration * e.prior * scale / (1 + e.visits))

    def choose_action(self, state: State) -> Action:
        legal = state.get_legal_actions()
        if not legal:
            raise ValueError('No legal actions are available')
        root_player = state.get_current_player()
        # Never miss a legal one-move win, even if the network prior is low.
        for action in legal:
            if state.next(action, check_legal=False).winner() == root_player:
                self.last_root_value = 1.0
                self.last_policy = [{'action': action, 'prior': 1.0}]
                self.last_analysis = [{'action': action, 'visits': 0, 'q': 1.0, 'prior': 1.0}]
                return action
        if len(legal) == 1:
            action = legal[0]
            self.last_root_value = 0.0
            self.last_policy = [{'action': action, 'prior': 1.0}]
            self.last_analysis = [{'action': action, 'visits': 0, 'q': 0.0, 'prior': 1.0}]
            return action
        root = NeuralNode(state.copy())
        self.last_root_value = self._expand(root, root_player)
        self.last_policy = [{'action': action, 'prior': prior} for action, prior in root.policy]
        for _ in range(self.simulations):
            node = root
            path: list[tuple[NeuralNode, NeuralEdge]] = []
            while node.expanded and node.edges:
                edge = self._select(node, root_player)
                path.append((node, edge))
                if edge.child is None:
                    edge.child = NeuralNode(node.state.next(edge.action, check_legal=False))
                node = edge.child
                if not node.expanded:
                    break
            if node.state.is_finished():
                value = evaluate(node.state, root_player)
                node.expanded = True
            else:
                value = self._expand(node, root_player)
            node.visits += 1
            for parent, edge in reversed(path):
                edge.visits += 1
                edge.value_sum += value
                parent.visits += 1
        ranked = sorted(root.edges, key=lambda e: (e.visits, e.q), reverse=True)
        self.last_analysis = [
            {'action': e.action, 'visits': e.visits, 'q': e.q, 'prior': e.prior}
            for e in ranked
        ]

        # Tactical safety override: if the opponent is one unobstructed pawn
        # step from the goal, avoid moves that leave that immediate win available.
        opponent = 3 - root_player
        opponent_pos = state.player2pos if root_player == 1 else state.player1pos
        opponent_goal_distance = opponent_pos[1] if opponent == 2 else state.height - 1 - opponent_pos[1]
        if opponent_goal_distance == 1:
            safe_actions = []
            for action in legal:
                after = state.next(action, check_legal=False)
                if after.winner() == root_player:
                    return action
                opponent_can_win = any(
                    after.is_pawn_move_legal(reply)
                    and after.next(reply, check_legal=False).winner() == opponent
                    for reply in (PawnAction(direction) for direction in PAWN_DIRECTIONS)
                )
                if not opponent_can_win:
                    safe_actions.append(action)
            if safe_actions:
                safe_set = set(safe_actions)
                for edge in ranked:
                    if edge.action in safe_set:
                        return edge.action
                for action, _prior in root.policy:
                    if action in safe_set:
                        return action
        # Re-rank every legal root action using actual path distances. The
        # pretrained network is Quoridor-derived and can undervalue walls, so
        # do not let its top-child pruning hide strategically useful defense.
        own_before = _shortest_goal_distance(state, root_player)
        opp_before = _shortest_goal_distance(state, opponent)
        edge_by_action = {edge.action: edge for edge in root.edges}
        strategic_rows = []
        for action in legal:
            after = state.next(action, check_legal=False)
            own_after = _shortest_goal_distance(after, root_player)
            opp_after = _shortest_goal_distance(after, opponent)
            path_delta = (opp_after - own_after) - (opp_before - own_before)
            edge = edge_by_action.get(action)
            q = edge.q if edge is not None else 0.0
            visits = edge.visits if edge is not None else 0
            prior = edge.prior if edge is not None else next(
                (p for candidate, p in root.policy if candidate == action), 0.0
            )
            # In an opponent-favored race, give extra weight to walls that
            # increase the opponent's shortest route without harming ours.
            defense_bonus = 0.35 if (
                isinstance(action, WallAction)
                and opp_before <= own_before
                and opp_after > opp_before
            ) else 0.0
            strategic_rows.append({
                'action': action, 'visits': visits, 'q': q, 'prior': prior,
                'path_delta': path_delta, 'defense_bonus': defense_bonus,
                'strategic_score': path_delta + defense_bonus
            })
        strategic_rows.sort(
            key=lambda row: (row['strategic_score'], row['q'], row['visits'], row['prior']),
            reverse=True
        )
        self.last_analysis = strategic_rows
        return strategic_rows[0]['action']

    def analyze(self, state: State) -> list[dict]:
        self.choose_action(state)
        return list(self.last_analysis)
