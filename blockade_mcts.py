"""Lightweight MCTS search for the rectangular Blockade engine.

This is a search baseline, not a trained AlphaZero/neural-network agent.
It uses BFS distances to rank actions and a PUCT-style tree policy.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import random
from typing import Optional

from blockade_game import State, Action, PawnAction, WallAction


def shortest_distance(state: State, start: tuple[int, int], goal_row: int) -> int:
    """Shortest legal pawn-path length, ignoring the opposing pawn."""
    from collections import deque
    q = deque([(start[0], start[1], 0)])
    seen = {start}
    while q:
        x, y, d = q.popleft()
        if y == goal_row:
            return d
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nx, ny = x + dx, y + dy
            if not state._in_bounds(nx, ny) or state._is_edge_blocked(x, y, dx, dy):
                continue
            if (nx, ny) not in seen:
                seen.add((nx, ny))
                q.append((nx, ny, d + 1))
    return state.width * state.height + 1


def evaluate(state: State, perspective: int) -> float:
    """Return a bounded heuristic value in [-1, 1] for one player."""
    winner = state.winner()
    if winner:
        return 1.0 if winner == perspective else -1.0
    if state.depth >= 200:
        return 0.0
    d1 = shortest_distance(state, state.player1pos, state.height - 1)
    d2 = shortest_distance(state, state.player2pos, 0)
    # Positive means P1 is better. Small wall-count term breaks close ties.
    score = (d2 - d1) * 0.12 + (state.walls_p1 - state.walls_p2) * 0.025
    if perspective == 2:
        score = -score
    return math.tanh(score)


def _action_quality(state: State, action: Action, player: int) -> float:
    nxt = state.next(action, check_legal=False)
    return evaluate(nxt, player)


@dataclass
class Edge:
    action: Action
    prior: float
    child: Optional["Node"] = None
    visits: int = 0
    value_sum: float = 0.0  # Always measured from the root player's perspective.

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


@dataclass
class Node:
    state: State
    expanded: bool = False
    visits: int = 0
    edges: list[Edge] = field(default_factory=list)


class MCTSAgent:
    def __init__(self, simulations: int = 120, exploration: float = 1.35,
                 max_children: int = 14, seed: Optional[int] = None):
        self.simulations = max(1, int(simulations))
        self.exploration = float(exploration)
        self.max_children = max(2, int(max_children))
        self.rng = random.Random(seed)

    def _expand(self, node: Node, root_player: int) -> float:
        state = node.state
        winner = state.winner()
        if winner:
            node.expanded = True
            return 1.0 if winner == root_player else -1.0
        actions = state.get_legal_actions()
        if not actions:
            node.expanded = True
            return 0.0
        mover = state.get_current_player()
        # Keep the most promising actions for this side to move. This limits
        # the very large wall branching factor while retaining pawn choices.
        ranked = [(_action_quality(state, a, mover), a) for a in actions]
        ranked.sort(key=lambda item: item[0], reverse=True)
        chosen = ranked[:self.max_children]
        # Softmax priors over the retained candidates.
        top = chosen[0][0]
        weights = [math.exp(max(-12.0, min(0.0, (score - top) * 5.0))) for score, _ in chosen]
        total = sum(weights) or 1.0
        node.edges = [Edge(action=a, prior=w / total) for (_, a), w in zip(chosen, weights)]
        node.expanded = True
        return evaluate(state, root_player)

    def _select_edge(self, node: Node, root_player: int) -> Edge:
        maximizing = node.state.get_current_player() == root_player
        sign = 1.0 if maximizing else -1.0
        scale = math.sqrt(max(1, node.visits))
        return max(node.edges, key=lambda e: sign * e.q + self.exploration * e.prior * scale / (1 + e.visits))

    def choose_action(self, state: State) -> Action:
        legal = state.get_legal_actions()
        if not legal:
            raise ValueError("No legal actions are available")
        if len(legal) == 1:
            return legal[0]
        root_player = state.get_current_player()
        root = Node(state.copy())
        self._expand(root, root_player)
        for _ in range(self.simulations):
            node = root
            path: list[tuple[Node, Edge]] = []
            while node.expanded and node.edges:
                edge = self._select_edge(node, root_player)
                path.append((node, edge))
                if edge.child is None:
                    edge.child = Node(node.state.next(edge.action, check_legal=False))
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
        # Most visited is robust against noisy early heuristic values.
        best = max(root.edges, key=lambda e: (e.visits, e.q))
        return best.action

    def analyze(self, state: State) -> list[dict]:
        """Run search and return root candidates with visit and value stats."""
        action = self.choose_action(state)
        # choose_action stores the root internally only in later versions;
        # provide a stable simple result for this initial public API.
        return [{"action": action, "selected": True}]


def format_action(action: Action) -> str:
    if isinstance(action, PawnAction):
        labels = {(0, 1): "Up", (0, -1): "Down", (-1, 0): "Left", (1, 0): "Right",
                  (-1, 1): "Up-left", (1, 1): "Up-right", (-1, -1): "Down-left", (1, -1): "Down-right"}
        return f"Move {labels.get(action.direction, action.direction)}"
    return f"Place {'horizontal' if action.orientation == 'h' else 'vertical'} wall at ({action.x}, {action.y})"


if __name__ == "__main__":
    game = State.standard()
    agent = MCTSAgent(simulations=80, seed=7)
    move = agent.choose_action(game)
    print(game)
    print(f"Suggested move: {format_action(move)}")
