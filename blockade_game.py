"""Rectangular 1v1 Blockade game engine, adapted from SigmaQuoridor's rules.

Board coordinates are (x, y), with (0, 0) at the bottom-left.
For standard Blockade: width=9, height=8, P1=(4,0), P2=(4,7), 8 walls each.
This module intentionally contains the game rules only; neural-network/MCTS
integration is a later step because the original model expects square tensors.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from typing import Union

PAWN_DIRECTIONS = (
    (0, 1), (0, -1), (-1, 0), (1, 0),
    (-1, 1), (1, 1), (-1, -1), (1, -1),
)

@dataclass(frozen=True, slots=True)
class PawnAction:
    direction: tuple[int, int]

@dataclass(frozen=True, slots=True)
class WallAction:
    x: int
    y: int
    orientation: str  # 'h' blocks vertical movement; 'v' blocks horizontal movement

Action = Union[PawnAction, WallAction]

class State:
    def __init__(self, width: int = 9, height: int = 8, depth: int = 0,
                 player1pos: tuple[int, int] | None = None,
                 player2pos: tuple[int, int] | None = None,
                 walls_p1: int = 8, walls_p2: int = 8,
                 hwalls: bytearray | None = None, vwalls: bytearray | None = None,
                 hwall_anchors: set | None = None, vwall_anchors: set | None = None):
        if width < 3 or height < 3:
            raise ValueError("Board width and height must both be at least 3")
        if walls_p1 < 0 or walls_p2 < 0:
            raise ValueError("Wall counts cannot be negative")
        self.width, self.height, self.depth = width, height, depth
        self.player1pos = player1pos if player1pos is not None else (width // 2, 0)
        self.player2pos = player2pos if player2pos is not None else (width // 2, height - 1)
        self._validate_position(self.player1pos)
        self._validate_position(self.player2pos)
        if self.player1pos == self.player2pos:
            raise ValueError("Players cannot occupy the same square")
        size = width * height
        self.hwalls = bytearray(hwalls) if hwalls is not None else bytearray(size)
        self.vwalls = bytearray(vwalls) if vwalls is not None else bytearray(size)
        if len(self.hwalls) != size or len(self.vwalls) != size:
            raise ValueError("Wall storage must contain width * height entries")
        self.hwall_anchors = set(hwall_anchors or ())
        self.vwall_anchors = set(vwall_anchors or ())
        self.walls_p1, self.walls_p2 = walls_p1, walls_p2

    @classmethod
    def standard(cls) -> "State":
        return cls(width=9, height=8, player1pos=(4, 0), player2pos=(4, 7), walls_p1=8, walls_p2=8)

    def _validate_position(self, pos):
        if not (isinstance(pos, tuple) and len(pos) == 2 and self._in_bounds(*pos)):
            raise ValueError(f"Invalid pawn position: {pos}")

    def _idx(self, x: int, y: int) -> int:
        return y * self.width + x

    def _in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def get_current_player(self) -> int:
        return 1 if self.depth % 2 == 0 else 2

    def is_player1_turn(self) -> bool:
        return self.get_current_player() == 1

    def _is_edge_blocked(self, x: int, y: int, dx: int, dy: int) -> bool:
        if dx == 0 and dy == 1:
            return bool(self.hwalls[self._idx(x, y)])
        if dx == 0 and dy == -1:
            return bool(self.hwalls[self._idx(x, y - 1)])
        if dx == 1 and dy == 0:
            return bool(self.vwalls[self._idx(x, y)])
        if dx == -1 and dy == 0:
            return bool(self.vwalls[self._idx(x - 1, y)])
        raise ValueError("Edge checks require an orthogonal direction")

    def is_pawn_move_legal(self, action: PawnAction) -> bool:
        if action.direction not in PAWN_DIRECTIONS:
            return False
        dx, dy = action.direction
        cur = self.player1pos if self.is_player1_turn() else self.player2pos
        opp = self.player2pos if self.is_player1_turn() else self.player1pos
        x, y = cur
        if dx == 0 or dy == 0:
            tx, ty = x + dx, y + dy
            if not self._in_bounds(tx, ty) or self._is_edge_blocked(x, y, dx, dy):
                return False
            if (tx, ty) != opp:
                return True
            jx, jy = tx + dx, ty + dy
            return self._in_bounds(jx, jy) and not self._is_edge_blocked(tx, ty, dx, dy)
        # Diagonal go-around: opponent must be adjacent on one axis, and the
        # straight continuation on that axis must be blocked by wall or edge.
        for jump_dir, side_dir in (((dx, 0), (0, dy)), ((0, dy), (dx, 0))):
            jdx, jdy = jump_dir
            sdx, sdy = side_dir
            mx, my = x + jdx, y + jdy
            if (mx, my) != opp or self._is_edge_blocked(x, y, jdx, jdy):
                continue
            px, py = mx + jdx, my + jdy
            if self._in_bounds(px, py) and not self._is_edge_blocked(mx, my, jdx, jdy):
                continue
            lx, ly = mx + sdx, my + sdy
            if self._in_bounds(lx, ly) and not self._is_edge_blocked(mx, my, sdx, sdy):
                return True
        return False

    def _pawn_destination(self, action: PawnAction) -> tuple[int, int]:
        dx, dy = action.direction
        x, y = self.player1pos if self.is_player1_turn() else self.player2pos
        opp = self.player2pos if self.is_player1_turn() else self.player1pos
        if (x + dx, y + dy) == opp:
            return (x + 2 * dx, y + 2 * dy) if (dx == 0 or dy == 0) else (x + dx, y + dy)
        return x + dx, y + dy

    def _wall_overlaps(self, action: WallAction) -> bool:
        x, y = action.x, action.y
        if action.orientation == 'h':
            return ((x, y) in self.hwall_anchors or (x - 1, y) in self.hwall_anchors
                    or (x + 1, y) in self.hwall_anchors or (x, y) in self.vwall_anchors)
        return ((x, y) in self.vwall_anchors or (x, y - 1) in self.vwall_anchors
                or (x, y + 1) in self.vwall_anchors or (x, y) in self.hwall_anchors)

    def _apply_wall_bits(self, action: WallAction, value: int):
        x, y = action.x, action.y
        if action.orientation == 'h':
            self.hwalls[self._idx(x, y)] = value
            self.hwalls[self._idx(x + 1, y)] = value
        else:
            self.vwalls[self._idx(x, y)] = value
            self.vwalls[self._idx(x, y + 1)] = value

    def has_path(self, start: tuple[int, int], goal_row: int) -> bool:
        sx, sy = start
        seen = bytearray(self.width * self.height)
        seen[self._idx(sx, sy)] = 1
        q = deque([(sx, sy)])
        while q:
            x, y = q.popleft()
            if y == goal_row:
                return True
            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                nx, ny = x + dx, y + dy
                if not self._in_bounds(nx, ny) or self._is_edge_blocked(x, y, dx, dy):
                    continue
                i = self._idx(nx, ny)
                if not seen[i]:
                    seen[i] = 1
                    q.append((nx, ny))
        return False

    def is_wall_legal(self, action: WallAction) -> bool:
        if action.orientation not in ('h', 'v'):
            return False
        x, y = action.x, action.y
        # A wall spans two adjacent edges; both orientations use this anchor grid.
        if not (0 <= x < self.width - 1 and 0 <= y < self.height - 1):
            return False
        remaining = self.walls_p1 if self.is_player1_turn() else self.walls_p2
        if remaining <= 0 or self._wall_overlaps(action):
            return False
        self._apply_wall_bits(action, 1)
        try:
            return (self.has_path(self.player1pos, self.height - 1)
                    and self.has_path(self.player2pos, 0))
        finally:
            self._apply_wall_bits(action, 0)

    def get_legal_actions(self) -> list[Action]:
        if self.winner():
            return []
        actions: list[Action] = [PawnAction(d) for d in PAWN_DIRECTIONS
                                 if self.is_pawn_move_legal(PawnAction(d))]
        remaining = self.walls_p1 if self.is_player1_turn() else self.walls_p2
        if remaining:
            for y in range(self.height - 1):
                for x in range(self.width - 1):
                    for orientation in ('h', 'v'):
                        a = WallAction(x, y, orientation)
                        if self.is_wall_legal(a):
                            actions.append(a)
        return actions

    def winner(self) -> int:
        if self.player1pos[1] == self.height - 1:
            return 1
        if self.player2pos[1] == 0:
            return 2
        return 0

    def is_finished(self) -> bool:
        return bool(self.winner()) or not self.get_legal_actions() or self.depth >= 200

    def next(self, action: Action, check_legal: bool = True) -> "State":
        if check_legal and action not in self.get_legal_actions():
            raise ValueError(f"Illegal action: {action}")
        nxt = self.copy()
        if isinstance(action, PawnAction):
            dest = nxt._pawn_destination(action)
            if nxt.is_player1_turn():
                nxt.player1pos = dest
            else:
                nxt.player2pos = dest
        elif isinstance(action, WallAction):
            nxt._apply_wall_bits(action, 1)
            if action.orientation == 'h':
                nxt.hwall_anchors.add((action.x, action.y))
            else:
                nxt.vwall_anchors.add((action.x, action.y))
            if nxt.is_player1_turn():
                nxt.walls_p1 -= 1
            else:
                nxt.walls_p2 -= 1
        else:
            raise TypeError(f"Unknown action type: {type(action).__name__}")
        nxt.depth += 1
        return nxt

    def copy(self) -> "State":
        return State(self.width, self.height, self.depth, self.player1pos, self.player2pos,
                     self.walls_p1, self.walls_p2, self.hwalls, self.vwalls,
                     self.hwall_anchors, self.vwall_anchors)

    def board_matrix(self) -> list[list[int]]:
        board = [[0 for _ in range(self.width)] for _ in range(self.height)]
        board[self.player1pos[1]][self.player1pos[0]] = 1
        board[self.player2pos[1]][self.player2pos[0]] = 2
        return board

    def __repr__(self) -> str:
        return (f"State({self.width}x{self.height}, turn=P{self.get_current_player()}, "
                f"P1={self.player1pos}, P2={self.player2pos}, "
                f"walls={self.walls_p1}:{self.walls_p2})")


def action_space_size(width: int = 9, height: int = 8) -> int:
    """8 pawn-direction slots plus two rectangular wall-anchor planes."""
    return 8 + 2 * (width - 1) * (height - 1)


def action_to_index(action: Action, width: int = 9, height: int = 8) -> int:
    if isinstance(action, PawnAction):
        return PAWN_DIRECTIONS.index(action.direction)
    if isinstance(action, WallAction):
        if action.orientation not in ('h', 'v') or not (0 <= action.x < width - 1 and 0 <= action.y < height - 1):
            raise ValueError("Wall action is outside the rectangular action space")
        plane = (width - 1) * (height - 1)
        offset = 0 if action.orientation == 'h' else plane
        return 8 + offset + action.y * (width - 1) + action.x
    raise TypeError(f"Unknown action type: {type(action).__name__}")


def index_to_action(index: int, width: int = 9, height: int = 8) -> Action:
    total = action_space_size(width, height)
    if not 0 <= index < total:
        raise ValueError(f"Action index must be in [0, {total})")
    if index < 8:
        return PawnAction(PAWN_DIRECTIONS[index])
    plane = (width - 1) * (height - 1)
    n = index - 8
    orientation = 'h'
    if n >= plane:
        n -= plane
        orientation = 'v'
    return WallAction(n % (width - 1), n // (width - 1), orientation)


if __name__ == "__main__":
    s = State.standard()
    print(s)
    print(f"Initial legal actions: {len(s.get_legal_actions())}")
    print(f"Rectangular action space: {action_space_size(9, 8)}")
