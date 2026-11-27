"""Rectangular Blockade adapter for the trained SigmaQuoridor PyTorch checkpoint.

The source checkpoint remains untouched.  Its convolutional trunk and all
same-shaped heads are loaded verbatim; only the rectangular output slicing and
action indexing differ from the original square-board network.
"""
from __future__ import annotations
from collections import deque
from pathlib import Path
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from blockade_game import State, PawnAction, WallAction, Action, action_to_index, action_space_size

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
ORIGINAL_WALL_NORMALIZER = 10.0  # preserve the input scale used by the Quoridor checkpoint

class ResidualBlock(nn.Module):
    def __init__(self, filters: int):
        super().__init__()
        self.conv1 = nn.Conv2d(filters, filters, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(filters)
        self.conv2 = nn.Conv2d(filters, filters, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(filters)
    def forward(self, x):
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))) + x)

class GPoolResidualBlock(nn.Module):
    def __init__(self, filters: int, gpool_channels: int | None = None):
        super().__init__()
        c_pool = gpool_channels if gpool_channels is not None else max(8, filters // 4)
        c_reg = filters - c_pool
        if c_reg <= 0:
            raise ValueError("gpool_channels must be smaller than filters")
        self.c_reg, self.c_pool = c_reg, c_pool
        self.conv1 = nn.Conv2d(filters, c_reg + c_pool, 3, padding=1, bias=False)
        self.bn1_reg = nn.BatchNorm2d(c_reg)
        self.bn1_pool = nn.BatchNorm2d(c_pool)
        self.gpool_fc = nn.Linear(2 * c_pool, c_reg)
        self.conv2 = nn.Conv2d(c_reg, filters, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(filters)
    def forward(self, x):
        y = self.conv1(x)
        r = self.bn1_reg(y[:, :self.c_reg])
        p = F.relu(self.bn1_pool(y[:, self.c_reg:]))
        pooled = torch.cat((p.mean((2, 3)), p.amax((2, 3))), dim=1)
        r = F.relu(r + self.gpool_fc(pooled)[:, :, None, None])
        return F.relu(self.bn2(self.conv2(r)) + x)

class BlockadeNetwork(nn.Module):
    """SigmaQuoridor architecture with independent rectangular board dimensions."""
    def __init__(self, width=9, height=8, filters=128, num_residual=10, gpool_every=3):
        super().__init__()
        self.width, self.height = width, height
        self.register_buffer("boardsize_marker", torch.tensor(9))  # retain checkpoint metadata; spatial input is rectangular
        self.filters, self.num_residual, self.gpool_every = filters, num_residual, gpool_every
        self.conv = nn.Conv2d(8, filters, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(filters)
        self.residuals = nn.Sequential(*[
            GPoolResidualBlock(filters) if gpool_every and (i + 1) % gpool_every == 0 else ResidualBlock(filters)
            for i in range(num_residual)
        ])
        self.policy_pawn_fc1 = nn.Linear(3 * filters, 64)
        self.policy_pawn_fc2 = nn.Linear(64, 8)
        self.policy_h_conv = nn.Conv2d(filters, 1, 1, bias=False)
        self.policy_h_bn = nn.BatchNorm2d(1)
        self.policy_v_conv = nn.Conv2d(filters, 1, 1, bias=False)
        self.policy_v_bn = nn.BatchNorm2d(1)
        self.value_conv = nn.Conv2d(filters, 32, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(32)
        self.value_pool_fc = nn.Linear(64, 128)
        self.value_fc2 = nn.Linear(128, 1)

    def forward(self, x):
        b = x.shape[0]
        x_in = x
        trunk = self.residuals(F.relu(self.bn(self.conv(x))))
        my = (trunk * x_in[:, 0:1]).sum((2, 3))
        opp = (trunk * x_in[:, 1:2]).sum((2, 3))
        glob = trunk.mean((2, 3))
        pawn = self.policy_pawn_fc2(F.relu(self.policy_pawn_fc1(torch.cat((my, opp, glob), 1))))
        # Blockade has an (height-1) x (width-1) wall-anchor grid, not a square one.
        h = F.relu(self.policy_h_bn(self.policy_h_conv(trunk)))[:, 0, :self.height-1, :self.width-1].contiguous().view(b, -1)
        v = F.relu(self.policy_v_bn(self.policy_v_conv(trunk)))[:, 0, :self.height-1, :self.width-1].contiguous().view(b, -1)
        logits = torch.cat((pawn, h, v), dim=1)
        val = F.relu(self.value_bn(self.value_conv(trunk)))
        val = torch.cat((val.mean((2, 3)), val.amax((2, 3))), dim=1)
        val = torch.tanh(self.value_fc2(F.relu(self.value_pool_fc(val))))
        return logits, val


def _distance_grid(state: State, goal_row: int) -> np.ndarray:
    w, h = state.width, state.height
    inf = w * h
    dist = np.full((h, w), inf, dtype=np.int32)
    q = deque()
    for x in range(w):
        dist[goal_row, x] = 0
        q.append((x, goal_row))
    while q:
        x, y = q.popleft()
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < w and 0 <= ny < h) or dist[ny, nx] != inf:
                continue
            if state._is_edge_blocked(x, y, dx, dy):
                continue
            dist[ny, nx] = dist[y, x] + 1
            q.append((nx, ny))
    return dist


def encode_state(state: State) -> np.ndarray:
    """Return the original eight feature planes in the side-to-move perspective."""
    w, h = state.width, state.height
    hw = np.frombuffer(state.hwalls, dtype=np.uint8).reshape(h, w).astype(np.float32)
    vw = np.frombuffer(state.vwalls, dtype=np.uint8).reshape(h, w).astype(np.float32)
    my_dist = _distance_grid(state, h - 1 if state.is_player1_turn() else 0)
    opp_dist = _distance_grid(state, 0 if state.is_player1_turn() else h - 1)
    if state.is_player1_turn():
        my_pos, opp_pos = state.player1pos, state.player2pos
        my_walls, opp_walls = state.walls_p1, state.walls_p2
    else:
        my_pos = (state.player2pos[0], h - 1 - state.player2pos[1])
        opp_pos = (state.player1pos[0], h - 1 - state.player1pos[1])
        my_walls, opp_walls = state.walls_p2, state.walls_p1
        # Horizontal wall bits describe gaps between rows; vertical bits describe
        # segments within rows, so their vertical reflections differ by one row.
        flipped_hw = np.zeros_like(hw)
        flipped_hw[:h-1] = hw[:h-1][::-1]
        hw = flipped_hw
        vw = vw[::-1].copy()
        my_dist = my_dist[::-1].copy()
        opp_dist = opp_dist[::-1].copy()
    planes = np.zeros((8, h, w), dtype=np.float32)
    planes[0, my_pos[1], my_pos[0]] = 1.0
    planes[1, opp_pos[1], opp_pos[0]] = 1.0
    planes[2], planes[3] = hw, vw
    planes[4].fill(my_walls / ORIGINAL_WALL_NORMALIZER)
    planes[5].fill(opp_walls / ORIGINAL_WALL_NORMALIZER)
    max_dist, inf = w * h - 1, w * h
    planes[6] = np.where(my_dist < inf, my_dist / max_dist, 1.0)
    planes[7] = np.where(opp_dist < inf, opp_dist / max_dist, 1.0)
    return planes


def vertical_policy_permutation(width=9, height=8) -> np.ndarray:
    """Map raw-board action indices to the canonical vertically-flipped frame."""
    ww = width - 1
    hh = height - 1
    plane = ww * hh
    perm = np.empty(action_space_size(width, height), dtype=np.int64)
    pawn_flip = (1, 0, 2, 3, 6, 7, 4, 5)
    perm[:8] = pawn_flip
    for y in range(hh):
        for x in range(ww):
            perm[8 + y * ww + x] = 8 + (hh - 1 - y) * ww + x
            perm[8 + plane + y * ww + x] = 8 + plane + (hh - 1 - y) * ww + x
    return perm


def load_blockade_network(checkpoint: str | Path, device=None) -> BlockadeNetwork:
    device = device or DEVICE
    sd = torch.load(str(checkpoint), map_location=device, weights_only=True)
    if "model_state" in sd:
        sd = sd["model_state"]
    filters = int(sd["conv.weight"].shape[0])
    residual_ids = {int(k.split('.')[1]) for k in sd if k.startswith('residuals.') and k.endswith('.conv1.weight')}
    gpool_ids = {int(k.split('.')[1]) for k in sd if k.startswith('residuals.') and k.endswith('.gpool_fc.weight')}
    model = BlockadeNetwork(9, 8, filters, len(residual_ids), min(gpool_ids) + 1 if gpool_ids else 0).to(device)
    # All tensors should match: the model only changes output slicing, not parameter shapes.
    result = model.load_state_dict(sd, strict=True)
    model.eval()
    model.checkpoint_architecture = {
        "source_boardsize": int(sd["boardsize_marker"].item()) if "boardsize_marker" in sd else None,
        "filters": filters, "residual_blocks": len(residual_ids), "gpool_blocks": sorted(gpool_ids),
        "transferred_all_weights": True,
    }
    return model


class BlockadeNNEvaluator:
    """Adapter for the Blockade MCTS evaluator contract: (legal priors, value)."""
    def __init__(self, model: BlockadeNetwork, device=None):
        self.model = model
        self.device = device or next(model.parameters()).device
        self.permutation = vertical_policy_permutation(model.width, model.height)

    @torch.no_grad()
    def __call__(self, state: State, legal_actions: list[Action]):
        planes = encode_state(state)
        x = torch.from_numpy(planes).unsqueeze(0).to(self.device)
        logits, value = self.model(x)
        probs = torch.softmax(logits[0], dim=0).cpu().numpy()
        if not state.is_player1_turn():
            # Convert canonical policy probabilities back to raw board indices.
            raw = np.empty_like(probs)
            raw[self.permutation] = probs
            probs = raw
        priors = np.asarray([probs[action_to_index(a, state.width, state.height)] for a in legal_actions], dtype=np.float64)
        total = priors.sum()
        if not np.isfinite(total) or total <= 0:
            priors = np.full(len(legal_actions), 1.0 / max(1, len(legal_actions)), dtype=np.float64)
        else:
            priors /= total
        return priors, float(value.item())


def make_blockade_evaluator(checkpoint: str | Path, device=None) -> BlockadeNNEvaluator:
    model = load_blockade_network(checkpoint, device=device)
    return BlockadeNNEvaluator(model, device=device or next(model.parameters()).device)
