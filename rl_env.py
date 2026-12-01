"""Warehouse Shelf Restocking Reinforcement Learning Environment.

Gymnasium-compatible environment modeling a three-stage warehouse restocking
problem:
    1. Inventory allocation: assigning sequential incoming boxes to pallets
       within capacity limits.
    2. Pallet selection and dispatch: deciding when and which pallet to
       dispatch from the staging area.
    3. Navigation and restocking: transporting a single pallet through the
       store area to restock designated shelves while minimizing travel
       distance, avoiding empty-pallet trips, lookup penalties, and capacity
       violations, under configurable movement disturbances.
"""

from __future__ import annotations

from collections import deque
from contextlib import closing
from io import StringIO
from typing import Any

import gymnasium as gym
from gymnasium import Env, spaces, utils
from gymnasium.envs.toy_text.utils import categorical_sample
import numpy as np


class WarehouseRestockEnv(Env):
    """Gymnasium environment for warehouse shelf restocking optimization.

    The warehouse is divided into:
    - Staging area (row 0, with the staging/dispatch dock at ``(0, 0)``).
    - Store area (rows ``1 .. grid_rows - 1``), containing ``num_shelves``
      designated shelf locations.

    Incoming boxes arrive sequentially at the staging dock, each destined for
    one of the shelves according to ``box_distribution``. The agent allocates
    boxes onto ``num_pallets`` pallets (each with ``pallet_capacity``),
    dispatches one pallet at a time, navigates the store to restock matching
    shelves, and returns to the dock to handle remaining pallets/boxes.

    Attributes:
        P: Dictionary mapping ``state -> action -> list[(prob, next_state, reward, terminated)]``
            for reachable states (when ``build_transitions=True``), enabling
            model-based algorithms such as Value Iteration.
    """

    metadata = {
        "render_modes": ["human", "ansi"],
        "render_fps": 4,
    }

    def __init__(
        self,
        render_mode: str | None = None,
        grid_rows: int = 3,
        grid_cols: int = 4,
        num_pallets: int = 2,
        pallet_capacity: int = 2,
        shelf_locations: tuple[tuple[int, int], ...] = ((1, 3), (2, 2)),
        shelf_capacities: tuple[int, ...] | None = None,
        total_boxes: int = 3,
        box_distribution: tuple[float, ...] | None = None,
        noise_prob: float = 0.0,
        noise_magnitude: int = 1,
        obstacles: tuple[tuple[int, int], ...] = (),
        max_steps: int | None = 200,
        travel_penalty: float = -1.0,
        empty_pallet_penalty: float = -0.5,
        stocking_penalty: float = -5.0,
        pallet_violation_penalty: float = -5.0,
        lookup_penalty_warehouse: float = -2.0,
        lookup_penalty_staging: float = -0.2,
        restock_reward: float = 10.0,
        completion_bonus: float = 20.0,
        build_transitions: bool = True,
    ) -> None:
        super().__init__()

        if grid_rows < 2 or grid_cols < 2:
            raise ValueError("Grid must be at least 2x2 (staging + store).")
        if num_pallets < 1 or pallet_capacity < 1:
            raise ValueError("num_pallets and pallet_capacity must be >= 1.")
        if len(shelf_locations) < 1:
            raise ValueError("At least one shelf location is required.")
        if not (0.0 <= noise_prob <= 1.0):
            raise ValueError("noise_prob must be in [0.0, 1.0].")
        if noise_magnitude < 1:
            raise ValueError("noise_magnitude must be >= 1.")

        self.render_mode = render_mode
        self.grid_rows = int(grid_rows)
        self.grid_cols = int(grid_cols)
        self.num_cells = self.grid_rows * self.grid_cols
        self.dock_pos = (0, 0)
        self.num_pallets = int(num_pallets)
        self.pallet_capacity = int(pallet_capacity)
        self.shelf_locations = tuple(tuple(loc) for loc in shelf_locations)
        self.num_shelves = len(self.shelf_locations)
        self.obstacles = frozenset(tuple(obs) for obs in obstacles)

        for loc in self.shelf_locations:
            if not (0 <= loc[0] < self.grid_rows and 0 <= loc[1] < self.grid_cols):
                raise ValueError(f"Shelf location {loc} is out of grid bounds.")
            if loc == self.dock_pos:
                raise ValueError("Shelf cannot be placed on the staging dock (0, 0).")
            if loc in self.obstacles:
                raise ValueError(f"Shelf location {loc} overlaps with an obstacle.")
        if self.dock_pos in self.obstacles:
            raise ValueError("Staging dock (0, 0) cannot be an obstacle.")

        if shelf_capacities is None:
            self.shelf_capacities = tuple(total_boxes for _ in range(self.num_shelves))
        else:
            if len(shelf_capacities) != self.num_shelves:
                raise ValueError("shelf_capacities length must match shelf_locations.")
            self.shelf_capacities = tuple(int(c) for c in shelf_capacities)

        self.total_boxes = int(total_boxes)
        if self.total_boxes < 1:
            raise ValueError("total_boxes must be >= 1.")

        if box_distribution is None:
            self.box_distribution = tuple(
                1.0 / self.num_shelves for _ in range(self.num_shelves)
            )
        else:
            if len(box_distribution) != self.num_shelves:
                raise ValueError("box_distribution length must match shelf_locations.")
            dist_sum = float(sum(box_distribution))
            if dist_sum <= 0.0:
                raise ValueError("box_distribution must sum to a positive value.")
            self.box_distribution = tuple(float(p) / dist_sum for p in box_distribution)

        self.noise_prob = float(noise_prob)
        self.noise_magnitude = int(noise_magnitude)
        self.max_steps = max_steps

        # Reward configuration
        self.travel_penalty = float(travel_penalty)
        self.empty_pallet_penalty = float(empty_pallet_penalty)
        self.stocking_penalty = float(stocking_penalty)
        self.pallet_violation_penalty = float(pallet_violation_penalty)
        self.lookup_penalty_warehouse = float(lookup_penalty_warehouse)
        self.lookup_penalty_staging = float(lookup_penalty_staging)
        self.restock_reward = float(restock_reward)
        self.completion_bonus = float(completion_bonus)

        # Enumerate valid single-pallet contents (counts per shelf summing <= pallet_capacity)
        self.pallet_configs: list[tuple[int, ...]] = self._enumerate_pallet_configs()
        self.pallet_config_to_idx: dict[tuple[int, ...], int] = {
            cfg: idx for idx, cfg in enumerate(self.pallet_configs)
        }
        self.num_pallet_configs = len(self.pallet_configs)

        # Action indices
        # 0: South, 1: North, 2: East, 3: West
        # 4 .. 4 + P - 1: Allocate current box to pallet p
        # 4 + P .. 4 + 2P - 1: Dispatch pallet p
        # 4 + 2P: Restock shelf
        # 4 + 2P + 1: Dock / return pallet at staging dock
        # 4 + 2P + 2: Lookup box delivery location
        self.ACTION_SOUTH = 0
        self.ACTION_NORTH = 1
        self.ACTION_EAST = 2
        self.ACTION_WEST = 3
        self.ALLOCATE_OFFSET = 4
        self.DISPATCH_OFFSET = 4 + self.num_pallets
        self.ACTION_RESTOCK = 4 + 2 * self.num_pallets
        self.ACTION_DOCK = 4 + 2 * self.num_pallets + 1
        self.ACTION_LOOKUP = 4 + 2 * self.num_pallets + 2
        self.num_actions = 4 + 2 * self.num_pallets + 3

        # State space radices for mixed-radix encode/decode
        # Components:
        #   pos_idx: 0 .. num_cells - 1
        #   carrying_idx: 0 (not carrying / at staging) or 1..num_pallets (pallet p = carrying_idx - 1)
        #   pallet_0_idx .. pallet_{P-1}_idx: 0 .. num_pallet_configs - 1
        #   current_box: 0 .. num_shelves (num_shelves means no current box)
        #   boxes_remaining: 0 .. total_boxes - 1
        #   shelf_stock_0 .. shelf_stock_{S-1}: 0 .. shelf_capacities[s]
        self._radices = (
            [self.num_cells, self.num_pallets + 1]
            + [self.num_pallet_configs] * self.num_pallets
            + [self.num_shelves + 1, self.total_boxes]
            + [cap + 1 for cap in self.shelf_capacities]
        )
        self.num_states = int(np.prod(self._radices))

        self.action_space = spaces.Discrete(self.num_actions)
        self.observation_space = spaces.Discrete(self.num_states)

        # Initial state distribution (over valid initial states)
        self.initial_states: list[tuple[float, int]] = []
        empty_pallets = (0,) * self.num_pallets
        empty_shelves = (0,) * self.num_shelves
        for box_type, prob in enumerate(self.box_distribution):
            if prob > 0.0:
                s0 = self.encode(
                    row=0,
                    col=0,
                    carrying=-1,
                    pallet_idxs=empty_pallets,
                    current_box=box_type,
                    boxes_remaining=self.total_boxes - 1,
                    shelf_stocks=empty_shelves,
                )
                self.initial_states.append((prob, s0))

        self.P: dict[int, dict[int, list[tuple[float, int, float, bool]]]] = {}
        if build_transitions:
            self._build_transition_model()

        # Episode runtime state
        self.s: int = self.initial_states[0][1]
        self.lastaction: int | None = None
        self.step_count: int = 0
        self.episode_metrics: dict[str, Any] = {}

    def _enumerate_pallet_configs(self) -> list[tuple[int, ...]]:
        """Enumerate all valid box-count tuples for a single pallet."""
        configs: list[tuple[int, ...]] = []

        def backtrack(idx: int, remaining: int, current: list[int]) -> None:
            if idx == self.num_shelves:
                configs.append(tuple(current))
                return
            for count in range(remaining + 1):
                current.append(count)
                backtrack(idx + 1, remaining - count, current)
                current.pop()

        backtrack(0, self.pallet_capacity, [])
        return configs

    def encode(
        self,
        row: int,
        col: int,
        carrying: int,
        pallet_idxs: tuple[int, ...],
        current_box: int,
        boxes_remaining: int,
        shelf_stocks: tuple[int, ...],
    ) -> int:
        """Encode structured state components into a single integer."""
        pos_idx = row * self.grid_cols + col
        carrying_idx = carrying + 1  # -1 -> 0, 0 -> 1, ...
        values = (
            [pos_idx, carrying_idx]
            + list(pallet_idxs)
            + [current_box, boxes_remaining]
            + list(shelf_stocks)
        )
        code = 0
        for val, radix in zip(values, self._radices):
            code = code * radix + val
        return int(code)

    def decode(
        self, state: int
    ) -> tuple[int, int, int, tuple[int, ...], int, int, tuple[int, ...]]:
        """Decode an integer state into structured components.

        Returns:
            ``(row, col, carrying, pallet_idxs, current_box, boxes_remaining, shelf_stocks)``
        """
        i = int(state)
        parts: list[int] = []
        for radix in reversed(self._radices):
            parts.append(i % radix)
            i //= radix
        assert i == 0, f"Invalid state index {state}"
        parts.reverse()

        pos_idx = parts[0]
        row, col = divmod(pos_idx, self.grid_cols)
        carrying = parts[1] - 1
        p_end = 2 + self.num_pallets
        pallet_idxs = tuple(parts[2:p_end])
        current_box = parts[p_end]
        boxes_remaining = parts[p_end + 1]
        shelf_stocks = tuple(parts[p_end + 2 :])
        return row, col, carrying, pallet_idxs, current_box, boxes_remaining, shelf_stocks

    def _move_cell(self, row: int, col: int, dr: int, dc: int, steps: int = 1) -> tuple[int, int]:
        """Move up to ``steps`` cells in direction ``(dr, dc)``, stopping at walls/obstacles."""
        r, c = row, col
        for _ in range(steps):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < self.grid_rows and 0 <= nc < self.grid_cols):
                break
            if (nr, nc) in self.obstacles:
                break
            r, c = nr, nc
        return r, c

    def _compute_transitions(
        self, state: int, action: int
    ) -> list[tuple[float, int, float, bool]]:
        """Compute transition list ``[(prob, next_state, reward, terminated)]``."""
        (
            row,
            col,
            carrying,
            pallet_idxs,
            current_box,
            boxes_remaining,
            shelf_stocks,
        ) = self.decode(state)

        # Navigation actions (0..3)
        if action <= 3:
            # Movement requires an active dispatched pallet
            if carrying == -1:
                return [(1.0, state, self.empty_pallet_penalty, False)]

            carried_counts = self.pallet_configs[pallet_idxs[carrying]]
            is_empty = sum(carried_counts) == 0
            move_reward = (
                self.empty_pallet_penalty if is_empty else self.travel_penalty
            )

            # (forward, left, right) relative to heading
            moves = {
                0: ((1, 0), (0, 1), (0, -1)),   # South
                1: ((-1, 0), (0, -1), (0, 1)),  # North
                2: ((0, 1), (-1, 0), (1, 0)),   # East
                3: ((0, -1), (1, 0), (-1, 0)),  # West
            }
            fwd, left, right = moves[action]
            intended = self._move_cell(row, col, fwd[0], fwd[1], steps=1)

            if self.noise_prob <= 0.0 or intended == (row, col):
                next_state = self.encode(
                    intended[0],
                    intended[1],
                    carrying,
                    pallet_idxs,
                    current_box,
                    boxes_remaining,
                    shelf_stocks,
                )
                return [(1.0, next_state, move_reward, False)]

            left_pos = self._move_cell(
                row, col, left[0], left[1], steps=self.noise_magnitude
            )
            right_pos = self._move_cell(
                row, col, right[0], right[1], steps=self.noise_magnitude
            )
            lat_prob = self.noise_prob / 2.0
            outcomes: dict[int, float] = {}
            for pos, prob in (
                (intended, 1.0 - self.noise_prob),
                (left_pos, lat_prob),
                (right_pos, lat_prob),
            ):
                ns = self.encode(
                    pos[0],
                    pos[1],
                    carrying,
                    pallet_idxs,
                    current_box,
                    boxes_remaining,
                    shelf_stocks,
                )
                outcomes[ns] = outcomes.get(ns, 0.0) + prob
            return [(p, ns, move_reward, False) for ns, p in outcomes.items()]

        # Allocation actions: assign current_box to pallet p
        if self.ALLOCATE_OFFSET <= action < self.DISPATCH_OFFSET:
            p_idx = action - self.ALLOCATE_OFFSET
            if carrying != -1 or current_box >= self.num_shelves:
                return [(1.0, state, self.pallet_violation_penalty, False)]

            counts = list(self.pallet_configs[pallet_idxs[p_idx]])
            if sum(counts) >= self.pallet_capacity:
                return [(1.0, state, self.pallet_violation_penalty, False)]

            counts[current_box] += 1
            new_pallet_idxs = list(pallet_idxs)
            new_pallet_idxs[p_idx] = self.pallet_config_to_idx[tuple(counts)]
            new_pallet_tuple = tuple(new_pallet_idxs)

            if boxes_remaining > 0:
                transitions: list[tuple[float, int, float, bool]] = []
                for next_box, prob in enumerate(self.box_distribution):
                    if prob > 0.0:
                        ns = self.encode(
                            row,
                            col,
                            carrying,
                            new_pallet_tuple,
                            next_box,
                            boxes_remaining - 1,
                            shelf_stocks,
                        )
                        transitions.append((prob, ns, 0.0, False))
                return transitions

            ns = self.encode(
                row,
                col,
                carrying,
                new_pallet_tuple,
                self.num_shelves,
                0,
                shelf_stocks,
            )
            return [(1.0, ns, 0.0, False)]

        # Dispatch actions: select pallet p for delivery
        if self.DISPATCH_OFFSET <= action < self.ACTION_RESTOCK:
            p_idx = action - self.DISPATCH_OFFSET
            if carrying != -1 or (row, col) != self.dock_pos:
                return [(1.0, state, self.pallet_violation_penalty, False)]
            ns = self.encode(
                row,
                col,
                p_idx,
                pallet_idxs,
                current_box,
                boxes_remaining,
                shelf_stocks,
            )
            return [(1.0, ns, 0.0, False)]

        # Restock action: place one matching box onto current shelf
        if action == self.ACTION_RESTOCK:
            if carrying == -1 or (row, col) not in self.shelf_locations:
                return [(1.0, state, self.stocking_penalty, False)]

            s_idx = self.shelf_locations.index((row, col))
            counts = list(self.pallet_configs[pallet_idxs[carrying]])
            if counts[s_idx] <= 0 or shelf_stocks[s_idx] >= self.shelf_capacities[s_idx]:
                return [(1.0, state, self.stocking_penalty, False)]

            counts[s_idx] -= 1
            new_pallet_idxs = list(pallet_idxs)
            new_pallet_idxs[carrying] = self.pallet_config_to_idx[tuple(counts)]
            new_shelves = list(shelf_stocks)
            new_shelves[s_idx] += 1

            # Check if all boxes in the episode have been delivered
            all_pallets_empty = all(
                sum(self.pallet_configs[idx]) == 0 for idx in new_pallet_idxs
            )
            terminated = (
                current_box == self.num_shelves
                and boxes_remaining == 0
                and all_pallets_empty
            )
            reward = self.restock_reward + (self.completion_bonus if terminated else 0.0)
            ns = self.encode(
                row,
                col,
                carrying,
                tuple(new_pallet_idxs),
                current_box,
                boxes_remaining,
                tuple(new_shelves),
            )
            return [(1.0, ns, reward, terminated)]

        # Dock action: return carried pallet at staging dock
        if action == self.ACTION_DOCK:
            if carrying == -1 or (row, col) != self.dock_pos:
                return [(1.0, state, self.pallet_violation_penalty, False)]
            ns = self.encode(
                row,
                col,
                -1,
                pallet_idxs,
                current_box,
                boxes_remaining,
                shelf_stocks,
            )
            return [(1.0, ns, 0.0, False)]

        # Lookup action: query delivery location (penalized in warehouse/store)
        if action == self.ACTION_LOOKUP:
            penalty = (
                self.lookup_penalty_warehouse
                if row >= 1
                else self.lookup_penalty_staging
            )
            return [(1.0, state, penalty, False)]

        raise ValueError(f"Invalid action {action}")

    def _build_transition_model(self) -> None:
        """Build ``self.P`` over all states reachable from initial states."""
        visited: set[int] = set()
        queue: deque[int] = deque()
        for _, s0 in self.initial_states:
            if s0 not in visited:
                visited.add(s0)
                queue.append(s0)

        while queue:
            s = queue.popleft()
            self.P[s] = {}
            for a in range(self.num_actions):
                transitions = self._compute_transitions(s, a)
                self.P[s][a] = transitions
                for _, ns, _, terminated in transitions:
                    if not terminated and ns not in visited:
                        visited.add(ns)
                        queue.append(ns)

    def action_mask(self, state: int) -> np.ndarray:
        """Compute a binary mask of valid/meaningful actions for ``state``."""
        mask = np.zeros(self.num_actions, dtype=np.int8)
        (
            row,
            col,
            carrying,
            pallet_idxs,
            current_box,
            _,
            shelf_stocks,
        ) = self.decode(state)

        if carrying == -1:
            if current_box < self.num_shelves:
                for p in range(self.num_pallets):
                    if sum(self.pallet_configs[pallet_idxs[p]]) < self.pallet_capacity:
                        mask[self.ALLOCATE_OFFSET + p] = 1
            for p in range(self.num_pallets):
                if sum(self.pallet_configs[pallet_idxs[p]]) > 0:
                    mask[self.DISPATCH_OFFSET + p] = 1
        else:
            if self._move_cell(row, col, 1, 0) != (row, col):
                mask[self.ACTION_SOUTH] = 1
            if self._move_cell(row, col, -1, 0) != (row, col):
                mask[self.ACTION_NORTH] = 1
            if self._move_cell(row, col, 0, 1) != (row, col):
                mask[self.ACTION_EAST] = 1
            if self._move_cell(row, col, 0, -1) != (row, col):
                mask[self.ACTION_WEST] = 1
            if (row, col) in self.shelf_locations:
                s_idx = self.shelf_locations.index((row, col))
                counts = self.pallet_configs[pallet_idxs[carrying]]
                if counts[s_idx] > 0 and shelf_stocks[s_idx] < self.shelf_capacities[s_idx]:
                    mask[self.ACTION_RESTOCK] = 1
            if (row, col) == self.dock_pos:
                mask[self.ACTION_DOCK] = 1

        mask[self.ACTION_LOOKUP] = 1
        return mask

    def _build_info(self, state: int, prob: float = 1.0) -> dict[str, Any]:
        row, col, carrying, pallet_idxs, current_box, boxes_rem, shelf_stocks = (
            self.decode(state)
        )
        return {
            "prob": prob,
            "action_mask": self.action_mask(state),
            "position": (row, col),
            "carrying_pallet": carrying,
            "pallet_contents": [self.pallet_configs[idx] for idx in pallet_idxs],
            "current_box": None if current_box >= self.num_shelves else current_box,
            "boxes_remaining": boxes_rem,
            "shelf_stocks": shelf_stocks,
            "metrics": dict(self.episode_metrics),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[int, dict[str, Any]]:
        super().reset(seed=seed)
        probs = [p for p, _ in self.initial_states]
        idx = categorical_sample(probs, self.np_random)
        self.s = self.initial_states[idx][1]
        self.lastaction = None
        self.step_count = 0
        self.episode_metrics = {
            "travel_steps": 0,
            "empty_pallet_steps": 0,
            "boxes_restocked": 0,
            "stocking_violations": 0,
            "pallet_violations": 0,
            "lookups_warehouse": 0,
            "lookups_staging": 0,
        }

        if self.render_mode == "human":
            self.render()
        return int(self.s), self._build_info(self.s, prob=1.0)

    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"Action {action} is not in action_space.")

        if self.s in self.P:
            transitions = self.P[self.s][action]
        else:
            transitions = self._compute_transitions(self.s, action)

        i = categorical_sample([t[0] for t in transitions], self.np_random)
        prob, next_state, reward, terminated = transitions[i]

        # Update operational metrics
        row, col, carrying, pallet_idxs, _, _, _ = self.decode(self.s)
        if action <= 3 and carrying != -1:
            self.episode_metrics["travel_steps"] += 1
            if sum(self.pallet_configs[pallet_idxs[carrying]]) == 0:
                self.episode_metrics["empty_pallet_steps"] += 1
        elif self.ALLOCATE_OFFSET <= action < self.DISPATCH_OFFSET and reward < 0:
            self.episode_metrics["pallet_violations"] += 1
        elif self.DISPATCH_OFFSET <= action < self.ACTION_RESTOCK and reward < 0:
            self.episode_metrics["pallet_violations"] += 1
        elif action == self.ACTION_RESTOCK:
            if reward > 0:
                self.episode_metrics["boxes_restocked"] += 1
            else:
                self.episode_metrics["stocking_violations"] += 1
        elif action == self.ACTION_DOCK and reward < 0:
            self.episode_metrics["pallet_violations"] += 1
        elif action == self.ACTION_LOOKUP:
            if row >= 1:
                self.episode_metrics["lookups_warehouse"] += 1
            else:
                self.episode_metrics["lookups_staging"] += 1

        self.s = next_state
        self.lastaction = action
        self.step_count += 1
        truncated = (
            self.max_steps is not None
            and self.step_count >= self.max_steps
            and not terminated
        )

        info = self._build_info(self.s, prob=prob)
        if action == self.ACTION_LOOKUP:
            if carrying != -1:
                info["lookup_result"] = self.pallet_configs[pallet_idxs[carrying]]
            else:
                info["lookup_result"] = info["current_box"]

        if self.render_mode == "human":
            self.render()

        return int(self.s), float(reward), bool(terminated), bool(truncated), info

    def action_name(self, action: int) -> str:
        """Return a human-readable name for an action index."""
        if action == self.ACTION_SOUTH:
            return "South"
        if action == self.ACTION_NORTH:
            return "North"
        if action == self.ACTION_EAST:
            return "East"
        if action == self.ACTION_WEST:
            return "West"
        if self.ALLOCATE_OFFSET <= action < self.DISPATCH_OFFSET:
            return f"Allocate_P{action - self.ALLOCATE_OFFSET}"
        if self.DISPATCH_OFFSET <= action < self.ACTION_RESTOCK:
            return f"Dispatch_P{action - self.DISPATCH_OFFSET}"
        if action == self.ACTION_RESTOCK:
            return "Restock"
        if action == self.ACTION_DOCK:
            return "Dock"
        if action == self.ACTION_LOOKUP:
            return "Lookup"
        return f"Unknown({action})"

    def render(self) -> str | None:
        if self.render_mode is None:
            return None
        text = self._render_text()
        if self.render_mode == "human":
            print(text)
            return None
        return text

    def _render_text(self) -> str:
        outfile = StringIO()
        row, col, carrying, pallet_idxs, current_box, boxes_rem, shelf_stocks = (
            self.decode(self.s)
        )
        border = "+" + "-" * (2 * self.grid_cols - 1) + "+"
        outfile.write(border + "\n")
        for r in range(self.grid_rows):
            line = ["|"]
            for c in range(self.grid_cols):
                if (r, c) == self.dock_pos:
                    ch = "D"
                elif (r, c) in self.shelf_locations:
                    s_idx = self.shelf_locations.index((r, c))
                    ch = f"S{s_idx}"[1] if self.num_shelves <= 10 else "S"
                elif (r, c) in self.obstacles:
                    ch = "#"
                else:
                    ch = "."
                if (r, c) == (row, col):
                    color = "green" if carrying != -1 else "yellow"
                    ch = utils.colorize(ch, color, highlight=True)
                line.append(ch)
                if c < self.grid_cols - 1:
                    line.append(" ")
            line.append("|")
            area = " [STAGING]" if r == 0 else " [STORE]"
            outfile.write("".join(line) + area + "\n")
        outfile.write(border + "\n")
        pallets_str = ", ".join(
            f"P{i}:{self.pallet_configs[idx]}" for i, idx in enumerate(pallet_idxs)
        )
        box_str = str(current_box) if current_box < self.num_shelves else "None"
        outfile.write(
            f"Carrying: {carrying if carrying != -1 else 'None'} | "
            f"Pallets: [{pallets_str}] | NextBox: {box_str} (+{boxes_rem}) | "
            f"Shelves: {shelf_stocks}/{self.shelf_capacities}\n"
        )
        if self.lastaction is not None:
            outfile.write(f"Last action: {self.action_name(self.lastaction)}\n")
        with closing(outfile):
            return outfile.getvalue()
