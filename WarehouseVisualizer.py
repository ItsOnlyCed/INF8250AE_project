"""2D Pygame visualizer for WarehouseRestockEnv.

Keeps rendering logic separate from ``rl_env.py`` so the environment remains
lightweight during training while providing a live visual window (or RGB frames)
for testing and debugging.

Visual features:
    - Concrete staging floor with yellow/black safety boundary and loading bays.
    - Warehouse store floor with dashed yellow aisle markings and shelving racks.
    - Cached top-down PNG sprites from ``images/`` (forklift in 4 orientations,
      wooden pallets, cardboard crates, and safety-cone obstacles), with automatic
      fallback to vector shapes if an image is missing.
    - Color-coded shelf badges (S0, S1, ...) on crates and shelves so box
      destinations are visible at a glance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pygame

from WarehouseRestock import WarehouseRestockEnv


_IMAGES_DIR = Path(__file__).resolve().parent / "images"

# Color palette
_BG_COLOR = (22, 25, 33)
_STAGING_FLOOR = (206, 214, 224)
_STORE_FLOOR = (228, 233, 240)
_FLOOR_SEAM = (203, 211, 222)
_AISLE_YELLOW = (234, 179, 8)
_HAZARD_DARK = (30, 41, 59)
_DOCK_BG = (186, 209, 240)
_DOCK_BORDER = (37, 99, 235)
_HUD_BG = (30, 34, 44)
_TEXT_LIGHT = (241, 245, 249)
_TEXT_MUTED = (100, 116, 139)
_TEXT_DARK = (15, 23, 42)
_WHITE = (255, 255, 255)

# Distinct color per shelf index (boxes inherit their target shelf's color)
_SHELF_PALETTE = [
    (59, 130, 246),   # S0: Blue
    (168, 85, 247),   # S1: Purple
    (20, 184, 166),   # S2: Teal
    (239, 68, 68),    # S3: Red
    (236, 72, 153),   # S4: Pink
    (132, 204, 22),   # S5: Lime
]


def _shelf_color(shelf_idx: int) -> tuple[int, int, int]:
    return _SHELF_PALETTE[shelf_idx % len(_SHELF_PALETTE)]


def _scale_aspect(surface: pygame.Surface, max_w: int, max_h: int) -> pygame.Surface:
    """Scale ``surface`` proportionally to fit inside ``(max_w, max_h)``."""
    w, h = surface.get_size()
    if w == 0 or h == 0:
        return surface
    scale = min(max_w / w, max_h / h)
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return pygame.transform.smoothscale(surface, new_size)


class WarehouseVisualizer:
    """Pygame-based 2D renderer for :class:`WarehouseRestockEnv`."""

    def __init__(
        self,
        cell_size: int = 76,
        hud_height: int = 128,
        margin: int = 20,
        fps: int = 4,
        title: str = "Warehouse Shelf Restocking",
    ) -> None:
        self.cell_size = int(cell_size)
        self.hud_height = int(hud_height)
        self.margin = int(margin)
        self.fps = int(fps)
        self.title = title

        self._screen: pygame.Surface | None = None
        self._clock: pygame.time.Clock | None = None
        self._font: pygame.font.Font | None = None
        self._font_small: pygame.font.Font | None = None
        self._font_tiny: pygame.font.Font | None = None
        self._font_bold: pygame.font.Font | None = None
        self._window_size: tuple[int, int] | None = None
        self._agent_orientation: int = 0  # 0: South, 1: North, 2: East, 3: West

        # Cached sprite surfaces (loaded once)
        self._sprites_loaded: bool = False
        self._forklift_imgs: list[pygame.Surface] | None = None
        self._pallet_raw: pygame.Surface | None = None
        self._crate_raw: pygame.Surface | None = None
        self._cone_img: pygame.Surface | None = None
        self._worker_img: pygame.Surface | None = None

    def _compute_window_size(self, env: WarehouseRestockEnv) -> tuple[int, int]:
        left_gutter = 76
        grid_w = env.grid_cols * self.cell_size + left_gutter + self.margin
        grid_h = env.grid_rows * self.cell_size + 2 * self.margin
        width = max(660, grid_w)
        height = grid_h + self.hud_height
        return width, height

    def _ensure_fonts(self) -> None:
        if not pygame.font.get_init():
            pygame.font.init()
        if self._font is None:
            self._font = pygame.font.SysFont("sans", 15)
            self._font_small = pygame.font.SysFont("sans", 13)
            self._font_tiny = pygame.font.SysFont("sans", 11, bold=True)
            self._font_bold = pygame.font.SysFont("sans", 16, bold=True)

    def _ensure_sprites(self) -> None:
        if self._sprites_loaded:
            return
        self._sprites_loaded = True

        def load_png(filename: str) -> pygame.Surface | None:
            path = _IMAGES_DIR / filename
            if not path.exists():
                return None
            img = pygame.image.load(str(path))
            if self._screen is not None:
                return img.convert_alpha()
            return img

        forklift_north = load_png("forklift.png")
        if forklift_north is not None:
            max_dim = int(self.cell_size * 0.72)
            north = _scale_aspect(forklift_north, max_dim, max_dim)
            # 0: South, 1: North, 2: East, 3: West
            self._forklift_imgs = [
                pygame.transform.rotate(north, 180),
                north,
                pygame.transform.rotate(north, -90),
                pygame.transform.rotate(north, 90),
            ]

        self._pallet_raw = load_png("pallet.png")
        self._crate_raw = load_png("crate.png")
        cone = load_png("obstacle_cone.png")
        if cone is not None:
            cone_dim = int(self.cell_size * 0.54)
            self._cone_img = _scale_aspect(cone, cone_dim, cone_dim)
        worker = load_png("worker.png")
        if worker is not None:
            worker_dim = int(self.cell_size * 0.68)
            self._worker_img = _scale_aspect(worker, worker_dim, worker_dim)

    def _ensure_display(self, env: WarehouseRestockEnv) -> None:
        if not pygame.get_init():
            pygame.init()
        self._ensure_fonts()
        size = self._compute_window_size(env)
        if self._screen is None or self._window_size != size:
            self._screen = pygame.display.set_mode(size)
            pygame.display.set_caption(self.title)
            self._window_size = size
            self._sprites_loaded = False
        if self._clock is None:
            self._clock = pygame.time.Clock()
        self._ensure_sprites()

    def _draw_box_icon(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        shelf_idx: int | None,
        highlight: bool = False,
    ) -> None:
        """Draw a crate sprite with a color-coded destination badge."""
        assert self._font_tiny is not None
        if self._crate_raw is not None:
            crate_img = pygame.transform.smoothscale(self._crate_raw, rect.size)
            surface.blit(crate_img, rect.topleft)
        else:
            fill = (180, 140, 95) if shelf_idx is not None else (148, 163, 184)
            pygame.draw.rect(surface, fill, rect, border_radius=3)

        if shelf_idx is None:
            pygame.draw.rect(surface, _TEXT_DARK, rect, width=1, border_radius=3)
            txt = self._font_tiny.render("?", True, _WHITE)
            surface.blit(txt, txt.get_rect(center=rect.center))
            return

        color = _shelf_color(shelf_idx)
        border = _WHITE if highlight else color
        pygame.draw.rect(surface, border, rect, width=2, border_radius=3)

        # Colored corner/center label pill so destination shelf is unmistakable
        badge_h = min(13, max(10, rect.height // 2))
        badge_rect = pygame.Rect(
            rect.left + 2, rect.bottom - badge_h - 1, rect.width - 4, badge_h
        )
        pygame.draw.rect(surface, color, badge_rect, border_radius=2)
        txt = self._font_tiny.render(f"S{shelf_idx}", True, _WHITE)
        surface.blit(txt, txt.get_rect(center=badge_rect.center))

    def _draw_pallet_with_boxes(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        pallet_idx: int,
        counts: tuple[int, ...],
        dispatched: bool = False,
    ) -> None:
        """Draw a wooden pallet sprite with its allocated boxes on top."""
        assert self._font_tiny is not None
        if dispatched:
            pygame.draw.rect(surface, (148, 163, 184), rect, width=2, border_radius=6)
            lbl = self._font_tiny.render(f"P{pallet_idx} OUT", True, _TEXT_DARK)
            surface.blit(lbl, lbl.get_rect(center=rect.center))
            return

        if self._pallet_raw is not None:
            pallet_img = pygame.transform.smoothscale(self._pallet_raw, rect.size)
            surface.blit(pallet_img, rect.topleft)
        else:
            pygame.draw.rect(surface, (180, 130, 78), rect, border_radius=4)
            pygame.draw.rect(surface, (128, 86, 44), rect, width=1, border_radius=4)

        # Small P0/P1 tag at bottom edge of pallet
        tag_rect = pygame.Rect(rect.left + 2, rect.bottom - 13, 22, 12)
        pygame.draw.rect(surface, _HAZARD_DARK, tag_rect, border_radius=2)
        p_lbl = self._font_tiny.render(f"P{pallet_idx}", True, _WHITE)
        surface.blit(p_lbl, p_lbl.get_rect(center=tag_rect.center))

        # Expand individual boxes from counts tuple
        boxes: list[int] = []
        for s_idx, cnt in enumerate(counts):
            boxes.extend([s_idx] * cnt)

        if not boxes:
            return

        cols = min(len(boxes), 2)
        box_w = min(24, (rect.width - 8) // max(1, cols))
        box_h = min(22, (rect.height - 14))
        total_w = cols * box_w + (cols - 1) * 3
        start_x = rect.centerx - total_w // 2
        for i, s_idx in enumerate(boxes):
            col = i % cols
            row = i // cols
            bx = start_x + col * (box_w + 3)
            by = rect.top + 4 + row * (box_h + 2)
            if by + box_h > rect.bottom - 10:
                break
            self._draw_box_icon(surface, pygame.Rect(bx, by, box_w, box_h), s_idx)

    def _draw_dock_cell(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        current_box: int,
        boxes_remaining: int,
        num_shelves: int,
    ) -> None:
        """Draw the docking station with current incoming box and remaining queue."""
        assert self._font_tiny is not None
        inner = rect.inflate(-8, -8)
        pygame.draw.rect(surface, _DOCK_BG, inner, border_radius=8)
        pygame.draw.rect(surface, _DOCK_BORDER, inner, width=2, border_radius=8)

        dock_lbl = self._font_tiny.render("DOCK", True, _DOCK_BORDER)
        surface.blit(dock_lbl, (inner.left + 6, inner.top + 4))

        if boxes_remaining > 0:
            rem_lbl = self._font_tiny.render(f"+{boxes_remaining}", True, _TEXT_DARK)
            surface.blit(rem_lbl, rem_lbl.get_rect(right=inner.right - 6, top=inner.top + 4))

        if current_box < num_shelves:
            cur_rect = pygame.Rect(inner.left + 6, inner.top + 21, 26, 24)
            self._draw_box_icon(surface, cur_rect, current_box, highlight=True)
            next_lbl = self._font_tiny.render("NEXT", True, _DOCK_BORDER)
            surface.blit(next_lbl, (cur_rect.left, cur_rect.bottom + 2))
        else:
            done_lbl = self._font_tiny.render("NO BOX", True, _TEXT_MUTED)
            surface.blit(done_lbl, (inner.left + 6, inner.top + 28))

        if boxes_remaining > 0:
            shown = min(boxes_remaining, 4)
            q_size = 14
            for i in range(shown):
                qx = inner.right - 20 - (i % 2) * (q_size + 2)
                qy = inner.top + 21 + (i // 2) * (q_size + 2)
                self._draw_box_icon(surface, pygame.Rect(qx, qy, q_size, q_size), None)

    def _draw_shelf_cell(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        s_idx: int,
        stock: int,
        cap: int,
        is_target: bool,
    ) -> None:
        """Draw a warehouse shelving rack with color header and crate slots."""
        assert self._font_tiny is not None
        inner = rect.inflate(-10, -10)
        color = _shelf_color(s_idx)

        if is_target:
            pygame.draw.rect(surface, color, rect.inflate(-4, -4), width=3, border_radius=8)

        # Steel rack frame
        pygame.draw.rect(surface, (248, 250, 252), inner, border_radius=7)
        pygame.draw.rect(surface, color, inner, width=2, border_radius=7)

        header_h = 20
        header_rect = pygame.Rect(inner.left, inner.top, inner.width, header_h)
        pygame.draw.rect(
            surface,
            color,
            header_rect,
            border_top_left_radius=6,
            border_top_right_radius=6,
        )
        lbl = self._font_tiny.render(f"S{s_idx}  {stock}/{cap}", True, _WHITE)
        surface.blit(lbl, lbl.get_rect(center=header_rect.center))

        cols = min(max(cap, 1), 3)
        rows = (cap + cols - 1) // cols
        slot_area = pygame.Rect(
            inner.left + 6,
            header_rect.bottom + 5,
            inner.width - 12,
            inner.height - header_h - 10,
        )
        slot_w = min(24, (slot_area.width - 3 * (cols - 1)) // max(1, cols))
        slot_h = min(24, (slot_area.height - 3 * (rows - 1)) // max(1, rows))
        total_w = cols * slot_w + (cols - 1) * 3
        start_x = slot_area.centerx - total_w // 2
        for i in range(cap):
            c = i % cols
            r = i // cols
            sr = pygame.Rect(
                start_x + c * (slot_w + 3),
                slot_area.top + r * (slot_h + 3),
                slot_w,
                slot_h,
            )
            if i < stock:
                self._draw_box_icon(surface, sr, s_idx)
            else:
                pygame.draw.rect(surface, _FLOOR_SEAM, sr, width=1, border_radius=3)

    def _draw_empty_shelf_bay(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
    ) -> None:
        """Draw a non-target empty shelf unit on the outer edge of an aisle."""
        inner = rect.inflate(-10, -10)
        pygame.draw.rect(surface, (241, 245, 249), inner, border_radius=6)
        pygame.draw.rect(surface, (148, 163, 184), inner, width=2, border_radius=6)
        for frac in (0.35, 0.68):
            y = int(inner.top + inner.height * frac)
            pygame.draw.line(
                surface, (203, 213, 225), (inner.left + 4, y), (inner.right - 4, y), 2
            )

    def _draw_wall_edges(
        self,
        surface: pygame.Surface,
        env: WarehouseRestockEnv,
        offset_x: int,
        offset_y: int,
    ) -> None:
        """Draw bold taxi-style solid lines for outer store walls and ``env.wall_edges``."""
        wall_color = (45, 55, 72)
        thickness = 6

        # Outer store perimeter (rows 1 .. grid_rows - 1)
        store_top = offset_y + self.cell_size
        store_bottom = offset_y + env.grid_rows * self.cell_size
        left_x = offset_x
        right_x = offset_x + env.grid_cols * self.cell_size
        pygame.draw.line(surface, wall_color, (left_x, store_top), (left_x, store_bottom), thickness)
        pygame.draw.line(surface, wall_color, (right_x, store_top), (right_x, store_bottom), thickness)
        pygame.draw.line(surface, wall_color, (left_x, store_bottom), (right_x, store_bottom), thickness)

        # Internal aisle wall edges between adjacent cells
        for (r1, c1), (r2, c2) in env.wall_edges:
            if r1 == r2:  # Vertical wall between (r, c1) and (r, c2)
                c_right = max(c1, c2)
                wx = offset_x + c_right * self.cell_size
                wy1 = offset_y + r1 * self.cell_size
                wy2 = wy1 + self.cell_size
                pygame.draw.line(surface, wall_color, (wx, wy1), (wx, wy2), thickness)
            elif c1 == c2:  # Horizontal wall between (r1, c) and (r2, c)
                r_bottom = max(r1, r2)
                wy = offset_y + r_bottom * self.cell_size
                wx1 = offset_x + c1 * self.cell_size
                wx2 = wx1 + self.cell_size
                pygame.draw.line(surface, wall_color, (wx1, wy), (wx2, wy), thickness)

    def _draw_aisle_markings(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
    ) -> None:
        """Draw subtle dashed yellow warehouse aisle lane markings on walkable cells."""
        cx, cy = rect.center
        # Short dashed yellow center cross/lane tick
        pygame.draw.line(surface, _AISLE_YELLOW, (cx - 10, cy), (cx + 10, cy), 2)
        pygame.draw.line(surface, _AISLE_YELLOW, (cx, cy - 10), (cx, cy + 10), 2)

    def _draw_staging_divider(
        self,
        surface: pygame.Surface,
        x_start: int,
        y: int,
        width: int,
    ) -> None:
        """Draw a yellow/dark-slate hazard safety line between Staging and Store."""
        stripe_w = 14
        x = x_start
        toggle = True
        while x < x_start + width:
            seg = min(stripe_w, x_start + width - x)
            color = _AISLE_YELLOW if toggle else _HAZARD_DARK
            pygame.draw.rect(surface, color, (x, y - 2, seg, 4))
            x += seg
            toggle = not toggle

    def _draw_agent(
        self,
        surface: pygame.Surface,
        cell_rect: pygame.Rect,
        carrying: int,
        pallet_counts: tuple[int, ...] | None,
        orientation: int,
    ) -> None:
        """Draw the directional forklift sprite (with carried pallet on its forks)."""
        cx, cy = cell_rect.center
        dirs = {0: (0, 1), 1: (0, -1), 2: (1, 0), 3: (-1, 0)}
        dx, dy = dirs.get(orientation, (0, 1))

        if self._forklift_imgs is not None:
            img = self._forklift_imgs[orientation]
            img_rect = img.get_rect(center=(cx - dx * 4, cy - dy * 4))
            surface.blit(img, img_rect.topleft)
        else:
            body_color = (16, 185, 129) if carrying != -1 else (245, 158, 11)
            body_rect = pygame.Rect(0, 0, 34, 34)
            body_rect.center = (cx, cy)
            pygame.draw.rect(surface, body_color, body_rect, border_radius=7)
            pygame.draw.rect(surface, _WHITE, body_rect, width=2, border_radius=7)

        # Carried pallet & boxes positioned over the forks in front of the forklift
        if carrying != -1 and pallet_counts is not None:
            pallet_rect = pygame.Rect(0, 0, 42, 34)
            pallet_rect.center = (
                cx + dx * int(self.cell_size * 0.22),
                cy + dy * int(self.cell_size * 0.22),
            )
            self._draw_pallet_with_boxes(
                surface, pallet_rect, carrying, pallet_counts, dispatched=False
            )

    def _draw_scene(
        self,
        surface: pygame.Surface,
        env: WarehouseRestockEnv,
        total_reward: float | None = None,
    ) -> None:
        assert self._font is not None
        assert self._font_small is not None
        assert self._font_tiny is not None

        self._ensure_sprites()

        width, height = surface.get_size()
        surface.fill(_BG_COLOR)

        left_gutter = 76
        grid_pixel_w = env.grid_cols * self.cell_size
        offset_x = left_gutter + max(0, (width - left_gutter - self.margin - grid_pixel_w) // 2)
        offset_y = self.margin

        (
            agent_row,
            agent_col,
            carrying,
            pallet_idxs,
            current_box,
            boxes_remaining,
            shelf_stocks,
        ) = env.decode(env.s)

        if env.lastaction in (0, 1, 2, 3):
            self._agent_orientation = env.lastaction

        carried_counts = (
            env.pallet_configs[pallet_idxs[carrying]] if carrying != -1 else None
        )
        dyn_cell = env.dynamic_obstacle_pos(env.s)

        wall_touching = {cell for edge in env.wall_edges for cell in edge}

        # Draw warehouse floor cells
        for r in range(env.grid_rows):
            for c in range(env.grid_cols):
                x = offset_x + c * self.cell_size
                y = offset_y + r * self.cell_size
                rect = pygame.Rect(x, y, self.cell_size, self.cell_size)

                bg = _STAGING_FLOOR if r == 0 else _STORE_FLOOR
                pygame.draw.rect(surface, bg, rect)
                pygame.draw.rect(surface, _FLOOR_SEAM, rect, width=1)

                pos = (r, c)
                if pos == env.dock_pos:
                    self._draw_dock_cell(
                        surface, rect, current_box, boxes_remaining, env.num_shelves
                    )

                elif r == 0 and 1 <= c <= env.num_pallets:
                    p_idx = c - 1
                    bay_rect = rect.inflate(-20, -28)
                    bay_rect.bottom = rect.bottom - 10
                    self._draw_pallet_with_boxes(
                        surface,
                        bay_rect,
                        p_idx,
                        env.pallet_configs[pallet_idxs[p_idx]],
                        dispatched=(carrying == p_idx),
                    )
                    bay_lbl = self._font_tiny.render(f"BAY {p_idx}", True, _TEXT_MUTED)
                    surface.blit(bay_lbl, (rect.left + 6, rect.top + 4))

                elif pos in env.obstacles:
                    if self._cone_img is not None:
                        cone_rect = self._cone_img.get_rect(center=rect.center)
                        surface.blit(self._cone_img, cone_rect.topleft)
                    else:
                        obs_rect = rect.inflate(-16, -16)
                        pygame.draw.rect(surface, _HAZARD_DARK, obs_rect, border_radius=6)
                        pygame.draw.line(
                            surface, _AISLE_YELLOW, obs_rect.topleft, obs_rect.bottomright, 3
                        )

                elif dyn_cell is not None and pos == dyn_cell:
                    if self._worker_img is not None:
                        w_rect = self._worker_img.get_rect(center=rect.center)
                        surface.blit(self._worker_img, w_rect.topleft)
                    else:
                        cx, cy = rect.center
                        r_cust = max(16, int(self.cell_size * 0.28))
                        pygame.draw.circle(surface, (225, 29, 72), (cx, cy), r_cust)
                        pygame.draw.circle(surface, _WHITE, (cx, cy), r_cust, width=2)
                        cust_lbl = self._font_tiny.render("CUST", True, _WHITE)
                        surface.blit(cust_lbl, cust_lbl.get_rect(center=(cx, cy)))

                elif pos in env.shelf_locations:
                    s_idx = env.shelf_locations.index(pos)
                    is_target = carried_counts is not None and carried_counts[s_idx] > 0
                    self._draw_shelf_cell(
                        surface,
                        rect,
                        s_idx,
                        shelf_stocks[s_idx],
                        env.shelf_capacities[s_idx],
                        is_target=is_target,
                    )

                elif pos in env.rack_cells:
                    self._draw_empty_shelf_bay(surface, rect)

                elif r >= 1:
                    self._draw_aisle_markings(surface, rect)

        # Bold taxi-style wall lines delimiting aisles and store perimeter
        self._draw_wall_edges(surface, env, offset_x, offset_y)

        # Hazard safety stripe separating Staging (row 0) from Store (row 1+)
        self._draw_staging_divider(
            surface, offset_x, offset_y + self.cell_size, grid_pixel_w
        )

        # Staging / Store side labels in left gutter (high-contrast pills, never overlapping grid)
        gutter_cx = offset_x // 2
        staging_lbl = self._font_tiny.render("STAGING", True, (147, 197, 253))
        staging_pill = staging_lbl.get_rect(
            center=(gutter_cx, offset_y + self.cell_size // 2)
        ).inflate(12, 8)
        pygame.draw.rect(surface, (30, 41, 59), staging_pill, border_radius=5)
        pygame.draw.rect(surface, (59, 130, 246), staging_pill, width=1, border_radius=5)
        surface.blit(staging_lbl, staging_lbl.get_rect(center=staging_pill.center))

        store_lbl = self._font_tiny.render("STORE", True, (252, 211, 77))
        store_pill = store_lbl.get_rect(
            center=(gutter_cx, offset_y + self.cell_size + self.cell_size // 2)
        ).inflate(12, 8)
        pygame.draw.rect(surface, (30, 41, 59), store_pill, border_radius=5)
        pygame.draw.rect(surface, (234, 179, 8), store_pill, width=1, border_radius=5)
        surface.blit(store_lbl, store_lbl.get_rect(center=store_pill.center))

        # Draw directional forklift agent
        agent_cell = pygame.Rect(
            offset_x + agent_col * self.cell_size,
            offset_y + agent_row * self.cell_size,
            self.cell_size,
            self.cell_size,
        )
        self._draw_agent(
            surface,
            agent_cell,
            carrying,
            carried_counts,
            self._agent_orientation,
        )

        # Draw HUD panel at bottom
        hud_top = height - self.hud_height
        pygame.draw.rect(surface, _HUD_BG, (0, hud_top, width, self.hud_height))
        pygame.draw.line(surface, _FLOOR_SEAM, (0, hud_top), (width, hud_top), width=1)

        pallets_str = "  |  ".join(
            f"P{i}: {env.pallet_configs[idx]}" for i, idx in enumerate(pallet_idxs)
        )
        next_box_str = f"S{current_box}" if current_box < env.num_shelves else "None"
        last_act_str = (
            env.action_name(env.lastaction) if env.lastaction is not None else "-"
        )
        reward_str = f"{total_reward:.1f}" if total_reward is not None else "-"
        m = env.episode_metrics

        lines = [
            f"Step: {env.step_count}    Last Action: {last_act_str}    Total Reward: {reward_str}",
            f"Carrying: {'P' + str(carrying) if carrying != -1 else 'None'}    "
            f"Dock Box: {next_box_str} (+{boxes_remaining} remaining)",
            f"Pallets: {pallets_str}",
            f"Restocked: {m.get('boxes_restocked', 0)}    "
            f"Travel: {m.get('travel_steps', 0)} (empty: {m.get('empty_pallet_steps', 0)})    "
            f"Violations: {m.get('pallet_violations', 0) + m.get('stocking_violations', 0)}",
        ]
        for idx, line in enumerate(lines):
            txt = self._font.render(line, True, _TEXT_LIGHT)
            surface.blit(txt, (16, hud_top + 12 + idx * 27))

    def render(
        self,
        env: WarehouseRestockEnv,
        total_reward: float | None = None,
        fps: int | None = None,
    ) -> bool:
        """Render ``env`` to the Pygame window.

        Returns:
            ``False`` if the user closed the window (or pressed Escape),
            ``True`` otherwise.
        """
        self._ensure_display(env)
        assert self._screen is not None
        assert self._clock is not None

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                self.close()
                return False

        self._draw_scene(self._screen, env, total_reward=total_reward)
        pygame.display.flip()
        self._clock.tick(self.fps if fps is None else fps)
        return True

    def render_rgb_array(
        self,
        env: WarehouseRestockEnv,
        total_reward: float | None = None,
    ) -> np.ndarray:
        """Render ``env`` offscreen and return an ``(H, W, 3)`` uint8 array."""
        self._ensure_fonts()
        size = self._compute_window_size(env)
        surface = pygame.Surface(size)
        self._draw_scene(surface, env, total_reward=total_reward)
        frame = pygame.surfarray.array3d(surface)
        return np.transpose(frame, (1, 0, 2)).copy()

    def close(self) -> None:
        """Close the Pygame window if open."""
        if self._screen is not None:
            pygame.display.quit()
            self._screen = None
            self._window_size = None
        if pygame.get_init():
            pygame.quit()
        self._clock = None
        self._font = None
        self._font_small = None
        self._font_tiny = None
        self._font_bold = None
        self._sprites_loaded = False
        self._forklift_imgs = None
        self._pallet_raw = None
        self._crate_raw = None
        self._cone_img = None
        self._worker_img = None

    def __enter__(self) -> WarehouseVisualizer:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _random_masked_policy(_obs: int, info: dict[str, Any], rng: np.random.Generator) -> int:
    valid = np.flatnonzero(info["action_mask"])
    return int(rng.choice(valid))


def run_visual_episode(
    env: WarehouseRestockEnv,
    policy_fn: Callable[[int, dict[str, Any]], int] | None = None,
    fps: int = 4,
    max_steps: int | None = None,
    seed: int | None = None,
    hold_end_ms: int = 1200,
) -> dict[str, Any]:
    """Run one episode in ``env`` with a live 2D Pygame window."""
    rng = np.random.default_rng(seed)
    obs, info = env.reset(seed=seed)
    total_reward = 0.0
    terminated = False
    truncated = False
    steps = 0

    with WarehouseVisualizer(fps=fps) as viz:
        keep_open = viz.render(env, total_reward=total_reward)
        while keep_open and not (terminated or truncated):
            if max_steps is not None and steps >= max_steps:
                break
            if policy_fn is None:
                action = _random_masked_policy(obs, info, rng)
            else:
                action = int(policy_fn(obs, info))

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            keep_open = viz.render(env, total_reward=total_reward)

        if keep_open and hold_end_ms > 0:
            pygame.time.wait(hold_end_ms)

    return {
        "total_reward": total_reward,
        "steps": steps,
        "terminated": terminated,
        "truncated": truncated,
        "metrics": dict(env.episode_metrics),
    }


if __name__ == "__main__":
    demo_env = WarehouseRestockEnv()
    summary = run_visual_episode(demo_env, fps=4)
    print("Episode summary:", summary)
