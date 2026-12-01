# src/blender/warehouse_env.py
from dataclasses import dataclass
from typing import List, Tuple, Optional
import cv2
import numpy as np


@dataclass
class WarehouseSpec:
    room_id: str
    width: float        # X size (m)
    depth: float        # Y size (m)
    height: float       # Z size (m) — wall height (no ceiling rendered)
    corridor_mode: bool = False
    aisle_width: float = 2.4


WAREHOUSE_PRESETS = [
    WarehouseSpec("wh1_bay", 8.0, 10.0, 4.0, corridor_mode=False),
    WarehouseSpec("wh2_aisle", 4.5, 16.0, 3.8, corridor_mode=True, aisle_width=2.2),
    WarehouseSpec("wh3_hall", 12.0, 14.0, 4.5, corridor_mode=False),
]


class WarehouseRenderer:
    """
    Projects a textured 3D warehouse floor + 4 walls (no ceiling) into the camera view
    using ray-plane intersection, with back-to-front painter rendering and depth occlusion.
    """

    def __init__(self, spec: WarehouseSpec, seed: int = 42, tex_res: int = 512):
        self.spec = spec
        self.rng = np.random.default_rng(seed)
        self.floor_tex = self._make_concrete_floor(tex_res)
        self.wall_tex = self._make_warehouse_wall(tex_res)

    def _make_concrete_floor(self, res: int) -> np.ndarray:
        """Concrete slabs with expansion joints, subtle aggregate noise, and yellow safety lane stripes."""
        grid_y, grid_x = np.mgrid[0:res, 0:res].astype(np.float32)
        base = np.full((res, res, 3), 125.0, dtype=np.float32)

        # Fine aggregate + blotches
        fine = self.rng.normal(0.0, 7.0, size=(res, res, 1)).astype(np.float32)
        coarse = cv2.GaussianBlur(
            self.rng.normal(0.0, 16.0, size=(res // 8, res // 8, 1)).astype(np.float32),
            (0, 0),
            sigmaX=3.0,
        )
        coarse = cv2.resize(coarse, (res, res), interpolation=cv2.INTER_LINEAR)[..., None]
        tex = base + fine + coarse

        # Slab seams every 128 px
        seam_step = res // 4
        for k in range(0, res, seam_step):
            tex[k : max(k + 2, 2), :, :] *= 0.65
            tex[:, k : max(k + 2, 2), :] *= 0.65

        # Industrial yellow safety stripe near border (BGR: yellow is ~[30, 195, 225])
        stripe_in = int(res * 0.08)
        stripe_w = max(4, int(res * 0.025))
        yellow = np.array([30.0, 195.0, 225.0], dtype=np.float32)
        for offset in (stripe_in, res - stripe_in - stripe_w):
            tex[offset : offset + stripe_w, :, :] = yellow
            tex[:, offset : offset + stripe_w, :] = yellow

        return np.clip(tex, 0, 255).astype(np.uint8)

    def _make_warehouse_wall(self, res: int) -> np.ndarray:
        """Corrugated/panel warehouse wall with lower industrial dado band and concrete grain."""
        grid_y, grid_x = np.mgrid[0:res, 0:res].astype(np.float32)
        rib = 10.0 * np.sin(2.0 * np.pi * grid_x / 32.0)[..., None]
        grain = self.rng.normal(0.0, 6.0, size=(res, res, 1)).astype(np.float32)

        # Upper wall: cool light grey/off-white panel; lower dado (bottom 28%): darker slate/concrete
        upper = np.array([175.0, 178.0, 182.0], dtype=np.float32)
        lower = np.array([95.0, 102.0, 110.0], dtype=np.float32)
        dado_y = int(res * 0.72)

        tex = np.empty((res, res, 3), dtype=np.float32)
        tex[:dado_y, :, :] = upper
        tex[dado_y:, :, :] = lower
        tex += rib + grain

        # Horizontal dado trim line + vertical panel seams
        tex[dado_y - 2 : dado_y + 2, :, :] = np.array([55.0, 155.0, 190.0], dtype=np.float32)
        for x0 in range(0, res, res // 4):
            tex[:, x0 : min(x0 + 2, res), :] *= 0.7

        return np.clip(tex, 0, 255).astype(np.uint8)

    def render_frame(
        self,
        R_w_c: np.ndarray,
        t_w_c: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        width: int,
        height: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns:
          - img: (H, W, 3) uint8 BGR warehouse view (floor + 4 walls, no ceiling)
          - depth: (H, W) float32 camera-space Z depth (np.inf where no surface hit, e.g., open sky above walls)
        """
        u, v = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        )
        # Camera rays in camera frame (+X right, +Y down, +Z forward)
        dirs_cam = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
        dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)

        # World rays: p(s) = origin + s * dirs_world
        origin = t_w_c.astype(np.float32)
        dirs_w = (dirs_cam.reshape(-1, 3) @ R_w_c.T).reshape(height, width, 3)

        img = np.zeros((height, width, 3), dtype=np.uint8)
        depth = np.full((height, width), np.inf, dtype=np.float32)

        # Candidate planes: (name, point_on_plane, normal_world, tile_scale_m, tex)
        W, D, H = self.spec.width, self.spec.depth, self.spec.height
        planes = [
            ("floor", np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 4.0, self.floor_tex),
            ("wall_south", np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), 4.0, self.wall_tex),
            ("wall_north", np.array([0.0, D, 0.0]), np.array([0.0, -1.0, 0.0]), 4.0, self.wall_tex),
            ("wall_west", np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), 4.0, self.wall_tex),
            ("wall_east", np.array([W, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]), 4.0, self.wall_tex),
        ]

        # Compute hit distances and world coordinates for each plane
        hits = []
        for name, p0, n, tile_m, tex in planes:
            denom = np.tensordot(dirs_w, n, axes=([-1], [0]))  # (H, W)
            # Only front-facing surfaces (ray moving opposite to outward normal => denom < -1e-5)
            front = denom < -1e-5
            if not np.any(front):
                continue

            s = np.full((height, width), np.inf, dtype=np.float32)
            dist_to_plane = float(np.dot(p0.astype(np.float32) - origin, n.astype(np.float32)))
            s_cand = dist_to_plane / np.where(front, denom, -1.0)
            valid = front & (s_cand > 0.05)
            s[valid] = s_cand[valid]

            pts = origin[None, None, :] + s[..., None] * dirs_w
            eps = 1e-3
            if name == "floor":
                in_bounds = valid & (pts[..., 0] >= -eps) & (pts[..., 0] <= W + eps) & (pts[..., 1] >= -eps) & (pts[..., 1] <= D + eps)
                u_tex = (pts[..., 0] / tile_m) % 1.0
                v_tex = (pts[..., 1] / tile_m) % 1.0
            elif name in ("wall_south", "wall_north"):
                in_bounds = valid & (pts[..., 0] >= -eps) & (pts[..., 0] <= W + eps) & (pts[..., 2] >= -eps) & (pts[..., 2] <= H + eps)
                u_tex = (pts[..., 0] / tile_m) % 1.0
                v_tex = 1.0 - np.clip(pts[..., 2] / H, 0.0, 1.0)
            else:  # wall_west, wall_east
                in_bounds = valid & (pts[..., 1] >= -eps) & (pts[..., 1] <= D + eps) & (pts[..., 2] >= -eps) & (pts[..., 2] <= H + eps)
                u_tex = (pts[..., 1] / tile_m) % 1.0
                v_tex = 1.0 - np.clip(pts[..., 2] / H, 0.0, 1.0)

            s_masked = np.where(in_bounds, s, np.inf)
            hits.append((name, s_masked, in_bounds, u_tex, v_tex, tex))

        # Painter's order: farthest hit first so closer surfaces overwrite cleanly
        stack_s = np.stack([h[1] for h in hits], axis=0)  # (P, H, W)
        order = np.argsort(np.nan_to_num(stack_s, nan=np.inf, posinf=np.inf), axis=0)[::-1]  # farthest first

        th, tw = self.floor_tex.shape[:2]
        for p_idx, (_, s_masked, in_bounds, u_tex, v_tex, tex) in enumerate(hits):
            mask = in_bounds & (order[p_idx] == p_idx)
            if not np.any(mask):
                continue
            px = np.clip((u_tex[mask] * (tw - 1)).astype(np.int32), 0, tw - 1)
            py = np.clip((v_tex[mask] * (th - 1)).astype(np.int32), 0, th - 1)
            img[mask] = tex[py, px]

            # Camera-frame Z depth for occlusion testing against markers
            pts_hit = origin[None, None, :] + s_masked[..., None] * dirs_w
            pts_cam = (pts_hit[mask] - origin[None, :]) @ R_w_c
            depth[mask] = pts_cam[:, 2]

        # Subtle open-air sky gradient above top of walls where depth is still inf
        sky_mask = ~np.isfinite(depth)
        if np.any(sky_mask):
            grad = np.clip(v[sky_mask] / max(height - 1, 1), 0.0, 1.0)[:, None]
            sky_col = (1.0 - grad) * np.array([210.0, 195.0, 180.0]) + grad * np.array([150.0, 145.0, 140.0])
            img[sky_mask] = np.clip(sky_col, 0, 255).astype(np.uint8)

        return img, depth
