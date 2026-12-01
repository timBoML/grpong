"""100% Torch GPU-vectorized Pong matching PongEnv physics and 64x64 RGB pixels exactly."""

import math
import random

import torch

from grpong.game.pong import DOWN, STAY, UP, PongConfig, PredictiveAI


class VecPongEnv:
    """Batched Pong simulation + 64x64 RGB renderer running entirely on GPU tensors."""

    def __init__(self, num_envs: int, device: torch.device, cfg: PongConfig | None = None, size: int = 64) -> None:
        self.cfg = cfg or PongConfig()
        self.device = device
        self.size = size
        render_dtype = torch.float32

        # Precompute exact (3, S, S) background template in [0, 1]
        bg = torch.tensor([12.0, 16.0, 28.0], device=device).view(3, 1, 1).expand(3, size, size).clone() / 255.0
        dash_h = max(2, size // 32)
        dash_w = max(2, size // 32)
        dash_col = torch.tensor([45.0, 58.0, 82.0], device=device).view(3, 1, 1) / 255.0
        x_mid = size // 2 - dash_w // 2
        for y in range(dash_h, size, dash_h * 3):
            bg[:, y : y + dash_h, x_mid : x_mid + dash_w] = dash_col
        self._bg = bg.to(render_dtype)

        self._cyan = (torch.tensor([56.0, 224.0, 255.0], device=device) / 255.0).to(render_dtype)
        self._magenta = (torch.tensor([244.0, 114.0, 182.0], device=device) / 255.0).to(render_dtype)
        self._yellow = (torch.tensor([250.0, 224.0, 66.0], device=device) / 255.0).to(render_dtype)

        self._pw = max(1, int(round(self.cfg.paddle_width * size)))
        self._ph = max(1, int(round(self.cfg.paddle_height * size)))
        self._bw = max(1, int(round(2.0 * self.cfg.ball_radius * size)))
        self._bh = self._bw
        self._lx0 = max(0, min(size - self._pw, int(round(self.cfg.paddle_x_margin * size - self._pw / 2.0))))
        self._rx0 = max(0, min(size - self._pw, int(round((1.0 - self.cfg.paddle_x_margin) * size - self._pw / 2.0))))

        self._dy_p = torch.arange(self._ph, device=device)
        self._dx_p = torch.arange(self._pw, device=device)
        self._dy_b = torch.arange(self._bh, device=device)
        self._dx_b = torch.arange(self._bw, device=device)

        self.left_y = torch.full((num_envs,), 0.5, device=device)
        self.right_y = torch.full((num_envs,), 0.5, device=device)
        self.ball_x = torch.full((num_envs,), 0.5, device=device)
        self.ball_y = torch.full((num_envs,), 0.5, device=device)
        self.ball_vx = torch.zeros(num_envs, device=device)
        self.ball_vy = torch.zeros(num_envs, device=device)
        self.hits = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.steps = torch.zeros(num_envs, dtype=torch.long, device=device)

    @property
    def num_envs(self) -> int:
        return int(self.left_y.shape[0])

    def reset(self, seeds: list[int]) -> None:
        """Reset all envs using exact Python-RNG serve angles/directions matching PongEnv.reset()."""
        n = len(seeds)
        spd = self.cfg.ball_speed_init
        vxs, vys = [], []
        for s in seeds:
            rng = random.Random(s)
            ang = rng.uniform(-0.6, 0.6)
            direction = rng.choice((-1.0, 1.0))
            vxs.append(direction * spd * math.cos(ang))
            vys.append(spd * math.sin(ang))

        self.left_y = torch.full((n,), 0.5, device=self.device)
        self.right_y = torch.full((n,), 0.5, device=self.device)
        self.ball_x = torch.full((n,), 0.5, device=self.device)
        self.ball_y = torch.full((n,), 0.5, device=self.device)
        self.ball_vx = torch.tensor(vxs, dtype=torch.float32, device=self.device)
        self.ball_vy = torch.tensor(vys, dtype=torch.float32, device=self.device)
        self.hits = torch.zeros(n, dtype=torch.long, device=self.device)
        self.steps = torch.zeros(n, dtype=torch.long, device=self.device)

    def select(self, keep_idx: torch.Tensor) -> None:
        """Compact active envs in-place (mirrors KVCache.select)."""
        self.left_y = self.left_y[keep_idx]
        self.right_y = self.right_y[keep_idx]
        self.ball_x = self.ball_x[keep_idx]
        self.ball_y = self.ball_y[keep_idx]
        self.ball_vx = self.ball_vx[keep_idx]
        self.ball_vy = self.ball_vy[keep_idx]
        self.hits = self.hits[keep_idx]
        self.steps = self.steps[keep_idx]

    def step(
        self, left_actions: torch.Tensor, right_actions: torch.Tensor, max_steps: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Step all active envs 1 tick on GPU. Returns (rewards, dones) of shape (N,)."""
        cfg = self.cfg
        dt = cfg.dt
        half_p = cfg.paddle_height / 2.0
        half_w = cfg.paddle_width / 2.0
        ball_r = cfg.ball_radius
        lx = cfg.paddle_x_margin
        rx = 1.0 - cfg.paddle_x_margin

        # Action {0: STAY, 1: UP, 2: DOWN} -> {0.0, -1.0, +1.0}
        l_dir = (left_actions == DOWN).float() - (left_actions == UP).float()
        r_dir = (right_actions == DOWN).float() - (right_actions == UP).float()

        self.left_y = (self.left_y + l_dir * (cfg.paddle_speed * dt)).clamp(half_p, 1.0 - half_p)
        self.right_y = (self.right_y + r_dir * (cfg.paddle_speed * dt)).clamp(half_p, 1.0 - half_p)

        prev_x = self.ball_x
        prev_y = self.ball_y
        bx = prev_x + self.ball_vx * dt
        by = prev_y + self.ball_vy * dt
        vx = self.ball_vx
        vy = self.ball_vy

        # Top / bottom wall bounce
        top = (by - ball_r) <= 0.0
        bot = (~top) & ((by + ball_r) >= 1.0)
        by = torch.where(top, ball_r + (ball_r - by), by)
        vy = torch.where(top, vy.abs(), vy)
        by = torch.where(bot, (1.0 - ball_r) - (by + ball_r - 1.0), by)
        vy = torch.where(bot, -vy.abs(), vy)

        # Left paddle swept collision
        l_plane = lx + half_w + ball_r
        l_cross = (vx < 0.0) & (prev_x >= l_plane) & (bx <= l_plane)
        t_hit_l = (prev_x - l_plane) / (prev_x - bx).clamp(min=1e-6)
        y_hit_l = prev_y + t_hit_l * (by - prev_y)
        l_hit = l_cross & ((y_hit_l - self.left_y).abs() <= half_p + ball_r)
        rel_l = ((y_hit_l - self.left_y) / half_p).clamp(-1.0, 1.0)
        ang_l = rel_l * cfg.max_bounce_angle
        spd_l = (torch.hypot(vx, vy) * cfg.ball_speed_inc).clamp(max=cfg.ball_speed_max)
        bx = torch.where(l_hit, torch.full_like(bx, l_plane), bx)
        by = torch.where(l_hit, y_hit_l.clamp(ball_r, 1.0 - ball_r), by)
        vx = torch.where(l_hit, spd_l * torch.cos(ang_l), vx)
        vy = torch.where(l_hit, spd_l * torch.sin(ang_l), vy)
        self.hits = self.hits + l_hit.long()

        # Right paddle swept collision
        r_plane = rx - half_w - ball_r
        r_cross = (vx > 0.0) & (prev_x <= r_plane) & (bx >= r_plane)
        t_hit_r = (r_plane - prev_x) / (bx - prev_x).clamp(min=1e-6)
        y_hit_r = prev_y + t_hit_r * (by - prev_y)
        r_hit = r_cross & ((y_hit_r - self.right_y).abs() <= half_p + ball_r)
        rel_r = ((y_hit_r - self.right_y) / half_p).clamp(-1.0, 1.0)
        ang_r = rel_r * cfg.max_bounce_angle
        spd_r = (torch.hypot(vx, vy) * cfg.ball_speed_inc).clamp(max=cfg.ball_speed_max)
        bx = torch.where(r_hit, torch.full_like(bx, r_plane), bx)
        by = torch.where(r_hit, y_hit_r.clamp(ball_r, 1.0 - ball_r), by)
        vx = torch.where(r_hit, -spd_r * torch.cos(ang_r), vx)
        vy = torch.where(r_hit, spd_r * torch.sin(ang_r), vy)
        self.hits = self.hits + r_hit.long()

        self.ball_x = bx
        self.ball_y = by
        self.ball_vx = vx
        self.ball_vy = vy
        self.steps = self.steps + 1

        loss_m = bx < 0.0
        win_m = bx > 1.0
        cap = cfg.max_steps if max_steps is None else max_steps
        dones = loss_m | win_m | (self.steps >= cap)
        rewards = win_m.float() - loss_m.float()
        return rewards, dones

    def render(self, perspective: str = "left") -> torch.Tensor:
        """Render canonical (N, 3, 64, 64) float32 in [0, 1] directly on GPU."""
        n = self.num_envs
        S = self.size
        img = self._bg.unsqueeze(0).expand(n, -1, -1, -1).clone()  # (N, 3, S, S)
        # Work in (N, S, S, 3) for clean 2D box painting, then permute back
        img_hwc = img.permute(0, 2, 3, 1).contiguous()
        idx_n = torch.arange(n, device=self.device)

        left_col = self._cyan if perspective == "left" else self._magenta
        right_col = self._magenta if perspective == "left" else self._cyan

        # Left paddle (N, ph, pw)
        ly0 = torch.round(self.left_y * S - self._ph / 2.0).long().clamp(0, S - self._ph)
        ly = ly0[:, None, None] + self._dy_p[None, :, None]
        lx = self._lx0 + self._dx_p[None, None, :]
        img_hwc[idx_n[:, None, None], ly, lx] = left_col

        # Right paddle (N, ph, pw)
        ry0 = torch.round(self.right_y * S - self._ph / 2.0).long().clamp(0, S - self._ph)
        ry = ry0[:, None, None] + self._dy_p[None, :, None]
        rx = self._rx0 + self._dx_p[None, None, :]
        img_hwc[idx_n[:, None, None], ry, rx] = right_col

        # Ball (N, bh, bw)
        bx0 = torch.round(self.ball_x * S - self._bw / 2.0).long().clamp(0, S - self._bw)
        by0 = torch.round(self.ball_y * S - self._bh / 2.0).long().clamp(0, S - self._bh)
        by = by0[:, None, None] + self._dy_b[None, :, None]
        bx = bx0[:, None, None] + self._dx_b[None, None, :]
        img_hwc[idx_n[:, None, None], by, bx] = self._yellow

        out = img_hwc.permute(0, 3, 1, 2)
        if perspective == "right":
            out = out.flip(-1)
        return out.contiguous()


def predictive_ai_act(env: VecPongEnv, side: str, ai: PredictiveAI) -> torch.Tensor:
    """Vectorized GPU PredictiveAI matching PongEnv PredictiveAI.act()."""
    cfg = env.cfg
    ball_r = cfg.ball_radius
    half_w = cfg.paddle_width / 2.0
    if side == "left":
        target_x = cfg.paddle_x_margin + half_w + ball_r
        incoming = env.ball_vx < 0.0
        paddle_y = env.left_y
    else:
        target_x = 1.0 - cfg.paddle_x_margin - half_w - ball_r
        incoming = env.ball_vx > 0.0
        paddle_y = env.right_y

    safe_vx = torch.where(incoming, env.ball_vx, torch.ones_like(env.ball_vx))
    t_flight = (target_x - env.ball_x) / safe_vx
    span = 1.0 - 2.0 * ball_r
    period = 2.0 * span
    raw = (env.ball_y - ball_r) + env.ball_vy * t_flight
    pos = torch.remainder(raw, period)
    pos = torch.where(pos > span, period - pos, pos)
    pred_y = ball_r + pos

    away_y = torch.full_like(env.ball_y, 0.5) if ai.return_to_center else env.ball_y
    target_y = torch.where(incoming & (t_flight > 0.0), pred_y, torch.where(incoming, env.ball_y, away_y))
    if ai.aim_offset != 0.0:
        target_y = torch.where(incoming, (target_y + ai.aim_offset).clamp(0.0, 1.0), target_y)

    diff = target_y - paddle_y
    acts = torch.full((env.num_envs,), STAY, dtype=torch.long, device=env.device)
    acts = torch.where(diff < -ai.deadzone, torch.full_like(acts, UP), acts)
    acts = torch.where(diff > ai.deadzone, torch.full_like(acts, DOWN), acts)

    if ai.noise > 0.0:
        noisy = torch.rand(env.num_envs, device=env.device) < ai.noise
        rand_acts = torch.randint(0, 3, (env.num_envs,), device=env.device)
        acts = torch.where(noisy, rand_acts, acts)
    return acts
