"""Clean 64x64 RGB Pong (24 FPS, normalized [0,1] float physics, fixed pixel sprite sizes).

Design rules for Part 1 (GRPong):
- Normalized [0, 1] x [0, 1] float physics (resolution-independent, swept paddle collisions).
- Fixed integer pixel sprite sizes on render -> zero ball/paddle size flicker.
- Policy receives ONLY raw (64, 64, 3) uint8 pixels.
- Reward is strictly terminal: +1.0 on win, -1.0 on loss, 0.0 on every intermediate tick.
- Canonical perspective: the viewing player's paddle is ALWAYS cyan on the left.
- 3 discrete actions: STAY=0, UP=1, DOWN=2.
- Clean 24 Hz tick rate (no substeps).
"""

from dataclasses import dataclass
import math
import random
import numpy as np

STAY = 0
UP = 1
DOWN = 2
ACTION_NAMES = ("STAY", "UP", "DOWN")
NUM_ACTIONS = 3


@dataclass
class PongConfig:
    fps: int = 24
    max_steps: int = 960           # 40s rally cap at 24 FPS
    paddle_x_margin: float = 0.06
    paddle_width: float = 0.03     # -> exact 2 px at 64x64
    paddle_height: float = 0.1875  # -> exact 12 px at 64x64
    paddle_speed: float = 0.85
    ball_radius: float = 0.0234375 # -> exact 3x3 px diameter at 64x64
    ball_speed_init: float = 0.70
    ball_speed_inc: float = 1.08   # +8% speed every hit -> forces anticipation
    ball_speed_max: float = 2.00   # ~2.35x paddle speed
    max_bounce_angle: float = 0.95

    @property
    def dt(self) -> float:
        return 1.0 / self.fps


def _draw_centered(
    img: np.ndarray, cx: float, cy: float, width_f: float, height_f: float, color: tuple[int, int, int]
) -> None:
    """Draw a fixed-pixel-size box centered at normalized (cx, cy) — zero size flicker."""
    H, W, _ = img.shape
    pw = max(1, int(round(width_f * W)))
    ph = max(1, int(round(height_f * H)))
    x0 = max(0, min(W - pw, int(round(cx * W - pw / 2.0))))
    y0 = max(0, min(H - ph, int(round(cy * H - ph / 2.0))))
    img[y0 : y0 + ph, x0 : x0 + pw] = color


def _action_to_dir(action: int) -> float:
    if action == UP:
        return -1.0
    if action == DOWN:
        return 1.0
    return 0.0


class PredictiveAI:
    """Physics-predicting bot: analytically computes exact wall-bounce landing y."""

    def __init__(
        self,
        deadzone: float = 0.025,
        aim_offset: float = 0.0,
        noise: float = 0.0,
        return_to_center: bool = True,
    ) -> None:
        self.deadzone = deadzone
        self.aim_offset = aim_offset
        self.noise = noise
        self.return_to_center = return_to_center

    def predict_y(self, env: "PongEnv", side: str) -> float:
        cfg = env.cfg
        ball_r = cfg.ball_radius
        half_w = cfg.paddle_width / 2.0
        target_x = (
            cfg.paddle_x_margin + half_w + ball_r
            if side == "left"
            else 1.0 - cfg.paddle_x_margin - half_w - ball_r
        )
        # Check if ball is heading toward this paddle
        if (side == "left" and env.ball_vx >= 0.0) or (side == "right" and env.ball_vx <= 0.0):
            return 0.5 if self.return_to_center else env.ball_y

        t_flight = (target_x - env.ball_x) / env.ball_vx
        if t_flight <= 0.0:
            return env.ball_y

        # Analytic wall-bounce reflection (triangle wave in [ball_r, 1 - ball_r])
        span = 1.0 - 2.0 * ball_r
        raw = (env.ball_y - ball_r) + env.ball_vy * t_flight
        period = 2.0 * span
        pos = raw % period
        if pos > span:
            pos = period - pos
        return ball_r + pos

    def act(self, env: "PongEnv", side: str, rng: random.Random | None = None) -> int:
        if self.noise > 0.0 and rng is not None and rng.random() < self.noise:
            return rng.choice((STAY, UP, DOWN))
        paddle_y = env.left_y if side == "left" else env.right_y
        target_y = self.predict_y(env, side)
        # Apply optional off-center aim offset only when ball is incoming
        incoming = (side == "left" and env.ball_vx < 0.0) or (side == "right" and env.ball_vx > 0.0)
        if incoming and self.aim_offset != 0.0:
            target_y = max(0.0, min(1.0, target_y + self.aim_offset))
        diff = target_y - paddle_y
        if diff < -self.deadzone:
            return UP
        if diff > self.deadzone:
            return DOWN
        return STAY


class DiverseBot:
    """Randomized-personality demo bot for rich BC pretraining data.

    Call `reset(rng)` at the start of each rally to sample a fresh style:
    - `aim_offset`: hits off-center for sharp angles & faster rallies
    - `away_mode`: 'stay' | 'center' | 'track'
    - `predictive`: whether this bot anticipates wall bounces
    - `deadzone` & `noise`: creates natural recovery trajectories
    """

    def __init__(self, predict_prob: float = 0.35, noise: float = 0.05) -> None:
        self.predict_prob = predict_prob
        self.noise = noise
        self.predictive = False
        self.aim_offset = 0.0
        self.away_mode = "center"
        self.deadzone = 0.03
        self._predictor = PredictiveAI()

    def reset(self, rng: random.Random) -> None:
        self.predictive = rng.random() < self.predict_prob
        self.aim_offset = rng.uniform(-0.06, 0.06)
        self.away_mode = rng.choice(("stay", "center", "track"))
        self.deadzone = rng.uniform(0.02, 0.06)

    def act(self, env: "PongEnv", side: str, rng: random.Random | None = None) -> int:
        if self.noise > 0.0 and rng is not None and rng.random() < self.noise:
            return rng.choice((STAY, UP, DOWN))
        paddle_y = env.left_y if side == "left" else env.right_y
        incoming = (side == "left" and env.ball_vx < 0.0) or (side == "right" and env.ball_vx > 0.0)

        if not incoming:
            if self.away_mode == "stay":
                return STAY
            target_y = 0.5 if self.away_mode == "center" else env.ball_y
        else:
            base_y = self._predictor.predict_y(env, side) if self.predictive else env.ball_y
            target_y = max(0.0, min(1.0, base_y + self.aim_offset))

        diff = target_y - paddle_y
        if diff < -self.deadzone:
            return UP
        if diff > self.deadzone:
            return DOWN
        return STAY


class PongEnv:
    """Self-contained 24 FPS Pong returning ONLY raw RGB pixels + terminal reward."""

    def __init__(self, cfg: PongConfig | None = None, opponent: PredictiveAI | DiverseBot | None = None) -> None:
        self.cfg = cfg or PongConfig()
        self.opponent = opponent or PredictiveAI(deadzone=0.025)
        self.rng = random.Random(0)
        self.left_y = 0.5
        self.right_y = 0.5
        self.ball_x = 0.5
        self.ball_y = 0.5
        self.ball_vx = 0.0
        self.ball_vy = 0.0
        self.hits = 0
        self.steps = 0
        self.reset(0)

    def reset(self, seed: int | None = None, size: int = 64) -> np.ndarray:
        self.rng = random.Random(seed)
        self.left_y = 0.5
        self.right_y = 0.5
        self.ball_x = 0.5
        self.ball_y = 0.5
        angle = self.rng.uniform(-0.6, 0.6)
        direction = self.rng.choice((-1.0, 1.0))
        spd = self.cfg.ball_speed_init
        self.ball_vx = direction * spd * math.cos(angle)
        self.ball_vy = spd * math.sin(angle)
        self.hits = 0
        self.steps = 0
        return self.render(size=size, perspective="left")

    def step(self, left_action: int, right_action: int | None = None, size: int = 64) -> tuple[np.ndarray, float, bool, dict]:
        """Step 1 tick at 24 FPS. If `right_action` is None, uses `self.opponent`."""
        if right_action is None:
            right_action = self.opponent.act(self, "right", self.rng)

        cfg = self.cfg
        dt = cfg.dt
        half_p = cfg.paddle_height / 2.0
        half_w = cfg.paddle_width / 2.0
        ball_r = cfg.ball_radius
        lx = cfg.paddle_x_margin
        rx = 1.0 - cfg.paddle_x_margin

        self.left_y = min(max(self.left_y + _action_to_dir(left_action) * cfg.paddle_speed * dt, half_p), 1.0 - half_p)
        self.right_y = min(max(self.right_y + _action_to_dir(right_action) * cfg.paddle_speed * dt, half_p), 1.0 - half_p)

        prev_x, prev_y = self.ball_x, self.ball_y
        self.ball_x += self.ball_vx * dt
        self.ball_y += self.ball_vy * dt

        # Top / bottom wall bounce
        if self.ball_y - ball_r <= 0.0:
            self.ball_y = ball_r + (ball_r - self.ball_y)
            self.ball_vy = abs(self.ball_vy)
        elif self.ball_y + ball_r >= 1.0:
            self.ball_y = (1.0 - ball_r) - (self.ball_y + ball_r - 1.0)
            self.ball_vy = -abs(self.ball_vy)

        # Left paddle swept collision (prevents tunneling at high speed)
        l_plane = lx + half_w + ball_r
        if self.ball_vx < 0.0 and prev_x >= l_plane and self.ball_x <= l_plane:
            t_hit = (prev_x - l_plane) / max(1e-6, prev_x - self.ball_x)
            y_hit = prev_y + t_hit * (self.ball_y - prev_y)
            if abs(y_hit - self.left_y) <= half_p + ball_r:
                rel = max(-1.0, min(1.0, (y_hit - self.left_y) / half_p))
                ang = rel * cfg.max_bounce_angle
                spd = min(math.hypot(self.ball_vx, self.ball_vy) * cfg.ball_speed_inc, cfg.ball_speed_max)
                self.ball_x = l_plane
                self.ball_y = max(ball_r, min(1.0 - ball_r, y_hit))
                self.ball_vx = spd * math.cos(ang)
                self.ball_vy = spd * math.sin(ang)
                self.hits += 1

        # Right paddle swept collision (prevents tunneling at high speed)
        r_plane = rx - half_w - ball_r
        if self.ball_vx > 0.0 and prev_x <= r_plane and self.ball_x >= r_plane:
            t_hit = (r_plane - prev_x) / max(1e-6, self.ball_x - prev_x)
            y_hit = prev_y + t_hit * (self.ball_y - prev_y)
            if abs(y_hit - self.right_y) <= half_p + ball_r:
                rel = max(-1.0, min(1.0, (y_hit - self.right_y) / half_p))
                ang = rel * cfg.max_bounce_angle
                spd = min(math.hypot(self.ball_vx, self.ball_vy) * cfg.ball_speed_inc, cfg.ball_speed_max)
                self.ball_x = r_plane
                self.ball_y = max(ball_r, min(1.0 - ball_r, y_hit))
                self.ball_vx = -spd * math.cos(ang)
                self.ball_vy = spd * math.sin(ang)
                self.hits += 1

        # Terminal score check
        reward = 0.0
        done = False
        winner = None
        if self.ball_x < 0.0:
            reward, done, winner = -1.0, True, "right"
        elif self.ball_x > 1.0:
            reward, done, winner = 1.0, True, "left"

        self.steps += 1
        if not done and self.steps >= cfg.max_steps:
            done = True
            winner = "draw"

        return self.render(size=size, perspective="left"), reward, done, {"hits": self.hits, "winner": winner}

    def render(self, size: int = 64, perspective: str = "left") -> np.ndarray:
        """Render canonical (size, size, 3) uint8 RGB frame (ego paddle ALWAYS cyan on the left)."""
        cfg = self.cfg
        img = np.full((size, size, 3), (12, 16, 28), dtype=np.uint8)
        dash_h = max(2, size // 32)
        dash_w = max(2, size // 32)
        for y in range(dash_h, size, dash_h * 3):
            img[y : y + dash_h, size // 2 - dash_w // 2 : size // 2 - dash_w // 2 + dash_w] = (45, 58, 82)

        left_col = (56, 224, 255) if perspective == "left" else (244, 114, 182)
        right_col = (244, 114, 182) if perspective == "left" else (56, 224, 255)

        _draw_centered(img, cfg.paddle_x_margin, self.left_y, cfg.paddle_width, cfg.paddle_height, left_col)
        _draw_centered(img, 1.0 - cfg.paddle_x_margin, self.right_y, cfg.paddle_width, cfg.paddle_height, right_col)
        _draw_centered(img, self.ball_x, self.ball_y, 2 * cfg.ball_radius, 2 * cfg.ball_radius, (250, 224, 66))

        if perspective == "right":
            img = np.ascontiguousarray(img[:, ::-1, :])
        return img
