"""Record a 24 FPS nearest-neighbor GIF of a GRPong checkpoint playing PredictiveAI at T=1.0."""

import argparse
from pathlib import Path
from jsonargparse import ArgumentParser
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from grpong.game import PongEnv, PredictiveAI
from grpong.train.grpo import load_policy_from_ckpt


def load_policy(ckpt_path: str, device: torch.device):
    policy, _ = load_policy_from_ckpt(ckpt_path, device)
    return policy.eval()


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Record a Pong rally GIF for a checkpoint (T=1.0).")
    parser.add_argument("ckpt", type=str)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=360)
    args = parser.parse_args()

    device = torch.device("cpu")
    policy = load_policy(args.ckpt, device)

    env = PongEnv(opponent=PredictiveAI(deadzone=0.025))
    obs = env.reset(seed=args.seed)
    cache = policy.init_cache(1, device)
    frames: list[np.ndarray] = [obs.copy()]

    torch.manual_seed(args.seed)
    done = False
    while not done and len(frames) < args.max_frames:
        x = torch.from_numpy(obs[None]).permute(0, 3, 1, 2).float() / 255.0
        logits = policy.step(x, cache)
        act = int(torch.multinomial(F.softmax(logits, dim=-1), 1).item())
        obs, reward, done, info = env.step(act)
        frames.append(obs.copy())

    imgs = [
        Image.fromarray(f).resize((64 * args.scale, 64 * args.scale), Image.Resampling.NEAREST)
        for f in frames
    ]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(
        out_path,
        save_all=True,
        append_images=imgs[1:],
        duration=int(1000 / env.cfg.fps),
        loop=0,
        optimize=True,
    )
    print(f"Saved {len(imgs)} frames (hits={info['hits']}, winner={info['winner']}) -> {out_path}")


if __name__ == "__main__":
    main()
