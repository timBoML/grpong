"""Collect pure-pixel Pong demos: DiverseBot vs DiverseBot (recording both sides) -> HuggingFace Dataset."""

import argparse
from pathlib import Path
import random
import zlib

from datasets import Dataset as HFDataset
import numpy as np

from grpong.data.dataset import HF_FEATURES
from grpong.game import ACTION_NAMES, DOWN, STAY, UP, DiverseBot, PongEnv


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect DiverseBot vs DiverseBot Pong demos.")
    parser.add_argument("--rallies", type=int, default=6000, help="Number of rallies (2x trajectories saved)")
    parser.add_argument("--predict-prob", type=float, default=0.35)
    parser.add_argument("--noise", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="data/pong_demos")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    bot_l = DiverseBot(predict_prob=args.predict_prob, noise=args.noise)
    bot_r = DiverseBot(predict_prob=args.predict_prob, noise=args.noise)
    env = PongEnv()

    counts = {STAY: 0, UP: 0, DOWN: 0}
    hits_list: list[int] = []
    total_frames = 0

    def _gen():
        nonlocal total_frames
        for ep in range(args.rallies):
            env.reset(seed=args.seed + ep)
            bot_l.reset(rng)
            bot_r.reset(rng)

            f_l, a_l, f_r, a_r = [], [], [], []
            done = False
            while not done:
                al = bot_l.act(env, "left", rng)
                ar = bot_r.act(env, "right", rng)
                f_l.append(env.render(64, "left"))
                a_l.append(al)
                f_r.append(env.render(64, "right"))
                a_r.append(ar)
                _, _, done, info = env.step(al, ar)
            hits_list.append(info["hits"])

            for fs, acts in ((f_l, a_l), (f_r, a_r)):
                ep_f = np.ascontiguousarray(np.asarray(fs, dtype=np.uint8))
                for a in acts:
                    counts[a] += 1
                total_frames += len(acts)
                yield {
                    "frames_zlib": zlib.compress(ep_f.tobytes(), level=1),
                    "actions": [int(a) for a in acts],
                    "length": int(len(acts)),
                    "height": int(ep_f.shape[1]),
                    "width": int(ep_f.shape[2]),
                }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds = HFDataset.from_generator(_gen, features=HF_FEATURES)
    ds.save_to_disk(str(out_path))

    dist = " | ".join(
        f"{ACTION_NAMES[i]}: {100.0 * counts[i] / max(1, total_frames):.1f}%"
        for i in (STAY, UP, DOWN)
    )
    print(
        f"Saved {total_frames:,} frames ({len(ds)} trajectories, avg {np.mean(hits_list):.1f} hits/rally) -> {out_path}"
    )
    print(f"Action distribution: {dist}")


if __name__ == "__main__":
    main()
