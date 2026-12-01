"""Round-robin Bradley-Terry Elo tournament (anchored at Ref = 1000 Elo)."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from grpong.train.eval import evaluate_policy
from grpong.train.grpo import load_policy_from_ckpt


def fit_bradley_terry_elo(
    names: list[str],
    wins: np.ndarray,
    games: np.ndarray,
    anchor_idx: int = 0,
    anchor_elo: float = 1000.0,
    max_iter: int = 5000,
    tol: float = 1e-9,
) -> list[float]:
    """Exact MLE Bradley-Terry ratings converted to Elo scale (400 / ln(10)), anchored at `anchor_idx`."""
    n = len(names)
    # Strengths p_i > 0, initialized to 1.0 (MM algorithm / Hunter 2004)
    p = np.ones(n, dtype=np.float64)
    w_tot = wins.sum(axis=1)
    n_pair = games + games.T  # symmetric total games between i and j

    for _ in range(max_iter):
        p_old = p.copy()
        denom = np.zeros(n, dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if i != j and n_pair[i, j] > 0:
                    denom[i] += n_pair[i, j] / (p[i] + p[j])
        p = np.where(denom > 0, w_tot / denom, p)
        p /= p[anchor_idx]
        if np.max(np.abs(np.log(p) - np.log(p_old))) < tol:
            break

    scale = 400.0 / math.log(10.0)
    elos = [anchor_elo + scale * math.log(pi) for pi in p]
    return elos


def main() -> None:
    parser = argparse.ArgumentParser(description="Round-robin Bradley-Terry Elo tournament.")
    parser.add_argument("--ref", type=str, default="lightning_logs/version_0/checkpoints/last.ckpt", help="Anchor Ref checkpoint (1000 Elo)")
    parser.add_argument(
        "--runs",
        nargs="+",
        default=["Frozen=runs/grpo_frozen", "Unfrozen=runs/grpo_unfrozen"],
        help="List of Name=run_dir entries containing checkpoints/step_XXXX.pt",
    )
    parser.add_argument("--steps", type=int, nargs="+", default=list(range(50, 501, 50)), help="Checkpoint steps to include")
    parser.add_argument("--games", type=int, default=1000, help="Games per pair (split 50/50 left/right)")
    parser.add_argument("--out", type=str, default="runs/elo_results.json", help="Output JSON path")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    games_per_pair = args.games
    half = games_per_pair // 2

    entries: list[tuple[str, str]] = [("Ref", args.ref)]
    for spec in args.runs:
        label, run_dir = spec.split("=", 1)
        for step in args.steps:
            entries.append((f"{label}_{step}", str(Path(run_dir) / "checkpoints" / f"step_{step:04d}.pt")))

    names = [e[0] for e in entries]
    print(f"Loading {len(entries)} policies onto {device}...")
    policies = []
    for name, ckpt in entries:
        pol, _ = load_policy_from_ckpt(ckpt, device)
        pol.eval()
        policies.append(pol)

    n = len(policies)
    wins = np.zeros((n, n), dtype=np.float64)
    games = np.zeros((n, n), dtype=np.float64)
    total_pairs = n * (n - 1) // 2
    pair_idx = 0
    t0 = time.perf_counter()

    for i in range(n):
        for j in range(i + 1, n):
            pair_idx += 1
            # 500 games with i as left, 500 games with j as left -> zero side bias
            r_ij = evaluate_policy(policies[i], half, device, seed=50000 + pair_idx * 2, opponent=policies[j])
            r_ji = evaluate_policy(policies[j], half, device, seed=50000 + pair_idx * 2 + 1, opponent=policies[i])

            w_i = r_ij["wins"] + 0.5 * r_ij["draws"] + r_ji["losses"] + 0.5 * r_ji["draws"]
            w_j = games_per_pair - w_i
            wins[i, j] = w_i
            wins[j, i] = w_j
            games[i, j] = games_per_pair
            games[j, i] = games_per_pair

            if pair_idx % 21 == 0 or pair_idx == total_pairs:
                elapsed = time.perf_counter() - t0
                eta = elapsed * (total_pairs - pair_idx) / pair_idx
                print(f"[{pair_idx:3d}/{total_pairs}] {names[i]} vs {names[j]}: {100*w_i/games_per_pair:5.1f}% | elapsed={elapsed:.0f}s ETA={eta:.0f}s", flush=True)

    elos = fit_bradley_terry_elo(names, wins, games, anchor_idx=0, anchor_elo=1000.0)
    print("\n=== FINAL BRADLEY-TERRY ELO (Ref = 1000) ===")
    for name, elo in sorted(zip(names, elos), key=lambda x: -x[1]):
        idx = names.index(name)
        vs_ref = 100.0 * wins[idx, 0] / games_per_pair if idx != 0 else 50.0
        print(f"  {name:14s} | Elo = {elo:6.1f} | vs Ref = {vs_ref:5.1f}%")

    out = {
        "names": names,
        "elos": elos,
        "wins": wins.tolist(),
        "games": games.tolist(),
        "games_per_pair": games_per_pair,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
