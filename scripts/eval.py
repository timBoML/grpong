"""Evaluate a GRPong checkpoint live at T=1.0 against Easy and Hard PredictiveAI."""

import argparse
import torch

from grpong.game import PredictiveAI
from grpong.train import evaluate_policy
from grpong.train.grpo import load_policy_from_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a GRPong checkpoint at T=1.0.")
    parser.add_argument("ckpt", type=str, help="Path to Lightning .ckpt or GRPO .pt file")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=10000)
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    policy, _ = load_policy_from_ckpt(args.ckpt, device)
    policy.eval()

    opponents = [
        ("Easy", PredictiveAI(deadzone=0.06, noise=0.20, return_to_center=False)),
        ("Hard", PredictiveAI(deadzone=0.025, noise=0.0, return_to_center=True)),
    ]
    for label, opp in opponents:
        res = evaluate_policy(policy, num_games=args.games, device=device, seed=args.seed, opponent=opp)
        print(
            f"Live vs PredictiveAI-{label:4s} ({args.games}g): "
            f"{int(res['wins'])}W/{int(res['draws'])}D/{int(res['losses'])}L | "
            f"hits={res['avg_hits']:.1f} (med {res['med_hits']:.0f}, max {res['max_hits']:.0f}) | "
            f"stay/up/down={res['stay_pct']:.0f}/{res['up_pct']:.0f}/{res['down_pct']:.0f}%"
        )


if __name__ == "__main__":
    main()
