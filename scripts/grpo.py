"""Run Self-Play Dr. GRPO post-training from a YAML config."""

import argparse
import yaml

from grpong.train import GRPOConfig, run_grpo


def main() -> None:
    parser = argparse.ArgumentParser(description="GRPong Self-Play Dr. GRPO Post-Training")
    parser.add_argument("--config", type=str, default="config/grpo_unfrozen.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = GRPOConfig(**yaml.safe_load(f))
    ckpt = run_grpo(cfg)
    print(f"Done. Final checkpoint: {ckpt}")


if __name__ == "__main__":
    main()
