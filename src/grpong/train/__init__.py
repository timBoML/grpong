"""Training pipelines: Pretraining (supervised) and Post-Training (Self-Play Dr. GRPO)."""

from grpong.train.eval import evaluate_policy
from grpong.train.grpo import GRPOConfig, compute_group_advantages, grpo_loss, run_grpo
from grpong.train.pretrain import PretrainModule, action_loss

__all__ = [
    "GRPOConfig",
    "PretrainModule",
    "action_loss",
    "compute_group_advantages",
    "evaluate_policy",
    "grpo_loss",
    "run_grpo",
]
