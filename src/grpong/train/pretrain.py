"""Supervised Pretraining (LightningModule) for raw-pixel GRPong."""

import math
import lightning as L
import torch
import torch.nn.functional as F

from grpong.data import IGNORE_INDEX
from grpong.game import DOWN, STAY, UP, PredictiveAI
from grpong.modules import GRPongPolicy
from grpong.train.eval import evaluate_policy


def action_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
    balance_actions: bool,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Standard or macro class-balanced cross-entropy loss + per-class diagnostics."""
    flat_logits = logits[valid]
    flat_targets = targets[valid]
    per_cls: dict[str, torch.Tensor] = {}
    cls_losses: list[torch.Tensor] = []
    for name, cid in (("stay", STAY), ("up", UP), ("down", DOWN)):
        m = flat_targets == cid
        if m.any():
            l_c = F.cross_entropy(flat_logits[m], flat_targets[m])
            per_cls[name] = l_c
            cls_losses.append(l_c)

    if balance_actions and cls_losses:
        loss = torch.stack(cls_losses).mean()
    else:
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=IGNORE_INDEX)
    return loss, per_cls


class PretrainModule(L.LightningModule):
    """LightningModule for supervised pretraining of GRPongPolicy on pure-pixel demos."""

    def __init__(
        self,
        policy: GRPongPolicy,
        compile_model: bool,
        balance_actions: bool,
        lr: float,
        min_lr_ratio: float,
        warmup_ratio: float,
        weight_decay: float,
        eval_games: int,
        eval_seed: int,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["policy"])
        self.policy = policy
        self._forward_fn = torch.compile(self.policy, dynamic=True) if compile_model else self.policy

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self._forward_fn(frames)

    def _shared_step(
        self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], stage: str
    ) -> torch.Tensor:
        frames, actions, mask = batch
        logits = self._forward_fn(frames)
        loss, per_cls = action_loss(logits, actions, mask, balance_actions=self.hparams.balance_actions)

        with torch.no_grad():
            preds = logits[mask].argmax(dim=-1)
            acc = (preds == actions[mask]).float().mean()

        bs = frames.shape[0]
        self.log(f"{stage}/loss", loss, prog_bar=True, batch_size=bs)
        self.log(f"{stage}/acc", acc, prog_bar=True, batch_size=bs)
        for name, l_c in per_cls.items():
            self.log(f"{stage}/loss_{name}", l_c, batch_size=bs)
        return loss

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, "train")

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, "val")

    def on_fit_end(self) -> None:
        if self.hparams.eval_games <= 0 or getattr(self.trainer, "fast_dev_run", False):
            return
        eval_device = torch.device(
            "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        self.policy.to(eval_device)
        opponents = [
            ("Easy", PredictiveAI(deadzone=0.06, noise=0.20, return_to_center=False)),
            ("Hard", PredictiveAI(deadzone=0.025, noise=0.0, return_to_center=True)),
        ]
        print()
        for label, opp in opponents:
            res = evaluate_policy(
                self.policy,
                num_games=self.hparams.eval_games,
                device=eval_device,
                seed=self.hparams.eval_seed,
                opponent=opp,
            )
            print(
                f"Live vs PredictiveAI-{label:4s} ({self.hparams.eval_games}g): "
                f"{int(res['wins'])}W/{int(res['draws'])}D/{int(res['losses'])}L | "
                f"hits={res['avg_hits']:.1f} (med {res['med_hits']:.0f}, max {res['max_hits']:.0f}) | "
                f"stay/up/down={res['stay_pct']:.0f}/{res['up_pct']:.0f}/{res['down_pct']:.0f}%"
            )

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        total_steps = max(1, int(self.trainer.estimated_stepping_batches))
        warmup_steps = int(total_steps * self.hparams.warmup_ratio)
        min_ratio = float(self.hparams.min_lr_ratio)

        def lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
            return min_ratio + (1.0 - min_ratio) * cosine

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
