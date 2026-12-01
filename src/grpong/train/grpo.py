"""GPU-vectorized Self-Play Dr. GRPO Post-Training for raw-pixel GRPong (terminal +1/-1 outcomes only)."""

import copy
import csv
from dataclasses import dataclass
from pathlib import Path
import random
import shutil
import time

from jsonargparse import ArgumentParser
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from grpong.data import FrameBudgetBatchSampler
from grpong.game import PredictiveAI, VecPongEnv
from grpong.modules import GRPongPolicy
from grpong.train.eval import evaluate_policy
from grpong.train.pretrain import PretrainModule


@dataclass
class GRPOConfig:
    init_ckpt: str
    output_dir: str
    steps: int
    num_groups: int
    group_size: int
    max_frames_per_batch: int
    max_rollout_steps: int
    lr: float
    weight_decay: float
    grad_clip: float
    clip_eps: float
    freeze_vision: bool
    compile_model: bool
    pool_update_every: int
    pool_win_rate_threshold: float
    latest_opponent_prob: float
    opponents_per_step: int
    save_every: int
    eval_every: int
    eval_games: int
    seed: int


@dataclass
class RolloutBatch:
    """All `num_groups * group_size` trajectories stored in contiguous tensors."""

    inputs: torch.Tensor     # (N, T_max, d_model) bf16 on GPU if freeze_vision else (N, T_max, 3, 64, 64) uint8 on CPU
    actions: torch.Tensor    # (N, T_max) int64 on GPU
    old_logps: torch.Tensor  # (N, T_max) float32 on GPU
    lengths: torch.Tensor    # (N,) int64 on GPU
    rewards: torch.Tensor    # (N,) float32 on GPU
    hits: torch.Tensor       # (N,) int64 on GPU


def compute_group_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """Dr. GRPO: center rewards within each group (no std division)."""
    return rewards - rewards.mean(dim=-1, keepdim=True)


def grpo_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip_eps: float,
    max_len: int,
) -> tuple[torch.Tensor, float]:
    """Dr. GRPO clipped surrogate with constant (B * max_len) denominator. Returns (loss, clip_frac)."""
    adv = advantages[:, None]
    ratio = torch.exp(logp - old_logp)
    clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    surr = torch.minimum(ratio * adv, clipped * adv)
    loss = -(surr * mask).sum() / float(mask.shape[0] * max_len)
    with torch.no_grad():
        clip_frac = ((((ratio - 1.0).abs() > clip_eps).float() * mask).sum() / mask.sum().clamp(min=1.0)).item()
    return loss, float(clip_frac)


def load_policy_from_ckpt(ckpt_path: str | Path, device: torch.device) -> tuple[GRPongPolicy, Path]:
    """Instantiate GRPongPolicy from sibling config.yaml and load weights from .ckpt or .pt."""
    ckpt_file = Path(ckpt_path)
    cfg_file = ckpt_file.parent.parent / "config.yaml"
    raw_cfg = yaml.safe_load(cfg_file.read_text())
    raw_cfg["model"].get("init_args", {}).pop("eval_temperature", None)
    parser = ArgumentParser()
    parser.add_subclass_arguments(PretrainModule, "model")
    module = parser.instantiate_classes(parser.parse_object({"model": raw_cfg["model"]})).model

    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    raw_sd = ckpt.get("state_dict", ckpt)
    if any(k.startswith("policy.") for k in raw_sd):
        sd = {k.removeprefix("policy."): v for k, v in raw_sd.items() if k.startswith("policy.")}
    else:
        sd = raw_sd
    module.policy.load_state_dict(sd)
    return module.policy.to(device), cfg_file


def _amp_ctx(device: torch.device):
    return torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=False)


@torch.inference_mode()
def collect_self_play_groups(
    policy: GRPongPolicy,
    opponents: list[GRPongPolicy],
    opp_group_counts: list[int],
    group_size: int,
    max_steps: int,
    device: torch.device,
    seed_offset: int,
    store_embs: bool,
    encode_fn=None,
) -> RolloutBatch:
    """Run stratified multi-opponent self-play rallies entirely on GPU using VecPongEnv."""
    policy.eval()
    for opp in opponents:
        opp.eval()
    num_groups = sum(opp_group_counts)
    total = num_groups * group_size
    env = VecPongEnv(total, device)
    env.reset([seed_offset + (i // group_size) for i in range(total)])

    opp_env_counts = [c * group_size for c in opp_group_counts]
    opp_ids = torch.cat(
        [torch.full((n,), k, dtype=torch.long, device=device) for k, n in enumerate(opp_env_counts)]
    )

    with _amp_ctx(device):
        cache_l = policy.init_cache(total, device)
        caches_r = [opp.init_cache(n, device) for opp, n in zip(opponents, opp_env_counts)]

    d_model = policy.backbone.d_model
    buf_embs = torch.zeros((total, max_steps, d_model), dtype=torch.float32, device=device) if store_embs else None
    step_frames: list[tuple[torch.Tensor, torch.Tensor]] = []
    buf_actions = torch.zeros((total, max_steps), dtype=torch.long, device=device)
    buf_logps = torch.zeros((total, max_steps), dtype=torch.float32, device=device)
    ep_lengths = torch.full((total,), max_steps, dtype=torch.long, device=device)
    ep_rewards = torch.zeros(total, dtype=torch.float32, device=device)
    ep_hits = torch.zeros(total, dtype=torch.long, device=device)

    enc = encode_fn or policy.vision.encode_frames
    active_ids = torch.arange(total, device=device)
    max_t = 0
    for t in range(max_steps):
        max_t = t + 1
        x_l = env.render("left")
        x_r = env.render("right")

        with _amp_ctx(device):
            if store_embs:
                # Frozen vision weights are identical for policy & all opponents -> single 2N encode call
                z_both = enc(torch.cat((x_l, x_r), dim=0))
                z_l, z_r = z_both.chunk(2, dim=0)
                logits_l = policy.action_head(policy.backbone.step(z_l, cache_l))
                logits_r = torch.empty_like(logits_l)
                for k, opp in enumerate(opponents):
                    m = opp_ids == k
                    if m.any():
                        logits_r[m] = opp.action_head(opp.backbone.step(z_r[m], caches_r[k]))
            else:
                z_l = enc(x_l)
                logits_l = policy.action_head(policy.backbone.step(z_l, cache_l))
                logits_r = torch.empty_like(logits_l)
                for k, opp in enumerate(opponents):
                    m = opp_ids == k
                    if m.any():
                        logits_r[m] = opp.step(x_r[m], caches_r[k])

        log_probs_l = F.log_softmax(logits_l.float(), dim=-1)
        acts_l = torch.multinomial(log_probs_l.exp(), 1).squeeze(-1)
        old_lp = log_probs_l.gather(1, acts_l[:, None]).squeeze(-1)
        acts_r = torch.multinomial(F.softmax(logits_r.float(), dim=-1), 1).squeeze(-1)

        if store_embs:
            assert buf_embs is not None
            buf_embs[active_ids, t] = z_l.to(buf_embs.dtype)
        else:
            step_frames.append((active_ids.cpu(), (x_l * 255.0).to(torch.uint8).cpu()))
        buf_actions[active_ids, t] = acts_l
        buf_logps[active_ids, t] = old_lp

        rewards, dones = env.step(acts_l, acts_r, max_steps=max_steps)
        if dones.any():
            done_ids = active_ids[dones]
            ep_lengths[done_ids] = t + 1
            ep_rewards[done_ids] = rewards[dones]
            ep_hits[done_ids] = env.hits[dones]

            keep = (~dones).nonzero(as_tuple=False).squeeze(-1)
            if keep.numel() == 0:
                break
            for k in range(len(opponents)):
                m = opp_ids == k
                if m.any():
                    keep_k = (~dones[m]).nonzero(as_tuple=False).squeeze(-1)
                    if keep_k.numel() > 0:
                        caches_r[k].select(keep_k)
            active_ids = active_ids[keep]
            opp_ids = opp_ids[keep]
            env.select(keep)
            cache_l.select(keep)

    if store_embs:
        assert buf_embs is not None
        inputs = buf_embs[:, :max_t]
    else:
        inputs = torch.zeros((total, max_t, 3, 64, 64), dtype=torch.uint8, device="cpu")
        for t, (ids_cpu, fr_cpu) in enumerate(step_frames):
            inputs[ids_cpu, t] = fr_cpu

    return RolloutBatch(
        inputs=inputs,
        actions=buf_actions[:, :max_t],
        old_logps=buf_logps[:, :max_t],
        lengths=ep_lengths,
        rewards=ep_rewards,
        hits=ep_hits,
    )


def run_grpo(cfg: GRPOConfig) -> Path:
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    out_dir = Path(cfg.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    policy, src_cfg_file = load_policy_from_ckpt(cfg.init_ckpt, device)
    shutil.copy2(src_cfg_file, out_dir / "config.yaml")

    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    if cfg.freeze_vision:
        for p in policy.vision.parameters():
            p.requires_grad_(False)
        policy.vision.eval()

    encode_fn = torch.compile(policy.vision.encode_frames, dynamic=True) if cfg.compile_model else policy.vision.encode_frames
    backbone_fn = torch.compile(policy.backbone, dynamic=True) if cfg.compile_model else policy.backbone
    policy_fn = torch.compile(policy, dynamic=True) if cfg.compile_model else policy

    opponent_pool: list[GRPongPolicy] = [ref_policy]
    pool_wr: list[float] = [0.5]
    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay, fused=(device.type == "cuda")
    )

    easy_ai = PredictiveAI(deadzone=0.06, noise=0.20, return_to_center=False)
    hard_ai = PredictiveAI(deadzone=0.025, noise=0.0, return_to_center=True)

    metrics_path = out_dir / "metrics.csv"
    fieldnames = [
        "step", "pool_size", "rollout_wr", "rollout_hits", "active_groups",
        "loss", "clip_frac", "eval_ref_wr", "eval_easy_wr", "eval_easy_hits",
        "eval_hard_wr", "eval_hard_hits", "step_s",
    ]
    with open(metrics_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    def run_eval(step_idx: int) -> tuple[float, float, float, float, float]:
        ev_ref = evaluate_policy(policy, cfg.eval_games, device, seed=20000, opponent=ref_policy)
        ev_easy = evaluate_policy(policy, cfg.eval_games, device, seed=10000, opponent=easy_ai)
        ev_hard = evaluate_policy(policy, cfg.eval_games, device, seed=10000, opponent=hard_ai)
        print(
            f"[step {step_idx:4d}] Eval ({cfg.eval_games}g) | "
            f"vs Ref: {ev_ref['win_rate']*100:5.1f}% | "
            f"vs Easy: {ev_easy['win_rate']*100:5.1f}% ({ev_easy['avg_hits']:.1f}h) | "
            f"vs Hard: {ev_hard['win_rate']*100:5.1f}% ({ev_hard['avg_hits']:.1f}h)"
        )
        return ev_ref["win_rate"], ev_easy["win_rate"], ev_easy["avg_hits"], ev_hard["win_rate"], ev_hard["avg_hits"]

    print(
        f"Dr. GRPO (GPU VecPongEnv) on {device} | init={cfg.init_ckpt} | freeze_vision={cfg.freeze_vision} | "
        f"trainable={sum(p.numel() for p in trainable_params):,} params"
    )
    run_eval(0)

    def select_step_opponents() -> tuple[list[int], list[int]]:
        """Select up to `opponents_per_step` distinct pool opponents (latest + PFSP historical)."""
        n_pool = len(opponent_pool)
        k_slots = max(1, min(cfg.opponents_per_step, cfg.num_groups))
        if n_pool == 1:
            return [0], [cfg.num_groups]

        latest_idx = n_pool - 1
        hist_indices = list(range(n_pool - 1))
        n_hist = min(k_slots - 1, len(hist_indices))

        # PFSP weighted sampling without replacement: p_i ∝ (1 - w_i)^2 + 0.05
        chosen_hist: list[int] = []
        avail = list(hist_indices)
        for _ in range(n_hist):
            weights = [(1.0 - pool_wr[i]) ** 2 + 0.05 for i in avail]
            pick = rng.choices(avail, weights=weights, k=1)[0]
            chosen_hist.append(pick)
            avail.remove(pick)

        chosen = [latest_idx] + chosen_hist
        # Split num_groups across k_slots; extra slots (while pool < k_slots) go to latest
        base_g = cfg.num_groups // k_slots
        rem_g = cfg.num_groups - base_g * k_slots
        hist_counts = [base_g] * len(chosen_hist)
        latest_count = cfg.num_groups - sum(hist_counts)
        if rem_g > 0 and len(chosen_hist) == k_slots - 1:
            latest_count = base_g + rem_g
        return chosen, [latest_count] + hist_counts

    final_ckpt = ckpt_dir / "final.pt"
    for step in range(1, cfg.steps + 1):
        t0 = time.perf_counter()
        opp_indices, opp_group_counts = select_step_opponents()
        step_opps = [opponent_pool[i] for i in opp_indices]

        roll = collect_self_play_groups(
            policy, step_opps, opp_group_counts, cfg.group_size,
            cfg.max_rollout_steps, device, seed_offset=cfg.seed + step * cfg.num_groups,
            store_embs=cfg.freeze_vision,
            encode_fn=encode_fn,
        )

        # Update PFSP EMA win rates per sampled opponent (free from rollouts)
        offset = 0
        for idx, g_cnt in zip(opp_indices, opp_group_counts):
            n_env = g_cnt * cfg.group_size
            wr_k = float((roll.rewards[offset : offset + n_env] > 0).float().mean().item())
            pool_wr[idx] = 0.7 * pool_wr[idx] + 0.3 * wr_k
            offset += n_env

        # Compute Dr. GRPO group advantages directly on GPU
        grouped_rews = roll.rewards.view(cfg.num_groups, cfg.group_size)
        adv_all = compute_group_advantages(grouped_rews).reshape(-1)
        grp_active = adv_all.view(cfg.num_groups, cfg.group_size).abs().amax(dim=-1) > 1e-6
        active_groups = int(grp_active.sum().item())

        rollout_wr = float((roll.rewards > 0).float().mean().item())
        rollout_hits = float(roll.hits.float().mean().item())

        loss_val = clip_val = 0.0
        if active_groups > 0:
            active_mask = grp_active.repeat_interleave(cfg.group_size)
            active_idx = active_mask.nonzero(as_tuple=False).squeeze(-1)
            active_lens = roll.lengths[active_idx].cpu().tolist()
            max_len = max(active_lens)
            total_trajs = float(len(active_lens))

            # Keep eval() during GRPO update so dropout=0.0 matches rollout logps (true on-policy ratio=1.0)
            policy.eval()

            sampler = FrameBudgetBatchSampler(active_lens, max_frames=cfg.max_frames_per_batch, shuffle=True, seed=cfg.seed + step)
            optimizer.zero_grad(set_to_none=True)
            for rel_batch in sampler:
                sub_ids = active_idx[rel_batch]
                sub_lens = roll.lengths[sub_ids]
                t_max = int(sub_lens.max().item())

                if cfg.freeze_vision:
                    x = roll.inputs[sub_ids, :t_max]
                else:
                    x = roll.inputs[sub_ids.cpu(), :t_max].to(device, dtype=torch.float32) / 255.0
                actions = roll.actions[sub_ids, :t_max]
                old_lp = roll.old_logps[sub_ids, :t_max]
                adv = adv_all[sub_ids]
                mask = (torch.arange(t_max, device=device)[None, :] < sub_lens[:, None]).float()

                with _amp_ctx(device):
                    logits = policy.action_head(backbone_fn(x)) if cfg.freeze_vision else policy_fn(x)
                logp = F.log_softmax(logits.float(), dim=-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)

                mb_loss, mb_clip = grpo_loss(logp, old_lp, adv, mask, cfg.clip_eps, max_len)
                weight = len(rel_batch) / total_trajs
                (mb_loss * weight).backward()
                loss_val += float(mb_loss.item()) * weight
                clip_val += mb_clip * weight

            torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip)
            optimizer.step()

        if cfg.pool_update_every > 0 and step % cfg.pool_update_every == 0:
            ev_latest = evaluate_policy(policy, min(100, cfg.eval_games), device, seed=30000 + step, opponent=opponent_pool[-1])
            if ev_latest["win_rate"] >= cfg.pool_win_rate_threshold:
                snap = copy.deepcopy(policy).eval()
                for p in snap.parameters():
                    p.requires_grad_(False)
                opponent_pool.append(snap)
                pool_wr.append(0.5)
                print(f"[step {step:4d}] Pool +1 (size={len(opponent_pool)}, wr_vs_latest={ev_latest['win_rate']*100:.1f}%)")

        step_s = time.perf_counter() - t0
        ev = run_eval(step) if (step % cfg.eval_every == 0 or step == cfg.steps) else (float("nan"),) * 5

        print(
            f"step {step:4d}/{cfg.steps} | wr={rollout_wr*100:5.1f}% hits={rollout_hits:4.1f} "
            f"grp={active_groups:2d}/{cfg.num_groups} | loss={loss_val:+.4f} clip={clip_val:.3f} | {step_s:.2f}s"
        )
        with open(metrics_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow({
                "step": step,
                "pool_size": len(opponent_pool),
                "rollout_wr": f"{rollout_wr:.4f}",
                "rollout_hits": f"{rollout_hits:.2f}",
                "active_groups": active_groups,
                "loss": f"{loss_val:.6f}",
                "clip_frac": f"{clip_val:.4f}",
                "eval_ref_wr": "" if np.isnan(ev[0]) else f"{ev[0]:.4f}",
                "eval_easy_wr": "" if np.isnan(ev[1]) else f"{ev[1]:.4f}",
                "eval_easy_hits": "" if np.isnan(ev[2]) else f"{ev[2]:.2f}",
                "eval_hard_wr": "" if np.isnan(ev[3]) else f"{ev[3]:.4f}",
                "eval_hard_hits": "" if np.isnan(ev[4]) else f"{ev[4]:.2f}",
                "step_s": f"{step_s:.2f}",
            })

        if step % cfg.save_every == 0 or step == cfg.steps:
            final_ckpt = ckpt_dir / f"step_{step:04d}.pt"
            torch.save({"state_dict": policy.state_dict(), "step": step}, final_ckpt)

    return final_ckpt
