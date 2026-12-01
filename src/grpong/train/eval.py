"""GPU-vectorized streaming live evaluation for GRPongPolicy against PredictiveAI or another policy."""

import torch
import torch.nn.functional as F

from grpong.game import DOWN, STAY, UP, PredictiveAI, VecPongEnv, predictive_ai_act
from grpong.modules import GRPongPolicy


@torch.inference_mode()
def evaluate_policy(
    policy: GRPongPolicy,
    num_games: int,
    device: torch.device,
    seed: int,
    opponent: PredictiveAI | GRPongPolicy | None = None,
) -> dict[str, float]:
    """Run `num_games` rallies in parallel on GPU using VecPongEnv + streaming KVCache."""
    policy.eval()
    opp = opponent or PredictiveAI(deadzone=0.025)
    neural_opp = isinstance(opp, GRPongPolicy)
    if neural_opp:
        opp.eval()

    env = VecPongEnv(num_games, device)
    env.reset([seed + i for i in range(num_games)])

    cache_l = policy.init_cache(num_games, device)
    cache_r = opp.init_cache(num_games, device) if neural_opp else None

    wins = draws = losses = 0
    hits_chunks: list[torch.Tensor] = []
    act_counts = torch.zeros(3, dtype=torch.long, device=device)

    while env.num_envs > 0:
        x_l = env.render("left")
        logits_l = policy.step(x_l, cache_l)
        acts_l = torch.multinomial(F.softmax(logits_l.float(), dim=-1), 1).squeeze(-1)
        act_counts += torch.bincount(acts_l, minlength=3)

        if neural_opp:
            assert cache_r is not None
            x_r = env.render("right")
            logits_r = opp.step(x_r, cache_r)
            acts_r = torch.multinomial(F.softmax(logits_r.float(), dim=-1), 1).squeeze(-1)
        else:
            acts_r = predictive_ai_act(env, "right", opp)

        rewards, dones = env.step(acts_l, acts_r)
        if dones.any():
            r_done = rewards[dones]
            wins += int((r_done > 0).sum().item())
            losses += int((r_done < 0).sum().item())
            draws += int((r_done == 0).sum().item())
            hits_chunks.append(env.hits[dones])

            keep = (~dones).nonzero(as_tuple=False).squeeze(-1)
            if keep.numel() == 0:
                break
            env.select(keep)
            cache_l.select(keep)
            if cache_r is not None:
                cache_r.select(keep)

    hits = torch.cat(hits_chunks).float() if hits_chunks else torch.zeros(1, device=device)
    total_acts = max(1, int(act_counts.sum().item()))
    return {
        "wins": float(wins),
        "draws": float(draws),
        "losses": float(losses),
        "win_rate": wins / max(1, num_games),
        "avg_hits": float(hits.mean().item()),
        "med_hits": float(hits.median().item()),
        "max_hits": float(hits.max().item()),
        "stay_pct": 100.0 * int(act_counts[STAY].item()) / total_acts,
        "up_pct": 100.0 * int(act_counts[UP].item()) / total_acts,
        "down_pct": 100.0 * int(act_counts[DOWN].item()) / total_acts,
    }
