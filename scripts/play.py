"""Play Pong directly at 24 FPS against PredictiveAI or a trained GRPong checkpoint.

Controls:
    W / Up Arrow    : Move Up
    S / Down Arrow  : Move Down
    R               : Reset rally
    ESC / Q         : Quit
"""

import argparse
import math
import numpy as np
import pygame
import torch
import torch.nn.functional as F

from grpong.game import DOWN, STAY, UP, PongEnv, PredictiveAI
from grpong.train.grpo import load_policy_from_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Play 24 FPS Pong against PredictiveAI or a GRPong checkpoint.")
    parser.add_argument("--ckpt", type=str, default=None, help="Optional checkpoint (.ckpt or .pt) to play against")
    parser.add_argument("--name", type=str, default=None, help="Display name for opponent")
    parser.add_argument("--games", type=int, default=0, help="Stop after N finished games (0 = endless)")
    parser.add_argument("--scale", type=int, default=8, help="Upscale factor for 64x64 pixels (default: 8 -> 512x512)")
    parser.add_argument("--deadzone", type=float, default=0.025, help="PredictiveAI deadzone (when no --ckpt)")
    parser.add_argument("--seed", type=int, default=42, help="Starting seed")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    opp_policy = None
    if args.ckpt:
        opp_policy, _ = load_policy_from_ckpt(args.ckpt, device)
        opp_policy.eval()

    size = 64
    env = PongEnv(opponent=None if opp_policy else PredictiveAI(deadzone=args.deadzone))
    win_size = size * args.scale

    pygame.init()
    screen = pygame.display.set_mode((win_size, win_size))
    clock = pygame.time.Clock()

    wins, losses, draws, seed = 0, 0, 0, args.seed
    hits_log: list[int] = []
    obs_l = env.reset(seed=seed)
    cache_r = opp_policy.init_cache(1, device) if opp_policy else None
    running = True
    waiting = True
    font = pygame.font.SysFont(None, 32)
    opp_label = args.name or ("Ref" if opp_policy else "PredictiveAI")

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif waiting and event.key in (pygame.K_SPACE, pygame.K_w, pygame.K_s, pygame.K_UP, pygame.K_DOWN):
                    waiting = False
                elif event.key == pygame.K_r:
                    seed += 1
                    obs_l = env.reset(seed=seed)
                    cache_r = opp_policy.init_cache(1, device) if opp_policy else None

        if waiting:
            surf = pygame.surfarray.make_surface(np.transpose(obs_l, (1, 0, 2)))
            pygame.transform.scale(surf, (win_size, win_size), screen)
            text = font.render("Press SPACE to start", True, (255, 255, 255))
            screen.blit(text, text.get_rect(center=(win_size // 2, win_size // 2)))
            pygame.display.set_caption(f"Human vs {opp_label} | Press SPACE to start")
            pygame.display.flip()
            clock.tick(env.cfg.fps)
            continue

        keys = pygame.key.get_pressed()
        up = keys[pygame.K_w] or keys[pygame.K_UP]
        down = keys[pygame.K_s] or keys[pygame.K_DOWN]
        a_l = UP if (up and not down) else (DOWN if (down and not up) else STAY)

        if opp_policy is not None:
            obs_r = env.render(size, "right")
            xr = torch.from_numpy(obs_r).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            with torch.no_grad():
                logits_r = opp_policy.step(xr, cache_r)
                a_r = int(torch.multinomial(F.softmax(logits_r, dim=-1), 1).item())
            obs_l, reward, done, info = env.step(a_l, a_r)
        else:
            obs_l, reward, done, info = env.step(a_l)

        if done:
            hits_log.append(info["hits"])
            if reward > 0:
                wins += 1
            elif reward < 0:
                losses += 1
            else:
                draws += 1
            played = wins + losses + draws
            print(f"Game {played:2d}: {'WIN ' if reward > 0 else ('LOSS' if reward < 0 else 'DRAW')} ({info['hits']} hits) | Total: {wins}W-{losses}L")
            if args.games > 0 and played >= args.games:
                running = False
                break
            seed += 1
            obs_l = env.reset(seed=seed)
            cache_r = opp_policy.init_cache(1, device) if opp_policy else None

        surf = pygame.surfarray.make_surface(np.transpose(obs_l, (1, 0, 2)))
        pygame.transform.scale(surf, (win_size, win_size), screen)
        played = wins + losses + draws
        target_str = f"/{args.games}" if args.games > 0 else ""
        pygame.display.set_caption(f"Human vs {opp_label} | Game {played + 1}{target_str} | Score: {wins}-{losses} | Hits: {info['hits']}")
        pygame.display.flip()
        clock.tick(env.cfg.fps)

    pygame.quit()
    played = wins + losses + draws
    if played > 0:
        wr = (wins + 0.5 * draws) / played
        wr_clamped = min(max(wr, 1e-4), 1.0 - 1e-4)
        elo = 1000.0 + 400.0 * math.log10(wr_clamped / (1.0 - wr_clamped))
        print(f"\nFinal Human vs {opp_label} ({played}g): {wins}W / {draws}D / {losses}L ({wr*100:.1f}%) | avg {np.mean(hits_log):.1f}h | Est. Elo vs Ref(1000): {elo:.0f}")


if __name__ == "__main__":
    main()
