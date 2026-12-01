# GRPong

A 55.8K-parameter raw-pixel Pong policy trained from scratch with supervised pretraining and self-play Dr. GRPO.

- **Zero internal state reading:** The policy sees only `64x64` RGB pixels at `24` FPS and outputs raw actions (`STAY`, `UP`, `DOWN`).
- **Tiny architecture (`55.8K` params):** `ConvStem -> RoPE2D + Softmax Pool -> 4-layer Causal Transformer` (`d=32, n_heads=4`, sliding window `24`, learned `BOS` attention sink).
- **Self-play Dr. GRPO:** Terminal `+1 / 0 / -1` win/draw/loss rewards only (no reward shaping) with an AlphaStar-inspired 8-opponent PFSP pool (`2,048` games/step).

## Results (500 Dr. GRPO Steps)

| Policy | Elo | vs Ref | Easy (1k) | Hard (1k) |
| :----- | --: | -----: | :-------- | :-------- |
| Human (`25g`) | `958` | `44.0%` | `-` | `-` |
| Ref (`55.8K`) | `1000` | `50.0%` | `232W` (`9.6h`) | `4W` (`13.8h`) |
| Frozen (`41.4K`) | `1361` | `88.7%` | `661W` (`15.7h`) | `3W` (`27.2h`) |
| **Unfrozen (`55.8K`)** | **`1464`** | **`92.6%`** | **`766W` (`16.8h`)** | **`15W` (`40.4h`)** |

## Quickstart

```bash
uv sync
```

1. **Generate pretraining demonstrations** (`6,000` rallies, HuggingFace Arrow dataset):
   ```bash
   uv run python scripts/collect_data.py --rallies 6000 --out data/pong_demos
   ```
2. **Pretrain** (`1` epoch, macro-averaged CE):
   ```bash
   uv run python scripts/cli.py fit --config config/pretrain.yaml
   ```
3. **Self-play Dr. GRPO post-training** (update `init_ckpt` in the config to your pretrained checkpoint):
   ```bash
   uv run python scripts/grpo.py --config config/grpo_unfrozen.yaml
   ```
4. **Play against a checkpoint** (Pygame, `W`/`S` or `Up`/`Down`):
   ```bash
   uv run python scripts/play.py --ckpt <path/to/checkpoint.pt> --games 25
   ```
5. **Run a round-robin Bradley-Terry Elo tournament:**
   ```bash
   uv run python scripts/elo_tournament.py
   ```
