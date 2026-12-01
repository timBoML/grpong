"""Clean rally-level PyTorch + HuggingFace Datasets pipeline for pixel-only Pong.

Key design choices:
- Memory-mapped HuggingFace Arrow dataset on disk (zlib-compressed frame bytes per rally),
  keeping RAM usage near zero even for millions of frames.
- Rally-level train/val split via `Dataset.train_test_split` (no temporal leakage).
- Length-sorted FrameBudgetBatchSampler: packs variable-length rallies into batches
  capped at `max_frames` total padded frames so padding waste stays minimal.
"""

from pathlib import Path
import random
import zlib

from datasets import Dataset as HFDataset, Features, Sequence, Value, load_from_disk
import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

IGNORE_INDEX = -100

HF_FEATURES = Features(
    {
        "frames_zlib": Value("binary"),
        "actions": Sequence(Value("int8")),
        "length": Value("int32"),
        "height": Value("int16"),
        "width": Value("int16"),
    }
)


def npz_shards_to_hf_dataset(src_path: str | Path, dst_path: str | Path) -> HFDataset:
    """Convert `.npz` file or directory of shards into a memory-mapped HF Dataset on disk."""
    src = Path(src_path)
    files = sorted(src.glob("*.npz")) if src.is_dir() else [src]

    def _gen():
        for f in files:
            with np.load(f) as data:
                frames = data["frames"]
                actions = data["actions"].astype(np.int8)
                dones = data["dones"].astype(bool)
            start = 0
            for idx in np.flatnonzero(dones):
                end = int(idx) + 1
                if end > start:
                    ep_f = np.ascontiguousarray(frames[start:end])
                    yield {
                        "frames_zlib": zlib.compress(ep_f.tobytes(), level=1),
                        "actions": actions[start:end].tolist(),
                        "length": int(end - start),
                        "height": int(ep_f.shape[1]),
                        "width": int(ep_f.shape[2]),
                    }
                start = end
            if start < len(frames):
                ep_f = np.ascontiguousarray(frames[start:])
                yield {
                    "frames_zlib": zlib.compress(ep_f.tobytes(), level=1),
                    "actions": actions[start:].tolist(),
                    "length": int(len(frames) - start),
                    "height": int(ep_f.shape[1]),
                    "width": int(ep_f.shape[2]),
                }

    ds = HFDataset.from_generator(_gen, features=HF_FEATURES)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(dst))
    return load_from_disk(str(dst))


class PongDataset(Dataset):
    """Thin PyTorch Dataset over a memory-mapped HuggingFace Arrow dataset."""

    def __init__(self, hf_ds: HFDataset) -> None:
        self.hf_ds = hf_ds
        self.lengths: list[int] = list(hf_ds["length"])

    def __len__(self) -> int:
        return len(self.hf_ds)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.hf_ds[int(idx)]
        L = int(row["length"])
        H = int(row["height"])
        W = int(row["width"])
        raw = zlib.decompress(row["frames_zlib"])
        frames_np = np.frombuffer(raw, dtype=np.uint8).reshape(L, H, W, 3).copy()
        frames = torch.from_numpy(frames_np).permute(0, 3, 1, 2).float() / 255.0
        actions = torch.tensor(row["actions"], dtype=torch.long)
        return frames, actions


class FrameBudgetBatchSampler(Sampler[list[int]]):
    """Packs length-sorted episodes into batches where `batch_size * max_len <= max_frames`."""

    def __init__(self, lengths: list[int], max_frames: int = 4096, shuffle: bool = True, seed: int = 42) -> None:
        self.shuffle = shuffle
        self.seed = seed
        self._epoch = 0

        order = sorted(range(len(lengths)), key=lambda i: lengths[i])
        self._batches: list[list[int]] = []
        batch: list[int] = []
        max_len = 0
        for idx in order:
            L = lengths[idx]
            new_max = max(max_len, L)
            if batch and new_max * (len(batch) + 1) > max_frames:
                self._batches.append(batch)
                batch = [idx]
                max_len = L
            else:
                batch.append(idx)
                max_len = new_max
        if batch:
            self._batches.append(batch)

    def __iter__(self):
        batches = list(self._batches)
        if self.shuffle:
            random.Random(self.seed + self._epoch).shuffle(batches)
        self._epoch += 1
        yield from batches

    def __len__(self) -> int:
        return len(self._batches)


def collate_episodes(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length rallies to batch max_T; returns (frames, actions, valid_mask)."""
    B = len(batch)
    max_T = max(f.shape[0] for f, _ in batch)
    C, H, W = batch[0][0].shape[1:]

    frames = torch.zeros(B, max_T, C, H, W, dtype=torch.float32)
    actions = torch.full((B, max_T), IGNORE_INDEX, dtype=torch.long)
    mask = torch.zeros(B, max_T, dtype=torch.bool)

    for i, (f, a) in enumerate(batch):
        L = f.shape[0]
        frames[i, :L] = f
        actions[i, :L] = a
        mask[i, :L] = True
    return frames, actions, mask


class PongDataModule(L.LightningDataModule):
    """LightningDataModule backed by a memory-mapped HuggingFace Arrow dataset."""

    def __init__(
        self,
        data_path: str | Path,
        max_frames_per_batch: int,
        val_frac: float,
        num_workers: int,
        seed: int,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.data_path = Path(data_path)
        self.max_frames_per_batch = max_frames_per_batch
        self.val_frac = val_frac
        self.num_workers = num_workers
        self.seed = seed
        self.train_ds: PongDataset | None = None
        self.val_ds: PongDataset | None = None

    def setup(self, stage: str | None = None) -> None:
        if self.train_ds is not None and self.val_ds is not None:
            return
        hf_ds = load_from_disk(str(self.data_path))
        split = hf_ds.train_test_split(test_size=self.val_frac, seed=self.seed, shuffle=True)
        self.train_ds = PongDataset(split["train"])
        self.val_ds = PongDataset(split["test"])

    def train_dataloader(self) -> DataLoader:
        assert self.train_ds is not None
        sampler = FrameBudgetBatchSampler(
            self.train_ds.lengths, max_frames=self.max_frames_per_batch, shuffle=True, seed=self.seed
        )
        return DataLoader(
            self.train_ds,
            batch_sampler=sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.num_workers > 0,
            collate_fn=collate_episodes,
        )

    def val_dataloader(self) -> DataLoader:
        assert self.val_ds is not None
        sampler = FrameBudgetBatchSampler(
            self.val_ds.lengths, max_frames=self.max_frames_per_batch, shuffle=False, seed=self.seed
        )
        return DataLoader(
            self.val_ds,
            batch_sampler=sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.num_workers > 0,
            collate_fn=collate_episodes,
        )
