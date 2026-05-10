#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "datasets>=2.18",
#     "huggingface_hub>=0.23",
#     "numpy>=1.26",
#     "pandas>=2.0",
#     "pyarrow>=14.0",
#     "tqdm>=4.66",
# ]
# ///
"""Prepare AbstractTTS/PODCAST for the Whisper-to-VAD calibration pipeline.

Downloads the dataset (149k MSP-Podcast clips with native V/A/D + 16 emotion
soft-labels), builds episode-disjoint train/val/test splits, normalizes V/A/D
to [-1, +1], and writes a manifest parquet that 01_extract_whisper_embeddings.py
consumes.

LICENSE NOTE: This dataset is a re-upload of MSP-Podcast clips. The calibration
README §Datasets documents a Phase-5 pivot to commercial-clean alternatives
(EmoVoice-DB + CREMA-D). MSP-Podcast remains acceptable for research-scope
training; verify upstream UTD license terms before any commercial deployment.

Outputs (under --out-dir, default data/msp_podcast/):
    manifest.parquet    one row per clip: file, episode_id, split,
                        {valence,arousal,dominance}_{raw,norm}, 16 emotions,
                        transcription, gender, acoustic features
    normalization.json  per-axis observed min/max used for [-1, +1] mapping
    splits.json         episode IDs per split (audit / reproducibility)

Usage:
    uv run scripts/00_prepare_msp_podcast.py
    uv run scripts/00_prepare_msp_podcast.py --limit 1000      # smoke test
    uv run scripts/00_prepare_msp_podcast.py --out-dir data/msp_podcast
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset

DATASET_NAME = "AbstractTTS/PODCAST"
# Filenames seen in AbstractTTS/PODCAST come in two shapes:
#   MSP-PODCAST_PPPP_SSSS.wav             (3-segment, original MSP-Podcast)
#   MSP-PODCAST_PPPP_SSSS_NNNN.wav        (4-segment, AbstractTTS re-segmentation)
# In both cases PPPP is the podcast/episode number — the most conservative
# group key for a speaker-disjoint split given no explicit speaker labels.
EPISODE_RE = re.compile(r"^MSP-PODCAST_(\d+)(?:_\d+){1,3}\.wav$")

EMOTION_COLS = [
    "angry", "frustrated", "annoyed", "disappointed", "sad", "disgust",
    "depressed", "contempt", "confused", "concerned", "fear", "neutral",
    "surprise", "amused", "excited", "happy",
]
ACOUSTIC_COLS = ["speaking_rate", "pitch_mean", "pitch_std", "rms", "relative_db"]


def parse_episode(filename: str) -> str:
    match = EPISODE_RE.match(filename)
    if not match:
        raise ValueError(f"Unexpected filename format: {filename!r}")
    return match.group(1)


def split_episodes(
    episodes: list[str],
    ratios: tuple[float, float, float],
    seed: int,
) -> dict[str, set[str]]:
    """Episode-disjoint 3-way split. Determinstic given seed."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1.0, got {ratios} = {sum(ratios)}")
    rng = np.random.default_rng(seed)
    unique = sorted(set(episodes))
    rng.shuffle(unique)
    n = len(unique)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    return {
        "train": set(unique[:n_train]),
        "val": set(unique[n_train : n_train + n_val]),
        "test": set(unique[n_train + n_val :]),
    }


def normalize(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (2.0 * (values - lo) / (hi - lo) - 1.0).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", type=Path, default=Path("data/msp_podcast"))
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="HF datasets cache dir (default: ~/.cache/huggingface)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit rows for smoke testing (default: full 149k)",
    )
    args = parser.parse_args()

    test_ratio = 1.0 - args.train_ratio - args.val_ratio
    if test_ratio < 0:
        parser.error("train-ratio + val-ratio must be <= 1.0")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading {DATASET_NAME} (full metadata; audio decoded lazily)")
    ds = load_dataset(
        DATASET_NAME,
        split="train",
        cache_dir=str(args.cache_dir) if args.cache_dir else None,
    )
    # Drop the heavy audio column from the in-memory view; downstream scripts
    # re-load the dataset and iterate audio on demand.
    if "audio" in ds.column_names:
        ds = ds.remove_columns("audio")
    if args.limit:
        ds = ds.select(range(args.limit))
    n = len(ds)
    print(f"      Loaded {n:,} rows")

    print("[2/4] Parsing episode IDs and building disjoint splits")
    files: list[str] = ds["file"]
    episodes = [parse_episode(f) for f in files]
    splits = split_episodes(
        episodes, (args.train_ratio, args.val_ratio, test_ratio), args.seed
    )
    n_train_ep, n_val_ep, n_test_ep = (
        len(splits["train"]),
        len(splits["val"]),
        len(splits["test"]),
    )
    print(
        f"      Episodes: train={n_train_ep}, val={n_val_ep}, test={n_test_ep}"
        f" (total={n_train_ep + n_val_ep + n_test_ep})"
    )

    def split_for(ep: str) -> str:
        if ep in splits["train"]:
            return "train"
        if ep in splits["val"]:
            return "val"
        return "test"

    print("[3/4] Computing V/A/D normalization (observed-range linear map)")
    val = np.asarray(ds["EmoVal"], dtype=np.float32)
    aro = np.asarray(ds["EmoAct"], dtype=np.float32)
    dom = np.asarray(ds["EmoDom"], dtype=np.float32)
    norm_params = {
        "valence": {"min": float(val.min()), "max": float(val.max())},
        "arousal": {"min": float(aro.min()), "max": float(aro.max())},
        "dominance": {"min": float(dom.min()), "max": float(dom.max())},
        "target_range": [-1.0, 1.0],
    }
    for axis, stats in norm_params.items():
        if axis == "target_range":
            continue
        print(f"      {axis:9s} raw=[{stats['min']:.3f}, {stats['max']:.3f}]")

    print("[4/4] Writing manifest")
    out: dict = {
        "file": files,
        "episode_id": episodes,
        "split": [split_for(e) for e in episodes],
        "valence_raw": val,
        "arousal_raw": aro,
        "dominance_raw": dom,
        "valence_norm": normalize(val, norm_params["valence"]["min"], norm_params["valence"]["max"]),
        "arousal_norm": normalize(aro, norm_params["arousal"]["min"], norm_params["arousal"]["max"]),
        "dominance_norm": normalize(dom, norm_params["dominance"]["min"], norm_params["dominance"]["max"]),
        "major_emotion": ds["major_emotion"],
        "gender": ds["gender"],
        "transcription": ds["transcription"],
    }
    for col in EMOTION_COLS:
        out[col] = np.asarray(ds[col], dtype=np.float32)
    for col in ACOUSTIC_COLS:
        out[col] = np.asarray(ds[col], dtype=np.float32)

    df = pd.DataFrame(out)

    # Defensive dedupe by file (uniqueness is implied but not contractual).
    before = len(df)
    df = df.drop_duplicates(subset="file", keep="first")
    if len(df) < before:
        print(f"      Dropped {before - len(df)} duplicate file rows")

    manifest_path = args.out_dir / "manifest.parquet"
    df.to_parquet(manifest_path, index=False, engine="pyarrow")
    print(f"      {manifest_path} ({len(df):,} rows, {manifest_path.stat().st_size / 1e6:.1f} MB)")

    norm_path = args.out_dir / "normalization.json"
    norm_path.write_text(json.dumps(norm_params, indent=2) + "\n")
    print(f"      {norm_path}")

    splits_path = args.out_dir / "splits.json"
    splits_path.write_text(
        json.dumps({k: sorted(v) for k, v in splits.items()}, indent=2) + "\n"
    )
    print(f"      {splits_path}")

    print("\nSplit summary (clips × episodes):")
    for name in ("train", "val", "test"):
        mask = df["split"] == name
        n_clips = int(mask.sum())
        n_eps = int(df.loc[mask, "episode_id"].nunique())
        share = 100.0 * n_clips / len(df) if len(df) else 0.0
        print(f"  {name:5s} {n_clips:7,} clips  {n_eps:5,} episodes  ({share:5.2f}%)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
