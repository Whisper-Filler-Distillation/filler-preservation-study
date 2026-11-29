"""Video-level stratified train/validation splits for VoxMM development data."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

from whisper_filler_distill.data.references import DEFAULT_FILLERS, build_reference_pair


class UtteranceLevelSplitError(ValueError):
    """Raised when a caller attempts an utterance-level split."""


@dataclass(frozen=True)
class VideoStats:
    video_id: str
    domain: str
    filler_rate: float
    segment_count: int
    utterance_seconds: float


def refuse_utterance_level_split(unit: str) -> None:
    if unit.strip().lower() in {"utterance", "segment", "example"}:
        raise UtteranceLevelSplitError(
            "VoxMM must be split by video, never by utterance/segment"
        )


def _stable_rank(seed: int, *parts: str) -> str:
    payload = ":".join([str(seed), *parts])
    return hashlib.sha256(payload.encode()).hexdigest()


def load_dev_video_stats(drop: Path) -> list[VideoStats]:
    with ZipFile(drop / "vmm_split.zip") as splits:
        dev_ids = [
            line.strip()
            for line in splits.read("split/train.txt").decode().splitlines()
            if line.strip()
        ]
        test_ids = {
            line.strip()
            for line in splits.read("split/test.txt").decode().splitlines()
            if line.strip()
        }
    overlap = set(dev_ids) & test_ids
    if overlap:
        raise ValueError(f"Development and Test video IDs overlap: {sorted(overlap)[:5]}")

    stats: list[VideoStats] = []
    with ZipFile(drop / "vmm_metadata.zip") as metadata:
        for video_id in dev_ids:
            record = json.loads(metadata.read(f"metadata/{video_id}.json"))
            domain = str(record["video_infos"]["category"]).title()
            filler_tokens = 0
            word_tokens = 0
            for segment in record["segments"]:
                pair = build_reference_pair(segment["text"], DEFAULT_FILLERS)
                word_tokens += len(pair.verbatim_ref.split())
                filler_tokens += len(pair.spoken_fillers)
            rate = filler_tokens / word_tokens if word_tokens else 0.0
            stats.append(
                VideoStats(
                    video_id=video_id,
                    domain=domain,
                    filler_rate=rate,
                    segment_count=len(record["segments"]),
                    utterance_seconds=float(record["statistics"]["utterance_duration"]),
                )
            )
    return stats


def stratified_video_split(
    videos: list[VideoStats],
    *,
    seed: int = 640,
    validation_fraction: float = 0.1,
) -> tuple[list[str], list[str]]:
    """Split by video, stratified by domain and filler-rate tertile."""
    refuse_utterance_level_split("video")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")

    by_domain: dict[str, list[VideoStats]] = defaultdict(list)
    for video in videos:
        by_domain[video.domain].append(video)

    train: list[str] = []
    validation: list[str] = []

    for domain in sorted(by_domain):
        ranked = sorted(by_domain[domain], key=lambda item: (item.filler_rate, item.video_id))
        n = len(ranked)
        # Assign each video a filler-rate tertile within its domain.
        buckets: dict[int, list[VideoStats]] = defaultdict(list)
        for index, video in enumerate(ranked):
            tertile = min(2, (index * 3) // max(n, 1))
            buckets[tertile].append(video)

        domain_train: list[str] = []
        domain_val: list[str] = []
        for tertile in sorted(buckets):
            members = sorted(
                buckets[tertile],
                key=lambda item: (_stable_rank(seed, domain, str(tertile), item.video_id), item.video_id),
            )
            if not members:
                continue
            # Target validation count for this bucket.
            target_val = max(1, round(len(members) * validation_fraction)) if len(members) >= 5 else (
                1 if len(members) >= 2 and tertile == 0 else 0
            )
            target_val = min(target_val, len(members) - (1 if len(members) > 1 else 0))
            domain_val.extend(video.video_id for video in members[:target_val])
            domain_train.extend(video.video_id for video in members[target_val:])

        if n >= 2 and not domain_val:
            move = sorted(domain_train, key=lambda vid: _stable_rank(seed, "repair-val", vid))[0]
            domain_train.remove(move)
            domain_val.append(move)
        if n >= 2 and not domain_train:
            move = sorted(domain_val, key=lambda vid: _stable_rank(seed, "repair-train", vid))[0]
            domain_val.remove(move)
            domain_train.append(move)

        train.extend(domain_train)
        validation.extend(domain_val)

    train_set, val_set = set(train), set(validation)
    if train_set & val_set:
        raise ValueError("Train and validation video overlap")
    expected = {video.video_id for video in videos}
    if train_set | val_set != expected:
        raise ValueError("Split does not cover all development videos")
    return sorted(train_set), sorted(val_set)
