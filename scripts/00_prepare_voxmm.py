#!/usr/bin/env python3
"""Validate authorized VoxMM metadata and optionally fetch source audio.

VoxMM does not distribute source media. Request the metadata archive from the
official project page, then run this script against that archive. Audio
downloads are deliberately opt-in and use only URLs present in the authorized
metadata.

Examples:
    # Extract and audit metadata; does not download media.
    python scripts/00_prepare_voxmm.py --archive ~/Downloads/VoxMM.zip

    # Fetch 16 kHz mono WAV files after checking source-video usage rights.
    python scripts/00_prepare_voxmm.py --download-audio \
        --acknowledge-source-rights
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

OFFICIAL_DATASET_PAGE = "https://mm.kaist.ac.kr/projects/voxmm/"
SUPPORTED_METADATA_PREFIX = "1.0."
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}


@dataclass(frozen=True)
class VideoRecord:
    video_id: str
    metadata_path: Path
    url: str | None
    metadata_version: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract and audit an authorized VoxMM metadata archive. Source "
            "audio downloading is optional and disabled by default."
        )
    )
    parser.add_argument(
        "--archive",
        type=Path,
        help="Authorized VoxMM .zip, .tar, .tar.gz, .tgz, or .tar.xz archive.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/raw/voxmm"),
        help="Extraction/dataset directory (default: data/raw/voxmm).",
    )
    parser.add_argument(
        "--download-audio",
        action="store_true",
        help="Download source audio URLs found in official metadata.",
    )
    parser.add_argument(
        "--acknowledge-source-rights",
        action="store_true",
        help=(
            "Confirm that source-video copyright/terms have been checked. "
            "Required with --download-audio."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Process at most N metadata records (useful for a pilot).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="CSV report path (default: <dataset-root>/download_report.csv).",
    )
    return parser.parse_args()


def _safe_destination(root: Path, member_name: str) -> Path:
    destination = (root / member_name).resolve()
    try:
        destination.relative_to(root.resolve())
    except ValueError as exc:
        raise SystemExit(f"Unsafe archive path rejected: {member_name}") from exc
    return destination


def safe_extract(archive: Path, destination: Path) -> None:
    if not archive.is_file():
        raise SystemExit(f"Archive does not exist: {archive}")

    destination.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as handle:
            for member in handle.infolist():
                _safe_destination(destination, member.filename)
            handle.extractall(destination)
        return

    if name.endswith((".tar", ".tar.gz", ".tgz", ".tar.xz", ".txz")):
        with tarfile.open(archive) as handle:
            for member in handle.getmembers():
                _safe_destination(destination, member.name)
            handle.extractall(destination, filter="data")
        return

    raise SystemExit(
        "Unsupported archive type. Expected .zip, .tar, .tar.gz, .tgz, "
        ".tar.xz, or .txz."
    )


def find_dataset_root(root: Path) -> Path:
    if (root / "metadata").is_dir():
        return root

    candidates = sorted(
        parent.parent
        for parent in root.glob("*/metadata")
        if parent.is_dir()
    )
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise SystemExit(
            f"No metadata/ directory found under {root.resolve()}.\n"
            f"Request the official VoxMM archive at {OFFICIAL_DATASET_PAGE}"
        )
    raise SystemExit(
        "Multiple VoxMM-like directories found; pass --root pointing to the "
        "one that directly contains metadata/."
    )


def walk_strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from walk_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk_strings(child)


def is_http_url(value: str) -> bool:
    parsed = urlparse(value.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def choose_source_url(metadata: dict[str, Any]) -> str | None:
    urls = [value.strip() for value in walk_strings(metadata) if is_http_url(value)]
    if not urls:
        return None

    for url in urls:
        host = urlparse(url).netloc.lower()
        if host in YOUTUBE_HOSTS or host.endswith(".youtube.com"):
            return url
    return urls[0]


def clean_video_id(metadata: dict[str, Any], metadata_path: Path) -> str:
    video_infos = metadata.get("video_infos")
    candidate = (
        video_infos.get("file_name")
        if isinstance(video_infos, dict)
        else None
    )
    raw = str(candidate or metadata_path.stem)
    name = Path(raw).name
    for suffix in (".mp4", ".mkv", ".webm", ".wav"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    if not cleaned:
        raise ValueError(f"Could not derive a safe video ID from {metadata_path}")
    return cleaned


def load_records(dataset_root: Path) -> list[VideoRecord]:
    records: list[VideoRecord] = []
    seen_ids: set[str] = set()
    metadata_files = sorted((dataset_root / "metadata").glob("*.json"))
    if not metadata_files:
        raise SystemExit("metadata/ exists but contains no JSON files.")

    for path in metadata_files:
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                raise ValueError("top-level JSON value is not an object")
            video_id = clean_video_id(metadata, path)
            version = str(metadata.get("metadata_version", "unknown"))
            if video_id in seen_ids:
                raise ValueError(f"duplicate video ID: {video_id}")
            seen_ids.add(video_id)
            records.append(
                VideoRecord(
                    video_id=video_id,
                    metadata_path=path,
                    url=choose_source_url(metadata),
                    metadata_version=version,
                )
            )
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise SystemExit(f"Invalid metadata file {path}: {exc}") from exc
    return records


def require_media_tools() -> tuple[str, str]:
    yt_dlp = shutil.which("yt-dlp")
    ffmpeg = shutil.which("ffmpeg")
    missing = [
        name
        for name, executable in (("yt-dlp", yt_dlp), ("ffmpeg", ffmpeg))
        if executable is None
    ]
    if missing:
        raise SystemExit(
            "Missing required media tools: "
            + ", ".join(missing)
            + "\nInstall yt-dlp in the Python environment and ffmpeg with "
            "your operating-system package manager."
        )
    return yt_dlp, ffmpeg


def existing_wav(wav_dir: Path, video_id: str) -> Path | None:
    path = wav_dir / f"{video_id}.wav"
    return path if path.is_file() and path.stat().st_size > 0 else None


def download_one(yt_dlp: str, record: VideoRecord, wav_dir: Path) -> tuple[str, str]:
    if record.url is None:
        return "missing_url", "No source URL found in metadata"

    present = existing_wav(wav_dir, record.video_id)
    if present:
        return "existing", str(present)

    output_template = str(wav_dir / f"{record.video_id}.%(ext)s")
    command = [
        yt_dlp,
        "--no-playlist",
        "--continue",
        "--no-overwrites",
        "--extract-audio",
        "--audio-format",
        "wav",
        "--audio-quality",
        "0",
        "--postprocessor-args",
        "ffmpeg:-ar 16000 -ac 1",
        "--output",
        output_template,
        record.url,
    ]
    result = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    wav = existing_wav(wav_dir, record.video_id)
    if result.returncode == 0 and wav is not None:
        return "downloaded", str(wav)

    message = " ".join(result.stdout.strip().split())
    return "failed", message[-1000:] or f"yt-dlp exited {result.returncode}"


def audit_without_download(
    records: list[VideoRecord], wav_dir: Path
) -> list[tuple[VideoRecord, str, str]]:
    rows = []
    for record in records:
        wav = existing_wav(wav_dir, record.video_id)
        if wav:
            rows.append((record, "existing", str(wav)))
        elif record.url:
            rows.append((record, "ready", "Source URL found; not downloaded"))
        else:
            rows.append((record, "missing_url", "No source URL found in metadata"))
    return rows


def write_report(
    path: Path, rows: list[tuple[VideoRecord, str, str]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["video_id", "metadata_version", "source_url", "status", "detail"]
        )
        for record, status, detail in rows:
            writer.writerow(
                [
                    record.video_id,
                    record.metadata_version,
                    record.url or "",
                    status,
                    detail,
                ]
            )


def write_manifest(
    dataset_root: Path,
    records: list[VideoRecord],
    rows: list[tuple[VideoRecord, str, str]],
) -> None:
    counts: dict[str, int] = {}
    for _, status, _ in rows:
        counts[status] = counts.get(status, 0) + 1

    usable = counts.get("existing", 0) + counts.get("downloaded", 0)
    manifest = {
        "dataset": "VoxMM",
        "official_page": OFFICIAL_DATASET_PAGE,
        "audited_at_utc": datetime.now(UTC).isoformat(),
        "metadata_files": len(records),
        "metadata_versions": sorted({record.metadata_version for record in records}),
        "status_counts": counts,
        "usable_audio_files": usable,
        "usable_audio_rate": usable / len(records) if records else 0.0,
        "warning": (
            "Metadata is CC BY 4.0; source-media copyright remains with its "
            "owners. Do not redistribute downloaded source media."
        ),
    }
    (dataset_root / "data_audit.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")
    if args.download_audio and not args.acknowledge_source_rights:
        raise SystemExit(
            "--download-audio requires --acknowledge-source-rights. VoxMM "
            "metadata is CC BY 4.0, but source-media copyright remains with "
            "the original owners."
        )

    if args.archive:
        # Do not unpack over a previously recognized dataset on reruns.
        has_metadata = (args.root / "metadata").is_dir() or any(
            args.root.glob("*/metadata")
        )
        if has_metadata:
            print(f"Metadata already present under {args.root}; skipping extraction.")
        else:
            print(f"Extracting {args.archive} to {args.root} ...")
            safe_extract(args.archive, args.root)

    dataset_root = find_dataset_root(args.root)
    records = load_records(dataset_root)
    if args.limit:
        records = records[: args.limit]

    versions = sorted({record.metadata_version for record in records})
    unexpected = [
        version
        for version in versions
        if not version.startswith(SUPPORTED_METADATA_PREFIX)
    ]
    if unexpected:
        print(
            "WARNING: expected VoxMM metadata v1.0.x; found "
            + ", ".join(unexpected),
            file=sys.stderr,
        )

    wav_dir = dataset_root / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    if args.download_audio:
        yt_dlp, _ = require_media_tools()
        rows = []
        total = len(records)
        for index, record in enumerate(records, start=1):
            print(f"[{index}/{total}] {record.video_id}")
            status, detail = download_one(yt_dlp, record, wav_dir)
            rows.append((record, status, detail))
            print(f"  {status}")
    else:
        rows = audit_without_download(records, wav_dir)

    report_path = args.report or dataset_root / "download_report.csv"
    write_report(report_path, rows)
    write_manifest(dataset_root, records, rows)

    counts: dict[str, int] = {}
    for _, status, _ in rows:
        counts[status] = counts.get(status, 0) + 1
    usable = counts.get("existing", 0) + counts.get("downloaded", 0)
    print(f"\nMetadata records: {len(records)}")
    print(f"Metadata versions: {', '.join(versions)}")
    print(f"Source URLs found: {sum(record.url is not None for record in records)}")
    print(f"Usable WAV files: {usable}/{len(records)}")
    print(f"Report: {report_path.resolve()}")
    print(f"Audit: {(dataset_root / 'data_audit.json').resolve()}")
    if not args.download_audio:
        print("\nAudit only: no media was downloaded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
