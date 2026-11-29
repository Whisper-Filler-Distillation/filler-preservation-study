#!/usr/bin/env python3
"""Download selected AMI Parquet shards from the Hugging Face Hub.

The default is a dry run for the cleaner IHM test split. Pass --download to
transfer files. Download all IHM splits if AMI becomes the primary fallback:

    python scripts/00_download_ami.py \
        --splits train validation test --download
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPOSITORY = "edinburghcstr/ami"
CONFIGS = ("ihm", "sdm")
SPLITS = ("train", "validation", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download selected edinburghcstr/ami Parquet shards. The command "
            "is a size-only dry run unless --download is supplied."
        )
    )
    parser.add_argument(
        "--config",
        choices=(*CONFIGS, "both"),
        default="ihm",
        help="AMI microphone configuration (default: ihm).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=SPLITS,
        default=["test"],
        help="Dataset splits to include (default: test).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw/ami"),
        help="Local dataset directory (default: data/raw/ami).",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Hugging Face dataset revision or commit (default: main).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Maximum concurrent downloads (default: 4).",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Actually download files. Without this flag, only show sizes.",
    )
    return parser.parse_args()


def selected_patterns(config: str, splits: list[str]) -> list[str]:
    configs = CONFIGS if config == "both" else (config,)
    return [f"{name}/{split}-*.parquet" for name in configs for split in splits]


def require_hf_cli() -> str:
    executable = shutil.which("hf")
    if executable is None:
        raise SystemExit(
            "The Hugging Face CLI `hf` is required.\n"
            "Install it with: curl -LsSf https://hf.co/cli/install.sh | bash -s"
        )
    return executable


def build_command(args: argparse.Namespace, patterns: list[str]) -> list[str]:
    command = [
        require_hf_cli(),
        "download",
        REPOSITORY,
        "--type",
        "dataset",
        "--revision",
        args.revision,
        "--max-workers",
        str(args.max_workers),
    ]
    for pattern in patterns:
        command.extend(["--include", pattern])

    if args.download:
        command.extend(["--local-dir", str(args.output_dir)])
    else:
        command.extend(["--dry-run", "--format", "json"])
    return command


def write_manifest(
    output_dir: Path, args: argparse.Namespace, patterns: list[str]
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": REPOSITORY,
        "revision": args.revision,
        "config": args.config,
        "splits": args.splits,
        "include_patterns": patterns,
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "note": (
            "Displayed AMI transcripts preserve UM/UH/HMM. Use the project's "
            "frozen filler scorer, not the Kaldi english.glm."
        ),
    }
    (output_dir / "download_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    args = parse_args()
    if args.max_workers < 1:
        raise SystemExit("--max-workers must be at least 1")

    patterns = selected_patterns(args.config, args.splits)
    command = build_command(args, patterns)

    mode = "DOWNLOADING" if args.download else "DRY RUN"
    print(f"[{mode}] {REPOSITORY}")
    print("Selected files:")
    for pattern in patterns:
        print(f"  - {pattern}")

    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        print(
            "\nHugging Face CLI failed while querying AMI.\n"
            "If files already exist under data/raw/ami/, you can continue without\n"
            "re-downloading. Common causes: network/proxy blocks or missing auth.\n"
            f"Command exit code: {result.returncode}",
            file=sys.stderr,
        )
        return result.returncode

    if args.download:
        write_manifest(args.output_dir, args, patterns)
        print(f"\nAMI files saved under: {args.output_dir.resolve()}")
        print("Manifest: download_manifest.json")
    else:
        print("\nNo files were downloaded. Add --download to transfer them.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
