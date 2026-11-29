#!/usr/bin/env python3
"""Build a balanced Dev-only VoxMM sample set for the project website.

Official Test IDs are counted only through the split file and are never used
to load transcripts. Generated JSON is written under ignored artifacts/site/.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DROP = PROJECT_ROOT / "data" / "raw" / "large-dataset"
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts" / "site" / "voxmm_dev_samples.json"
HTML_PATH = PROJECT_ROOT / "project-introduction.html"

CURLY_RE = re.compile(r"\{([^{}]+)\}")
ANGLE_RE = re.compile(r"<([^<>]+)>")
WORD_RE = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)?")
PUBLIC_FIELDS = (
    "domain",
    "speaker",
    "speakerGender",
    "speakerType",
    "text",
    "labels",
    "hasFiller",
    "hasDisfluency",
    "duration",
    "onScreen",
    "overlapSeconds",
    "faceTracks",
)


def load_interjections(path: Path) -> set[str]:
    return {
        line.strip().lower()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def candidate_from_segment(
    *,
    domain: str,
    video_id: str,
    segment: dict,
    speaker: dict,
    interjections: set[str],
) -> dict | None:
    text = segment["text"]
    labels = [
        token.lower()
        for token in CURLY_RE.findall(text)
        if token.lower() in interjections
    ]
    disfluencies = ANGLE_RE.findall(text)
    words = WORD_RE.findall(text)
    duration = round(segment["end"] - segment["start"], 2)
    if not (4 <= len(words) <= 28 and 0.8 <= duration <= 12):
        return None
    if "(inaudible)" in text:
        return None

    tracks = segment.get("face_track") or []
    item = {
        "id": f"{domain.lower()}-{video_id}-{segment['segment_index']}",
        "domain": domain,
        "speaker": segment["speaker_id"],
        "speakerGender": speaker.get("gender", "Unknown"),
        "speakerType": speaker.get("type", "Unknown"),
        "text": text,
        "labels": sorted(set(labels)),
        "hasFiller": bool(labels),
        "hasDisfluency": bool(disfluencies),
        "duration": duration,
        "onScreen": bool(segment.get("on-screen")),
        "overlapSeconds": round(segment.get("overlapped_duration", 0), 2),
        "faceTracks": [
            track.get("index")
            for track in tracks
            if track.get("index") is not None
        ],
        "isClean": not labels and not re.search(r"[{}<>!*()]", text),
    }
    if labels or item["isClean"]:
        return item
    return None


def build_samples(drop: Path) -> tuple[list[dict], dict]:
    interjections = load_interjections(drop / "vmm_interjection_list.txt")
    with ZipFile(drop / "vmm_split.zip") as splits:
        dev_ids = [
            line.strip()
            for line in splits.read("split/train.txt").decode().splitlines()
            if line.strip()
        ]
        test_ids = [
            line.strip()
            for line in splits.read("split/test.txt").decode().splitlines()
            if line.strip()
        ]

    by_domain: dict[str, list[dict]] = defaultdict(list)
    with ZipFile(drop / "vmm_metadata.zip") as metadata:
        for video_id in dev_ids:
            record = json.loads(metadata.read(f"metadata/{video_id}.json"))
            domain = record["video_infos"]["category"].title()
            for segment in record["segments"]:
                item = candidate_from_segment(
                    domain=domain,
                    video_id=video_id,
                    segment=segment,
                    speaker=record["speaker_infos"].get(
                        segment["speaker_id"], {}
                    ),
                    interjections=interjections,
                )
                if item is not None:
                    by_domain[domain].append(item)

    selected: list[dict] = []
    selected_ids: set[str] = set()

    def add(item: dict) -> None:
        if item["id"] not in selected_ids:
            selected.append(item)
            selected_ids.add(item["id"])

    for domain in sorted(by_domain):
        fillers = [item for item in by_domain[domain] if item["hasFiller"]]
        clean = [item for item in by_domain[domain] if item["isClean"]]
        used_labels: set[str] = set()
        for _ in range(3):
            remaining = [
                item for item in fillers if item["id"] not in selected_ids
            ]
            if not remaining:
                break
            choice = min(
                remaining,
                key=lambda item: (
                    -len(set(item["labels"]) - used_labels),
                    abs(len(WORD_RE.findall(item["text"])) - 12),
                    item["id"],
                ),
            )
            add(choice)
            used_labels.update(choice["labels"])
        for item in sorted(
            clean,
            key=lambda row: (abs(len(WORD_RE.findall(row["text"])) - 12), row["id"]),
        )[:2]:
            add(item)

    targets = [
        "uhh",
        "umm",
        "hmm",
        "mhm",
        "erm",
        "er",
        "mm",
        "yeah",
        "oh",
        "ahh",
        "wow",
    ]
    counts = Counter(label for item in selected for label in item["labels"])
    all_items = [item for items in by_domain.values() for item in items]
    for label in targets:
        candidates = [
            item
            for item in all_items
            if label in item["labels"] and item["id"] not in selected_ids
        ]
        for item in sorted(
            candidates,
            key=lambda row: (abs(len(WORD_RE.findall(row["text"])) - 12), row["id"]),
        ):
            if counts[label] >= 2:
                break
            add(item)
            counts.update(item["labels"])

    selected.sort(
        key=lambda item: (
            item["domain"],
            not item["hasFiller"],
            item["speaker"],
            item["id"],
        )
    )
    provenance = {
        "split": "development_only",
        "dev_video_ids": len(dev_ids),
        "test_video_ids_counted_only": len(test_ids),
        "test_transcripts_inspected": False,
        "sample_count": len(selected),
        "selection": (
            "Balanced Dev sample across domains with filler-containing and "
            "clean utterances; not the full corpus."
        ),
    }
    return selected, provenance


def write_json(samples: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    public = [{key: sample[key] for key in PUBLIC_FIELDS} for sample in samples]
    output.write_text(
        json.dumps(public, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def embed_html(samples: list[dict], html_path: Path) -> None:
    public = [{key: sample[key] for key in PUBLIC_FIELDS} for sample in samples]
    payload = json.dumps(public, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("<", r"\u003c")
    html = html_path.read_text(encoding="utf-8")
    pattern_start = '<script type="application/json" id="voxmm-samples">'
    start = html.find(pattern_start)
    if start < 0:
        raise SystemExit("voxmm-samples script tag not found in HTML")
    content_start = start + len(pattern_start)
    end = html.find("</script>", content_start)
    if end < 0:
        raise SystemExit("voxmm-samples script end tag not found")
    updated = html[:content_start] + payload + html[end:]
    html_path.write_text(updated, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drop", type=Path, default=DEFAULT_DROP)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--embed-html",
        action="store_true",
        help="Replace the embedded JSON block in project-introduction.html",
    )
    args = parser.parse_args()

    samples, provenance = build_samples(args.drop)
    write_json(samples, args.output)
    if args.embed_html:
        embed_html(samples, HTML_PATH)

    print(json.dumps(provenance, indent=2))
    print(f"Wrote {len(samples)} Dev-only samples to {args.output}")
    if args.embed_html:
        print(f"Embedded samples into {HTML_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
