#!/usr/bin/env python3
"""Validate canonical skills and synchronize Cursor/Claude adapter copies."""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_ROOT = PROJECT_ROOT / "agent-skills"
TARGET_ROOTS = (
    PROJECT_ROOT / ".cursor" / "skills",
    PROJECT_ROOT / ".claude" / "skills",
)
NAME_PATTERN = re.compile(r"^[a-z0-9-]{1,64}$")
LINK_PATTERN = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate canonical skills and synchronize agent adapters."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Write adapter copies.")
    mode.add_argument("--check", action="store_true", help="Check adapter drift.")
    return parser.parse_args()


def skill_directories() -> list[Path]:
    return sorted(
        path.parent for path in CANONICAL_ROOT.glob("*/SKILL.md") if path.is_file()
    )


def frontmatter(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise ValueError("missing opening YAML frontmatter")
    try:
        _, metadata_text, _ = text.split("---", 2)
        metadata = yaml.safe_load(metadata_text)
    except (ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"invalid YAML frontmatter: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError("frontmatter must be a mapping")
    return metadata


def validate_skill(skill_dir: Path) -> list[str]:
    errors: list[str] = []
    path = skill_dir / "SKILL.md"
    text = path.read_text(encoding="utf-8")
    line_count = len(text.splitlines())
    if line_count > 500:
        errors.append(f"{path}: {line_count} lines exceeds 500")

    try:
        metadata = frontmatter(path)
    except ValueError as exc:
        return [f"{path}: {exc}"]

    name = metadata.get("name")
    description = metadata.get("description")
    if not isinstance(name, str) or not NAME_PATTERN.fullmatch(name):
        errors.append(f"{path}: invalid name {name!r}")
    elif name != skill_dir.name:
        errors.append(f"{path}: name must match directory {skill_dir.name!r}")
    if not isinstance(description, str) or not description.strip():
        errors.append(f"{path}: description must be non-empty")
    elif len(description) > 1024:
        errors.append(f"{path}: description exceeds 1024 characters")

    for link in LINK_PATTERN.findall(text):
        if link.startswith(("http://", "https://", "#")):
            continue
        link_path = Path(link)
        if link_path.is_absolute() or ".." in link_path.parts:
            errors.append(f"{path}: reference must stay inside skill directory: {link}")
            continue
        if len(link_path.parts) != 1:
            errors.append(f"{path}: references must be one level deep: {link}")
        if not (skill_dir / link_path).is_file():
            errors.append(f"{path}: broken reference: {link}")
    return errors


def relative_files(directory: Path) -> list[Path]:
    return sorted(
        path.relative_to(directory)
        for path in directory.rglob("*")
        if path.is_file()
    )


def compare_skill(source: Path, target: Path) -> list[str]:
    if not target.is_dir():
        return [f"missing adapter: {target}"]
    source_files = relative_files(source)
    target_files = relative_files(target)
    errors: list[str] = []
    if source_files != target_files:
        errors.append(f"adapter file list differs: {target}")
        return errors
    for relative in source_files:
        if (source / relative).read_bytes() != (target / relative).read_bytes():
            errors.append(f"adapter drift: {target / relative}")
    return errors


def synchronize(skills: list[Path]) -> None:
    for target_root in TARGET_ROOTS:
        target_root.mkdir(parents=True, exist_ok=True)
        for skill in skills:
            destination = target_root / skill.name
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(skill, destination)


def main() -> int:
    args = parse_args()
    skills = skill_directories()
    if not skills:
        print("No canonical skills found.", file=sys.stderr)
        return 1

    errors = [
        error for skill in skills for error in validate_skill(skill)
    ]
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1

    if args.write:
        synchronize(skills)

    drift = [
        error
        for target_root in TARGET_ROOTS
        for skill in skills
        for error in compare_skill(skill, target_root / skill.name)
    ]
    if drift:
        for error in drift:
            print(f"ERROR: {error}", file=sys.stderr)
        print("Run with --write to synchronize adapters.", file=sys.stderr)
        return 1

    print(
        f"OK: {len(skills)} skills validated across "
        f"{len(TARGET_ROOTS)} adapter roots."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
