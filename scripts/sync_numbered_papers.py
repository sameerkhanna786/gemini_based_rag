#!/usr/bin/env python3
"""Create canonical numbered PDF files and the numbered corpus view."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _load_aliases(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        {
            "source_id": str(item["source_id"]),
            "source_file": str(item["source_file"]),
        }
        for item in data
    ]


def sync_numbered_papers(
    *,
    paper_dir: Path,
    alias_path: Path,
    numbered_dir: Path,
    overwrite: bool = False,
) -> dict[str, object]:
    paper_dir.mkdir(parents=True, exist_ok=True)
    numbered_dir.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    missing_alias_sources: list[str] = []
    for alias in _load_aliases(alias_path):
        source_id = alias["source_id"]
        source = paper_dir / alias["source_file"]
        destination = paper_dir / f"{source_id}.pdf"
        if not source.exists():
            missing_alias_sources.append(source_id)
            continue
        if destination.exists() and not overwrite:
            continue
        shutil.copy2(source, destination)
        copied.append(source_id)

    for existing in numbered_dir.glob("REF_*.pdf"):
        existing.unlink()

    linked: list[str] = []
    for pdf_path in sorted(paper_dir.glob("REF_*.pdf")):
        link_path = numbered_dir / pdf_path.name
        target = Path("..") / pdf_path.name
        link_path.symlink_to(target)
        linked.append(pdf_path.stem)

    return {
        "paper_dir": str(paper_dir),
        "alias_path": str(alias_path),
        "numbered_dir": str(numbered_dir),
        "copied": copied,
        "missing_alias_sources": missing_alias_sources,
        "linked": linked,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-dir", default="papers")
    parser.add_argument("--alias-path", default="data/pdf_aliases.json")
    parser.add_argument("--numbered-dir", default="papers/numbered")
    parser.add_argument("--report", default="data/pdf_sync_report.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    report = sync_numbered_papers(
        paper_dir=Path(args.paper_dir),
        alias_path=Path(args.alias_path),
        numbered_dir=Path(args.numbered_dir),
        overwrite=args.overwrite,
    )
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Synced {len(report['linked'])} numbered PDFs "
        f"({len(report['copied'])} copied from aliases). Report: {report_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
