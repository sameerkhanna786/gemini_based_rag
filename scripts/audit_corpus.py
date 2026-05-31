#!/usr/bin/env python3
"""Audit the committed PDF corpus and trained sklearn TF-IDF index."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fetal_rag.references import load_manifest
from fetal_rag.tfidf import TfidfStore


SOURCE_ID_RE = re.compile(r"(REF_\d{3})")


def _title_query(citation: str) -> str:
    query = re.sub(r"https?://\S+", "", citation)
    query = query.replace("*", "")
    return " ".join(query.split())[:220]


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _load_chunks(index_dir: Path) -> list[dict[str, Any]]:
    chunk_path = index_dir / "chunks.jsonl"
    return [
        json.loads(line)
        for line in chunk_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _pdfs_by_source(pdf_dir: Path) -> dict[str, Path]:
    pdfs: dict[str, Path] = {}
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        match = SOURCE_ID_RE.search(pdf_path.stem)
        if not match:
            continue
        source_id = match.group(1)
        if source_id in pdfs:
            raise ValueError(f"Multiple PDFs found for {source_id} in {pdf_dir}")
        pdfs[source_id] = pdf_path
    return pdfs


def build_reports(args: argparse.Namespace) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    manifest_path = Path(args.manifest)
    pdf_dir = Path(args.pdf_dir)
    index_dir = Path(args.index_dir)
    references = load_manifest(manifest_path)
    references_by_id = {str(ref.get("source_id")): ref for ref in references}
    pdfs = _pdfs_by_source(pdf_dir)
    fetch_report = {
        item["source_id"]: item
        for item in _load_json(Path(args.fetch_report), default=[])
    }
    chunks = _load_chunks(index_dir)
    meta = json.loads((index_dir / "tfidf_meta.json").read_text(encoding="utf-8"))

    chunks_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        chunks_by_source[str(chunk["source_id"])].append(chunk)

    entries: list[dict[str, Any]] = []
    missing_references: list[str] = []
    unchunked_present: list[str] = []
    for ref in references:
        source_id = str(ref.get("source_id") or "")
        pdf_path = pdfs.get(source_id)
        source_chunks = chunks_by_source.get(source_id, [])
        present = pdf_path is not None and pdf_path.exists()
        if not present:
            missing_references.append(source_id)
        elif not source_chunks:
            unchunked_present.append(source_id)

        starts = [
            chunk.get("page_start")
            for chunk in source_chunks
            if chunk.get("page_start") is not None
        ]
        ends = [
            chunk.get("page_end")
            for chunk in source_chunks
            if chunk.get("page_end") is not None
        ]
        fetch = fetch_report.get(source_id, {})
        entries.append(
            {
                "source_id": source_id,
                "reference_number": ref.get("reference_number"),
                "citation": ref.get("citation", ""),
                "doi": ref.get("doi", ""),
                "pmid": ref.get("pmid", ""),
                "pmcid": ref.get("pmcid", ""),
                "pdf_status": "present" if present else "missing",
                "pdf_path": str(pdf_path) if pdf_path else "",
                "fetch_status": fetch.get("status", ""),
                "fetch_message": fetch.get("message", ""),
                "chunk_count": len(source_chunks),
                "page_start": min(starts) if starts else None,
                "page_end": max(ends) if ends else None,
            }
        )

    word_counts = [
        int(chunk.get("metadata", {}).get("word_count") or 0) for chunk in chunks
    ]
    strategy_counts = Counter(
        chunk.get("metadata", {}).get("chunk_strategy", "unknown")
        for chunk in chunks
    )
    chunking = {
        "strategy_counts": dict(sorted(strategy_counts.items())),
        "min_words": min(word_counts) if word_counts else 0,
        "max_words": max(word_counts) if word_counts else 0,
        "avg_words": round(sum(word_counts) / len(word_counts), 1) if word_counts else 0,
        "chunk_words": meta.get("build_config", {}).get("chunk_words"),
        "overlap_words": meta.get("build_config", {}).get("overlap_words"),
    }

    coverage_report = {
        "generated_at": now,
        "manifest_path": str(manifest_path),
        "pdf_dir": str(pdf_dir),
        "index_dir": str(index_dir),
        "reference_count": len(references),
        "pdfs_present": sum(1 for entry in entries if entry["pdf_status"] == "present"),
        "pdfs_missing": len(missing_references),
        "chunked_pdfs": sum(1 for entry in entries if entry["chunk_count"] > 0),
        "unchunked_present_pdfs": unchunked_present,
        "missing_references": missing_references,
        "chunking": chunking,
        "index": {
            "chunk_count": meta.get("chunk_count"),
            "vocabulary_size": meta.get("vocabulary_size"),
            "retrieval_backend": meta.get("retrieval_backend"),
            "tfidf_implementation": meta.get("tfidf_implementation"),
            "sklearn_version": meta.get("sklearn_version"),
            "vectorizer_file": meta.get("vectorizer_file"),
            "matrix_file": meta.get("matrix_file"),
        },
        "entries": entries,
    }

    store = TfidfStore(index_dir)
    validation_checks: list[dict[str, Any]] = []
    for source_id in sorted(chunks_by_source):
        reference = references_by_id[source_id]
        query = _title_query(str(reference.get("citation", "")))
        results = store.search(query, top_k=args.validation_top_k)
        retrieved = [
            {
                "rank": result.rank,
                "source_id": result.chunk.source_id,
                "score": result.score,
                "page_start": result.chunk.page_start,
                "page_end": result.chunk.page_end,
                "chunk_id": result.chunk.id,
            }
            for result in results
        ]
        validation_checks.append(
            {
                "name": f"title_lookup_{source_id}",
                "question": query,
                "expected_source_id": source_id,
                "passed": any(item["source_id"] == source_id for item in retrieved),
                "retrieved": retrieved,
            }
        )

    retrieval_report = {
        "generated_at": now,
        "index_dir": str(index_dir),
        "retrieval_backend": "tfidf",
        "validation_type": "title_lookup_all_indexed_references",
        "top_k": args.validation_top_k,
        "checks": validation_checks,
        "passed": sum(1 for check in validation_checks if check["passed"]),
        "failed": sum(1 for check in validation_checks if not check["passed"]),
    }

    qa_report = _load_json(Path(args.qa_report), default={})
    context_qa_report = _load_json(Path(args.context_qa_report), default={})
    summary = {
        "generated_at": now,
        "manifest_path": str(manifest_path),
        "pdf_dir": str(pdf_dir),
        "index_dir": str(index_dir),
        "reference_count": len(references),
        "pdfs_present": coverage_report["pdfs_present"],
        "pdfs_missing": coverage_report["pdfs_missing"],
        "chunked_pdfs": coverage_report["chunked_pdfs"],
        "chunk_count": meta.get("chunk_count"),
        "vocabulary_size": meta.get("vocabulary_size"),
        "retrieval_backend": meta.get("retrieval_backend"),
        "tfidf_implementation": meta.get("tfidf_implementation"),
        "sklearn_version": meta.get("sklearn_version"),
        "vectorizer_file": meta.get("vectorizer_file"),
        "matrix_file": meta.get("matrix_file"),
        "chunking": chunking,
        "missing_references": missing_references,
        "validation": {
            "path": str(args.retrieval_report),
            "passed": retrieval_report["passed"],
            "failed": retrieval_report["failed"],
        },
        "qa_evaluation": {
            "path": str(args.qa_report),
            "passed": qa_report.get("passed"),
            "failed": qa_report.get("failed"),
            "question_count": len(qa_report.get("cases", [])),
        },
        "qa_context_evaluation": {
            "path": str(args.context_qa_report),
            "passed": context_qa_report.get("passed"),
            "failed": context_qa_report.get("failed"),
            "question_count": len(context_qa_report.get("cases", [])),
        },
    }
    return {
        "coverage": coverage_report,
        "retrieval": retrieval_report,
        "summary": summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/numbered_reference_manifest.json")
    parser.add_argument("--pdf-dir", default="papers/corpus")
    parser.add_argument("--index-dir", default="vector_db/fetal_mri")
    parser.add_argument("--fetch-report", default="data/numbered_pdf_download_report.json")
    parser.add_argument("--coverage-report", default="data/numbered_pdf_coverage_report.json")
    parser.add_argument("--retrieval-report", default="data/retrieval_validation_report.json")
    parser.add_argument("--summary", default="data/corpus_summary.json")
    parser.add_argument("--qa-report", default="data/qa_eval_report.json")
    parser.add_argument(
        "--context-qa-report",
        default="data/qa_eval_retrieval_only_report.json",
    )
    parser.add_argument("--validation-top-k", type=int, default=10)
    args = parser.parse_args()

    reports = build_reports(args)
    for key, path in [
        ("coverage", Path(args.coverage_report)),
        ("retrieval", Path(args.retrieval_report)),
        ("summary", Path(args.summary)),
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(reports[key], indent=2) + "\n", encoding="utf-8")

    summary = reports["summary"]
    print(
        f"Corpus audit: {summary['pdfs_present']} PDFs, "
        f"{summary['chunk_count']} chunks, "
        f"retrieval {summary['validation']['passed']}/"
        f"{summary['validation']['passed'] + summary['validation']['failed']}."
    )
    return 0 if summary["validation"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
