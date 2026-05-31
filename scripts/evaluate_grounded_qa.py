#!/usr/bin/env python3
"""Run a small grounded-answer evaluation against a built RAG index."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fetal_rag import TfidfRagEngine


def _normalize_for_match(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = text.replace(" ", "")
    return text


def _term_present(answer: str, term: str) -> bool:
    if term.lower() in answer.lower():
        return True
    return _normalize_for_match(term) in _normalize_for_match(answer)


def _evaluate_case(
    engine: TfidfRagEngine,
    case: dict[str, Any],
    *,
    retrieval_only: bool,
    validate_context_terms: bool,
) -> dict[str, Any]:
    question = str(case["question"])
    top_k = int(case.get("top_k") or 6)
    contexts = engine.retrieve(question, top_k=top_k)
    retrieved_sources = [result.chunk.source_id for result in contexts]
    expected_sources = [str(source) for source in case.get("expected_sources", [])]
    source_pass = all(source in retrieved_sources for source in expected_sources)

    required_terms = [str(term) for term in case.get("required_terms", [])]
    context_text = "\n".join(result.chunk.text for result in contexts)
    missing_context_terms = [
        term for term in required_terms if not _term_present(context_text, term)
    ]
    context_term_pass = not missing_context_terms

    result: dict[str, Any] = {
        "id": case.get("id", question[:40]),
        "question": question,
        "expected_sources": expected_sources,
        "retrieved_sources": retrieved_sources,
        "source_pass": source_pass,
        "answer": "",
        "citation_pass": retrieval_only,
        "required_term_pass": context_term_pass if validate_context_terms else retrieval_only,
        "missing_terms": missing_context_terms if validate_context_terms else [],
        "context_required_term_pass": context_term_pass,
        "missing_context_terms": missing_context_terms,
        "error": "",
    }
    if retrieval_only:
        result["passed"] = source_pass and (
            context_term_pass if validate_context_terms else True
        )
        return result

    try:
        answer = engine.answer(question, top_k=top_k)
    except Exception as error:  # noqa: BLE001 - evaluation reports provider errors.
        result["error"] = f"{type(error).__name__}: {error}"
        result["passed"] = False
        return result
    answer_text = answer.answer
    missing_terms = [term for term in required_terms if not _term_present(answer_text, term)]
    citation_pass = "[C" in answer_text
    result.update(
        {
            "retrieved_sources": [context.chunk.source_id for context in answer.contexts],
            "answer": answer_text,
            "citation_pass": citation_pass,
            "required_term_pass": not missing_terms,
            "missing_terms": missing_terms,
        }
    )
    result["source_pass"] = all(
        source in result["retrieved_sources"] for source in expected_sources
    )
    result["passed"] = (
        result["source_pass"]
        and result["citation_pass"]
        and result["required_term_pass"]
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", default="vector_db/fetal_mri")
    parser.add_argument("--questions", default="data/qa_eval_questions.json")
    parser.add_argument("--report", default="data/qa_eval_report.json")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Only verify retrieved sources; do not call Gemini.",
    )
    parser.add_argument(
        "--validate-context-terms",
        action="store_true",
        help=(
            "In retrieval-only mode, also verify required terms are present in "
            "the retrieved context text."
        ),
    )
    parser.add_argument(
        "--sleep-between",
        type=float,
        default=8.0,
        help="Seconds to sleep between LLM calls to stay under free-tier limits.",
    )
    args = parser.parse_args()

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    engine = TfidfRagEngine.from_index(args.index_dir)
    cases = []
    for index, case in enumerate(questions):
        if index > 0 and not args.retrieval_only and args.sleep_between > 0:
            time.sleep(args.sleep_between)
        cases.append(
            _evaluate_case(
                engine,
                case,
                retrieval_only=args.retrieval_only,
                validate_context_terms=args.validate_context_terms,
            )
        )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "index_dir": args.index_dir,
        "questions": args.questions,
        "retrieval_only": args.retrieval_only,
        "validate_context_terms": args.validate_context_terms,
        "passed": sum(1 for case in cases if case["passed"]),
        "failed": sum(1 for case in cases if not case["passed"]),
        "cases": cases,
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Grounded QA evaluation: {report['passed']} passed, "
        f"{report['failed']} failed. Report: {args.report}"
    )
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
