import json
import re
import unittest
from pathlib import Path

from fetal_rag import TfidfRagEngine, TfidfStore
from fetal_rag.references import load_manifest


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "numbered_reference_manifest.json"
PDF_DIR = ROOT / "papers" / "corpus"
INDEX_DIR = ROOT / "vector_db" / "fetal_mri"
SUMMARY_PATH = ROOT / "data" / "corpus_summary.json"
QA_QUESTIONS_PATH = ROOT / "data" / "qa_eval_questions.json"


def _title_query(citation: str) -> str:
    query = re.sub(r"https?://\S+", "", citation)
    query = query.replace("*", "")
    return " ".join(query.split())[:220]


def _source_id_from_pdf(path: Path) -> str:
    return path.stem.split("__", 1)[0]


class _CitationGenerator:
    model_name = "test-citation-generator"

    def generate(self, prompt: str) -> str:
        if "[C1]" not in prompt:
            raise AssertionError("RAG prompt did not include retrieved context C1")
        return "The retrieved literature provides relevant evidence for review [C1]."


class CorpusRagTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.references = {item["source_id"]: item for item in load_manifest(MANIFEST_PATH)}
        cls.summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        cls.store = TfidfStore(INDEX_DIR)
        cls.chunks = cls.store.chunks
        cls.indexed_source_ids = {chunk.source_id for chunk in cls.chunks}

    def test_committed_pdf_corpus_matches_summary(self):
        pdf_paths = sorted(PDF_DIR.glob("REF_*.pdf"))
        pdf_source_ids = {_source_id_from_pdf(path) for path in pdf_paths}

        self.assertEqual(len(pdf_paths), self.summary["pdfs_present"])
        self.assertEqual(pdf_source_ids, self.indexed_source_ids)
        self.assertEqual(
            set(self.references) - pdf_source_ids,
            set(self.summary["missing_references"]),
        )
        for path in pdf_paths:
            self.assertTrue(path.exists(), f"{path} does not resolve")
            self.assertGreater(path.stat().st_size, 10_000, f"{path} is unexpectedly small")
            self.assertIn("__", path.stem)
            self.assertRegex(path.name, r"^REF_\d{3}__[a-z0-9_]+\.pdf$")

    def test_committed_pdfs_are_readable_and_have_extractable_text(self):
        from pypdf import PdfReader

        for path in sorted(PDF_DIR.glob("REF_*.pdf")):
            with self.subTest(pdf=path.name):
                reader = PdfReader(str(path))
                self.assertGreater(len(reader.pages), 0)
                first_pages = reader.pages[: min(3, len(reader.pages))]
                extracted = " ".join(page.extract_text() or "" for page in first_pages)
                self.assertGreater(
                    len(extracted.split()),
                    20,
                    f"{path} has too little extractable text",
                )

    def test_index_metadata_and_chunks_are_consistent(self):
        metadata = self.store.metadata
        vectors = self.store.vectors

        self.assertEqual(metadata["retrieval_backend"], "tfidf")
        self.assertEqual(metadata["tfidf_implementation"], "sklearn")
        self.assertEqual(metadata["chunk_count"], len(self.chunks))
        self.assertEqual(vectors.shape[0], len(self.chunks))
        self.assertEqual(vectors.shape[1], metadata["vocabulary_size"])
        self.assertEqual(metadata["chunk_count"], self.summary["chunk_count"])
        self.assertEqual(metadata["vocabulary_size"], self.summary["vocabulary_size"])

        chunk_words = metadata["build_config"]["chunk_words"]
        for chunk in self.chunks:
            self.assertIn(chunk.source_id, self.references)
            self.assertTrue(chunk.text.strip())
            self.assertNotIn("\x00", chunk.text)
            self.assertIsNotNone(chunk.page_start)
            self.assertIsNotNone(chunk.page_end)
            self.assertLessEqual(chunk.page_start, chunk.page_end)
            self.assertLessEqual(chunk.metadata["word_count"], chunk_words)
            self.assertEqual(chunk.metadata["chunk_strategy"], "sentence_window_v1")

    def test_title_retrieval_finds_every_indexed_reference(self):
        for source_id in sorted(self.indexed_source_ids):
            with self.subTest(source_id=source_id):
                query = _title_query(self.references[source_id]["citation"])
                retrieved = [
                    result.chunk.source_id
                    for result in self.store.search(query, top_k=10)
                ]
                self.assertIn(source_id, retrieved)

    def test_grounded_qa_retrieval_cases_find_expected_sources(self):
        engine = TfidfRagEngine.from_index(INDEX_DIR)
        questions = json.loads(QA_QUESTIONS_PATH.read_text(encoding="utf-8"))

        for case in questions:
            with self.subTest(case=case["id"]):
                top_k = int(case.get("top_k") or 6)
                retrieved = [
                    result.chunk.source_id
                    for result in engine.retrieve(case["question"], top_k=top_k)
                ]
                for expected_source in case["expected_sources"]:
                    self.assertIn(expected_source, retrieved)

    def test_rag_answer_path_uses_retrieved_context_without_live_llm(self):
        engine = TfidfRagEngine(
            store=self.store,
            generator=_CitationGenerator(),
        )

        answer = engine.answer(
            "Where should lateral ventricular width be measured?",
            top_k=4,
        )

        self.assertTrue(answer.contexts)
        self.assertEqual(answer.model_name, "test-citation-generator")
        self.assertIn("[C1]", answer.answer)


if __name__ == "__main__":
    unittest.main()
