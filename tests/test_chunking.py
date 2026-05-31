import unittest

from fetal_rag.chunking import chunk_pages, normalize_text


class ChunkingTest(unittest.TestCase):
    def test_normalize_text_repairs_line_break_hyphenation(self):
        self.assertEqual(normalize_text("bio-\nmetry\n measurement"), "biometry measurement")

    def test_normalize_text_repairs_common_pdf_artifacts(self):
        self.assertEqual(
            normalize_text("ﬁndings\u00a0and risk\u2011stratiﬁcation"),
            "findings and risk-stratification",
        )

    def test_chunk_pages_preserves_page_range_and_overlap(self):
        pages = [
            (1, " ".join(f"alpha{i}" for i in range(60))),
            (2, " ".join(f"beta{i}" for i in range(60))),
        ]
        chunks = list(
            chunk_pages(
                pages,
                source_id="TEST",
                chunk_words=50,
                overlap_words=10,
                min_words=10,
            )
        )
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0].page_start, 1)
        self.assertEqual(chunks[-1].page_end, 2)
        self.assertLessEqual(chunks[0].metadata["word_count"], 50)
        self.assertEqual(chunks[0].metadata["chunk_strategy"], "sentence_window_v1")

    def test_chunk_pages_prefers_sentence_boundaries(self):
        pages = [
            (
                1,
                "First sentence has a concise result. "
                "Second sentence explains the fetal MRI method. "
                "Third sentence reports the important limitation. "
                "Fourth sentence states the conclusion.",
            )
        ]
        chunks = list(
            chunk_pages(
                pages,
                source_id="TEST",
                chunk_words=14,
                overlap_words=3,
                min_words=1,
            )
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(chunks[0].text.endswith("."))
        self.assertLessEqual(chunks[0].metadata["word_count"], 14)

    def test_chunk_pages_splits_long_sentence_without_oversized_chunks(self):
        pages = [(1, " ".join(f"word{i}" for i in range(130)))]
        chunks = list(
            chunk_pages(
                pages,
                source_id="TEST",
                chunk_words=50,
                overlap_words=10,
                min_words=10,
            )
        )

        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(chunk.metadata["word_count"] <= 50 for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
