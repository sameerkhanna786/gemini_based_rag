import unittest

from fetal_rag.tfidf import TfidfStore
from fetal_rag.types import DocumentChunk


class TfidfTest(unittest.TestCase):
    def test_tfidf_store_searches_lexical_terms(self):
        import tempfile

        chunks = [
            DocumentChunk(
                id="a",
                source_id="A",
                text="absent cavum septum pellucidum corpus callosum",
            ),
            DocumentChunk(
                id="b",
                source_id="B",
                text="posterior fossa vermis cerebellar hypoplasia",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = TfidfStore.create(f"{tmp_dir}/index", chunks)
            loaded = TfidfStore(f"{tmp_dir}/index")
            results = loaded.search("absent CSP corpus callosum", top_k=1)

            self.assertEqual(store.metadata["retrieval_backend"], "tfidf")
            self.assertEqual(store.metadata["tfidf_implementation"], "sklearn")
            self.assertTrue(loaded.vectorizer_path.exists())
            self.assertTrue(loaded.matrix_path.exists())
            self.assertEqual(loaded.vectors.shape[0], len(chunks))
            self.assertEqual(results[0].chunk.source_id, "A")
            self.assertGreater(results[0].score, 0)


if __name__ == "__main__":
    unittest.main()
