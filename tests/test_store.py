import unittest

from fetal_rag.embeddings import HashEmbeddingClient
from fetal_rag.rag import RagEngine
from fetal_rag.store import VectorStore
from fetal_rag.types import DocumentChunk


class StoreTest(unittest.TestCase):
    def test_vector_store_round_trip_and_search(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp_dir:
            chunks = [
                DocumentChunk(id="a", source_id="A", text="ventriculomegaly atrium"),
                DocumentChunk(id="b", source_id="B", text="posterior fossa vermis"),
            ]
            embedder = HashEmbeddingClient(dimensions=64)
            vectors = embedder.embed_documents(
                [chunk.embedding_text() for chunk in chunks]
            )
            store = VectorStore.create(
                f"{tmp_dir}/index",
                chunks,
                vectors,
                embedding_model=embedder.model_name,
            )

            loaded = VectorStore(f"{tmp_dir}/index")
            results = loaded.search(
                embedder.embed_query("atrium ventriculomegaly"),
                top_k=1,
            )

            self.assertEqual(store.metadata["chunk_count"], 2)
            self.assertEqual(results[0].chunk.source_id, "A")
            self.assertIsInstance(results[0].score, float)

    def test_retrieve_does_not_require_generation_client(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp_dir:
            chunks = [
                DocumentChunk(id="a", source_id="A", text="absent csp corpus callosum"),
                DocumentChunk(id="b", source_id="B", text="cerebellar vermis posterior fossa"),
            ]
            embedder = HashEmbeddingClient(dimensions=64)
            store = VectorStore.create(
                f"{tmp_dir}/index",
                chunks,
                embedder.embed_documents([chunk.embedding_text() for chunk in chunks]),
                embedding_model=embedder.model_name,
            )
            engine = RagEngine(store=store, embedder=embedder, generator=None)

            results = engine.retrieve("absent csp", top_k=1)

            self.assertEqual(results[0].chunk.source_id, "A")


if __name__ == "__main__":
    unittest.main()
