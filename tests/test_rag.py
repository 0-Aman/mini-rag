from app import rag
from app.config import settings


class FakeQdrant:
    def __init__(self):
        self.points = {}

    def upsert(self, collection_name, points, wait):
        assert collection_name == settings.collection
        assert wait is True
        for point in points:
            self.points[point.id] = point


def test_reingesting_same_document_upserts_same_points(monkeypatch):
    client = FakeQdrant()
    service = rag.RAGService.__new__(rag.RAGService)
    service.client = client

    def fake_embed_texts(texts, task_type):
        assert task_type == "RETRIEVAL_DOCUMENT"
        return [[0.1] * settings.dimension for _ in texts]

    monkeypatch.setattr(rag, "embed_texts", fake_embed_texts)

    first = service.ingest("The candidate is Rahul.", "Candidate", "test.txt")
    first_ids = set(client.points)
    second = service.ingest("The candidate is Rahul.", "Candidate", "test.txt")

    assert first["document_id"] == second["document_id"]
    assert first_ids == set(client.points)
    assert len(client.points) == second["chunks_indexed"]
    assert next(iter(client.points.values())).payload["text"] == "The candidate is Rahul."
