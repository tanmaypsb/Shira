"""Run in the RAG environment. A disposable server double preserves exact vectors."""

from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rag.budget import TokenBudget
from rag.embeddings import E5Embeddings
from rag.corpus import IndexErrorState
from shira.backend import Backend
from shira.contracts import Application
from shira.hybrid import Hybrid, MODEL_DIR
from shira.registry import Registry
from shira.retrieval import Approval, ApprovedFile


def test_pinned_incremental_search(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "requirements.txt").touch()
    registry = Registry(tmp_path / "state", create=True)
    app = Application.model_validate_json(
        '{"name":"sample","root":"' + str(root) + '","services":[{"name":"api",'
        '"language":"python","integrations":[{"adapter":"code"}]}]}')
    record = Backend(registry).register(app)
    client = Mock()
    collections = {}
    points = {}

    def create(name, **options):
        collections[name] = SimpleNamespace(config=SimpleNamespace(
            metadata=options["metadata"], params=SimpleNamespace(vectors=options["vectors_config"]),
            hnsw_config=options["hnsw_config"]))
        points[name] = []

    def query(name, **kwargs):
        return SimpleNamespace(points=[SimpleNamespace(
            id=p.id, payload=p.payload, vector=p.vector, score=0.9) for p in points[name]])

    client.collection_exists.side_effect = collections.__contains__
    client.create_collection.side_effect = create
    client.get_collection.side_effect = collections.__getitem__
    client.upsert.side_effect = lambda name, **kw: points[name].extend(kw["points"])
    client.scroll.side_effect = lambda name, **kw: (points[name], None)
    client.query_points.side_effect = query
    tokenizer = MODEL_DIR / "tokenizer.json"
    budget = TokenBudget.from_files(tokenizer, tokenizer)
    model = Mock(max_seq_length=512)
    model.get_embedding_dimension.return_value = 768
    model.encode.side_effect = lambda inputs, **kw: np.eye(len(inputs), 768)
    hybrid = Hybrid(registry, client, E5Embeddings.for_testing(budget, model))

    def approval():
        return Approval(files=tuple(ApprovedFile(path=p.name, sha256=sha256(p.read_bytes()).hexdigest())
                                    for p in root.glob("*.py")))

    (root / "billing.py").write_text("def invoice_total(): return 1")
    first = hybrid.update(record.id, "api", approval())
    (root / "phones.py").write_text("def dial_number(): return 2")
    second = hybrid.update(record.id, "api", approval(), first["pin"])
    assert second["reused"] == second["embedded"] == 1
    pin = second["pin"]
    assert len(hybrid.search(record.id, "api", pin, "invoice")) == 1
    assert not hybrid.search(record.id, "api", pin, "quasar")
    with pytest.raises(ValueError):
        hybrid.search(record.id, "api", first["pin"], "invoice")
    with pytest.raises(ValueError):
        hybrid.update(record.id, "api", approval())
    points[next(reversed(points))][0].vector = [0.0, 0.0, 1.0] + [0.0] * 765
    with pytest.raises(IndexErrorState):
        hybrid.search(record.id, "api", pin, "invoice")
