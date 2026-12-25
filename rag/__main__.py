"""Inspect the approved corpus, build the dense index or search locally."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .budget import TokenBudget, TokenLimits
from .chunking import chunk_source
from .corpus import validate_search
from .policy import CODE_PATHS, CONFIG_PATHS, CorpusPolicy
from .sources import GitCorpus

HYBRID_METHODS = ("hybrid", "rerank", "compare-all")
GENERATION_COMMANDS = ("update", "rebuild", "generation-status", "rollback", "cleanup")


def _search_options(args):
    filters = {}
    for item in args.filter:
        key, sep, value = item.partition("=")
        if not sep or key in filters:
            raise ValueError("Use one --filter key=value per metadata field")
        filters[key] = value
    validate_search(args.top_k, filters)
    return {"top_k": args.top_k, "filters": filters}


def _run(args, corpus, budget):
    if args.command in GENERATION_COMMANDS:
        return _generation_command(args, corpus, budget)
    if args.command != "search":
        return _dense(args, corpus, budget)
    options = _search_options(args)
    directory = corpus.root / "data/rag"
    if directory.exists() or directory.is_symlink() or directory.parent.is_symlink():
        return _generation_command(args, corpus, budget, options)
    return _legacy_search(args, corpus, budget, options)


def _legacy_search(args, corpus, budget, options):
    if args.method == "dense":
        return _dense(args, corpus, budget, options)

    from .bm25 import BM25Index
    from .retriever import BM25Retriever

    index = BM25Index(corpus, budget, k1=args.k1, b=args.b)
    if args.method in HYBRID_METHODS:
        return _dense(args, corpus, budget, options, expected_identity=index.corpus_identity, sparse_index=index)
    documents = BM25Retriever(index=index, **options).invoke(args.query)
    sparse = {"score_type": "bm25", "results": [doc.model_dump() for doc in documents]}
    if args.method == "bm25":
        return sparse
    dense = _dense(args, corpus, budget, options, expected_identity=index.corpus_identity)
    return {"dense": {"score_type": "cosine", **dense}, "bm25": sparse}


def _hybrid(args, root, budget, dense_index, sparse_index, embeddings, options):
    from .hybrid import HybridRetriever
    from .reranker import MODEL_DIR, MiniLMReranker

    reranker = None
    if args.method != "hybrid":
        reranker = MiniLMReranker(
            budget, root / (args.reranker_dir or MODEL_DIR), batch_size=args.rerank_batch_size,
        )
    retriever = HybridRetriever(
        dense_index=dense_index, sparse_index=sparse_index, embeddings=embeddings,
        candidate_k=args.candidate_k, rrf_k=args.rrf_k, rerank_k=args.rerank_k,
        reranker=reranker, **options,
    )
    if args.method != "compare-all":
        docs = retriever.invoke(args.query)
        return {"score_type": "rrf" if reranker is None else "minilm_logit",
                "results": [doc.model_dump() for doc in docs]}
    comparison = retriever.compare(args.query)
    dense, sparse, fused = comparison.dense, comparison.sparse, comparison.fused
    reranked = comparison.results
    return {
        "dense": {"score_type": "cosine", "results": [doc.model_dump() for doc in dense]},
        "bm25": {"score_type": "bm25", "results": [doc.model_dump() for doc in sparse]},
        "hybrid": {"score_type": "rrf", "results": [doc.model_dump() for doc in fused[:args.top_k]]},
        "rerank": {"score_type": "minilm_logit", "results": [doc.model_dump() for doc in reranked]},
        "fused_candidates": len(fused), "reranked_candidates": min(len(fused), args.rerank_k),
    }


def _generation_command(args, corpus, budget, options=None):
    from qdrant_client.http.exceptions import ApiException

    from .embeddings import E5Embeddings, MODEL_DIR
    from .generations import GenerationStore
    from .index import IndexErrorState, local_client
    from .retriever import BM25Retriever

    sparse_only = args.command == "search" and args.method == "bm25"
    client = None if sparse_only else local_client(args.port)
    try:
        store = GenerationStore(client, corpus, budget)
        if args.command == "generation-status":
            return store.status()
        if args.command == "rollback":
            return store.rollback(args.query)
        if args.command == "cleanup":
            return store.cleanup(args.query)
        if args.command == "search":
            pinned = store.pin(k1=args.k1, b=args.b, sparse_only=sparse_only)
            if pinned is None:
                return _legacy_search(args, corpus, budget, options)
            if pinned.manifest["limits"] != asdict(budget.limits):
                raise ValueError("Use the active generation's token limits for search")
            if args.method in ("bm25", "compare"):
                docs = BM25Retriever(index=pinned.sparse, **options).invoke(args.query)
                sparse = {"score_type": "bm25", "results": [doc.model_dump() for doc in docs]}
                if sparse_only:
                    return sparse
        embeddings = E5Embeddings(
            budget, corpus.root / (args.model_dir or MODEL_DIR),
            device=args.device, batch_size=args.batch_size,
        )
        if args.command != "search":
            return store.update(embeddings, rebuild=args.command == "rebuild", adopt=args.adopt)
        if args.method in HYBRID_METHODS:
            return _hybrid(args, corpus.root, budget, pinned.dense, pinned.sparse, embeddings, options)
        dense = _dense_results(args, pinned.dense, embeddings, options)
        if args.method == "compare":
            return {"dense": {"score_type": "cosine", **dense}, "bm25": sparse}
        return dense
    except ApiException as error:
        raise IndexErrorState("Local Qdrant request failed. Check the rag profile and loopback port.") from error
    finally:
        if client is not None:
            client.close()


def _dense_results(args, index, embeddings, options):
    from .retriever import DenseRetriever

    retriever = DenseRetriever(index=index, embeddings=embeddings, **options)
    return {"results": [doc.model_dump() for doc in retriever.invoke(args.query)]}


def _dense(args, corpus, budget, options=None, *, expected_identity=None, sparse_index=None):
    from qdrant_client.http.exceptions import ApiException

    from .embeddings import E5Embeddings, MODEL_DIR
    from .index import DenseIndex, IndexErrorState, local_client

    client = local_client(args.port)
    try:
        index = DenseIndex(client, corpus, budget)
        if expected_identity is not None and index.corpus_identity != expected_identity:
            raise IndexErrorState("Dense and BM25 corpus identities differ")
        if args.command == "status":
            return index.status()
        embeddings = E5Embeddings(
            budget, corpus.root / (args.model_dir or MODEL_DIR),
            device=args.device, batch_size=args.batch_size,
        )
        if args.command == "build":
            return index.build(embeddings, repair_invalid=args.repair_invalid)
        if sparse_index is not None:
            return _hybrid(args, corpus.root, budget, index, sparse_index, embeddings, options)
        return _dense_results(args, index, embeddings, options)
    except ApiException as error:
        raise IndexErrorState("Local Qdrant request failed. Check the rag profile and loopback port.") from error
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("build", "status", "search", *GENERATION_COMMANDS))
    parser.add_argument("query", nargs="?", help="Search text or the generation ID for rollback or cleanup")
    parser.add_argument("--adopt", action="store_true", help="With update, copy verified legacy vectors once")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--show-policy", action="store_true")
    parser.add_argument("--e5-tokenizer", type=Path)
    parser.add_argument("--minilm-tokenizer", type=Path)
    parser.add_argument("--chunk-tokens", type=int, default=320)
    parser.add_argument("--embedding-tokens", type=int, default=512)
    parser.add_argument("--pair-tokens", type=int, default=512)
    parser.add_argument("--query-tokens", type=int, default=128)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--repair-invalid", action="store_true",
        help="With build, re-embed invalid vectors only for matching approved points.",
    )
    parser.add_argument("--port", type=int, default=6333)
    parser.add_argument("--top-k", type=int, help="Results per method (default: 20, hybrid and rerank: 5)")
    parser.add_argument("--method", choices=("dense", "bm25", "compare", *HYBRID_METHODS),
                        help="Search method (default: dense)")
    parser.add_argument("--candidate-k", type=int, help="Candidates per branch for hybrid search (default: 20)")
    parser.add_argument("--rrf-k", type=int, help="RRF constant (default: 60)")
    parser.add_argument("--rerank-k", type=int, help="Maximum fused candidates to rerank (default: 30)")
    parser.add_argument("--reranker-dir", type=Path, help="Directory containing pinned local MiniLM assets")
    parser.add_argument("--rerank-batch-size", type=int, help="MiniLM CPU batch size (default: 8)")
    parser.add_argument("--k1", type=float, help="BM25 term saturation (default: 1.5)")
    parser.add_argument("--b", type=float, help="BM25 length normalization (default: 0.75)")
    parser.add_argument("--filter", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    if args.repair_invalid and args.command != "build":
        parser.error("--repair-invalid requires the build command")
    if args.adopt and args.command != "update":
        parser.error("--adopt requires update")
    if args.command in ("rollback", "cleanup") and not args.query:
        parser.error("A generation ID is required")
    if args.command == "search" and (not args.query or not args.query.strip()):
        parser.error("search requires a non-empty query")
    if args.command != "search" and (args.filter or (
        args.query is not None and args.command not in ("rollback", "cleanup")
    )):
        parser.error("queries and filters require the search command")
    if args.command != "search" and args.method:
        parser.error("--method requires the search command")
    args.method = args.method or "dense"
    if args.method == "dense" and (args.k1 is not None or args.b is not None):
        parser.error("--k1 and --b require a method that uses BM25")
    if args.method not in HYBRID_METHODS and any(value is not None for value in (args.candidate_k, args.rrf_k)):
        parser.error("--candidate-k and --rrf-k require a hybrid method")
    if args.method not in ("rerank", "compare-all") and any(
        value is not None for value in (args.rerank_k, args.reranker_dir, args.rerank_batch_size)
    ):
        parser.error("Reranking options require --method rerank or compare-all")
    if args.top_k is None:
        args.top_k = 5 if args.method in HYBRID_METHODS else 20
    args.candidate_k = 20 if args.candidate_k is None else args.candidate_k
    args.rrf_k = 60 if args.rrf_k is None else args.rrf_k
    args.rerank_k = 30 if args.rerank_k is None else args.rerank_k
    args.rerank_batch_size = 8 if args.rerank_batch_size is None else args.rerank_batch_size
    args.k1 = 1.5 if args.k1 is None else args.k1
    args.b = 0.75 if args.b is None else args.b
    if args.show_policy and args.command:
        parser.error("--show-policy cannot be combined with an index or search command")
    policy = CorpusPolicy()
    try:
        corpus = GitCorpus(args.repo, policy)
    except ValueError as error:
        parser.error(str(error))
    if args.show_policy:
        print(json.dumps({
            "snapshot": policy.snapshot,
            "code": [source.path for source in policy.sources if source.path.endswith(".py")],
            "config": CONFIG_PATHS,
            "history_commits": policy.history, "history_diff_paths": (*CODE_PATHS, *CONFIG_PATHS),
            "source_approvals": [asdict(source) for source in policy.sources],
            "runbooks": [], "incidents": [], "other_paths_and_revisions": "excluded",
        }, indent=2))
        return
    if args.command:
        args.e5_tokenizer = args.e5_tokenizer or Path("rag/.tokenizers/e5.json")
        args.minilm_tokenizer = args.minilm_tokenizer or Path("rag/.tokenizers/minilm.json")
    elif args.e5_tokenizer is None or args.minilm_tokenizer is None:
        parser.error("provide both local tokenizer files or use --show-policy")
    counts = dict.fromkeys(("code", "config", "runbook", "incident", "git_commit", "git_diff"), 0)
    try:
        budget = TokenBudget.from_files(
            corpus.root / args.e5_tokenizer, corpus.root / args.minilm_tokenizer,
            TokenLimits(args.chunk_tokens, args.embedding_tokens, args.pair_tokens, args.query_tokens),
        )
        if args.command:
            print(json.dumps(_run(args, corpus, budget), indent=2, allow_nan=False))
            return
        for source in corpus.sources():
            counts[source.kind] += sum(1 for _ in chunk_source(source, budget))
    except OSError:
        parser.error("Cannot read local tokenizer files or run Git")
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps({
        "snapshot": policy.snapshot, "chunks": counts,
        "exclusions": [asdict(item) for item in corpus.exclusions],
    }, indent=2))


if __name__ == "__main__":
    main()
