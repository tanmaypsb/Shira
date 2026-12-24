"""Inspect the approved corpus, build the local dense index or search it."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .budget import TokenBudget, TokenLimits
from .chunking import chunk_source
from .policy import CODE_PATHS, CONFIG_PATHS, CorpusPolicy
from .sources import GitCorpus


def _dense(args, corpus, budget):
    from qdrant_client.http.exceptions import ApiException

    from .embeddings import E5Embeddings, MODEL_DIR
    from .index import DenseIndex, IndexErrorState, local_client
    from .retriever import DenseRetriever

    client = local_client(args.port)
    try:
        index = DenseIndex(client, corpus, budget)
        if args.command == "status":
            return index.status()
        embeddings = E5Embeddings(
            budget, corpus.root / (args.model_dir or MODEL_DIR),
            device=args.device, batch_size=args.batch_size,
        )
        if args.command == "build":
            return index.build(embeddings, repair_invalid=args.repair_invalid)
        filters = {}
        for item in args.filter:
            key, sep, value = item.partition("=")
            if not sep or key in filters:
                raise ValueError("Use one --filter key=value per metadata field")
            filters[key] = value
        retriever = DenseRetriever(index=index, embeddings=embeddings, top_k=args.top_k, filters=filters)
        documents = retriever.invoke(args.query)
        return {"results": [doc.model_dump() for doc in documents]}
    except ApiException as error:
        raise IndexErrorState("Local Qdrant request failed. Check the rag profile and loopback port.") from error
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("build", "status", "search"))
    parser.add_argument("query", nargs="?")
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
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--filter", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    if args.repair_invalid and args.command != "build":
        parser.error("--repair-invalid requires the build command")
    if args.command == "search" and (not args.query or not args.query.strip()):
        parser.error("search requires a non-empty query")
    if args.command != "search" and (args.query is not None or args.filter):
        parser.error("queries and filters require the search command")
    if args.show_policy and args.command:
        parser.error("--show-policy cannot be combined with a dense command")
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
            print(json.dumps(_dense(args, corpus, budget), indent=2))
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
