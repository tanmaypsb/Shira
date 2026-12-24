"""Inspect the corpus policy or verify ingestion without writing an index."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .budget import TokenBudget, TokenLimits
from .chunking import chunk_source
from .policy import CODE_PATHS, CONFIG_PATHS, CorpusPolicy
from .sources import GitCorpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--show-policy", action="store_true")
    parser.add_argument("--e5-tokenizer", type=Path)
    parser.add_argument("--minilm-tokenizer", type=Path)
    parser.add_argument("--chunk-tokens", type=int, default=320)
    parser.add_argument("--embedding-tokens", type=int, default=512)
    parser.add_argument("--pair-tokens", type=int, default=512)
    parser.add_argument("--query-tokens", type=int, default=128)
    args = parser.parse_args()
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
    if args.e5_tokenizer is None or args.minilm_tokenizer is None:
        parser.error("provide both local tokenizer files or use --show-policy")
    counts = dict.fromkeys(("code", "config", "runbook", "incident", "git_commit", "git_diff"), 0)
    try:
        budget = TokenBudget.from_files(
            corpus.root / args.e5_tokenizer, corpus.root / args.minilm_tokenizer,
            TokenLimits(args.chunk_tokens, args.embedding_tokens, args.pair_tokens, args.query_tokens),
        )
        for source in corpus.sources():
            counts[source.kind] += sum(1 for _ in chunk_source(source, budget))
    except OSError:
        parser.error("Cannot read local tokenizer files or run Git")
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({
        "snapshot": policy.snapshot, "chunks": counts,
        "exclusions": [asdict(item) for item in corpus.exclusions],
    }, indent=2))


if __name__ == "__main__":
    main()
