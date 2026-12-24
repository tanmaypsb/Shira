# Shira — Codex repository instructions

## Start here
Before beginning any task, read ROADMAP.md, PROGRESS.md and ARCHITECTURE.md in this repository root. Inspect relevant actual files, configuration and tests; documentation is a handoff, not proof that implementation exists. Follow deeper directory-specific instructions if present. If they conflict with the project goals or safety rules, ask the owner before proceeding.

Shira is an AI-powered self-healing incident response system for an e-commerce microservices environment, not a generic chatbot. Repository: https://github.com/tanmaypsb/Shira. Keep the original seven-phase roadmap intact.

## Owner and Codex roles
- The owner learns and owns the engineering, architectural choices and verification; Codex writes, reviews, debugs and tests code.
- Explain the purpose, design, alternatives and trade-offs of material changes before implementation. Use clear examples from Shira. Do not require the owner to manually implement functions or memorize framework APIs.
- Begin each milestone by identifying the relevant existing components, dependencies, proposed small steps and acceptance criteria. Ask for confirmation when a consequential architectural decision is unresolved.
- Work incrementally, typically 2–3 steps at a time. After a meaningful change, explain how it works, what was tested, actual results, remaining risks and what comes next.
- Do not silently introduce new milestones, unrelated frameworks, sweeping redesigns or generic scaffolding.
- Do not move beyond the requested task without owner direction. Teach concepts or check understanding when asked; do not automatically begin implementation while the owner is learning.

## Environment
The owner's development environment is WSL2 Arch Linux on Windows, Python, Git, FastAPI and Docker Desktop integration. Use Linux paths, Arch-compatible commands (pacman instead of apt), and the existing project's package/dependency and virtual environment conventions. Verify tools and Docker availability before relying on them. Never assume a particular absolute checkout path, installed GPU, secret or API credential.

## Git and file changes
- Inspect git status and relevant diffs first. Protect existing user changes; do not reset, overwrite or discard them.
- One file per commit, with a meaningful commit message; review coupled changes and agree on commit order where needed.
- Never use git add . or git add -A. Stage only explicitly named, intended files. Never stage the data/ directory.
- Before any commit, verify the implementation and tests and review git diff --cached (including names). Do not commit or push until the owner has reviewed verification and authorized that action.
- Do not expose secrets or credentials in code, logs, prompts or commits. Follow existing gitignore and configuration conventions.
- Do not modify unrelated files. Avoid destructive commands and unapproved dependency installations or external actions.

## Testing and evidence
Use existing test infrastructure. Add focused unit and integration tests for new behavior, including error paths where relevant. Run actual checks, report commands and outcomes, and distinguish observed results from assumptions. Never invent test results, benchmark scores, incident records or citations. Preserve read-only behavior of investigation tools. Generated remediation must be isolated, bounded, verified, audited and human-approved before merge; do not run proposed fixes against live services outside authorized tests.

## Context maintenance
With the owner's approval, update PROGRESS.md when a milestone is verified and ARCHITECTURE.md when an architecture decision is made. Record relevant evidence and open issues; keep ROADMAP.md as the original scope, not a substitute for verified progress. Avoid marking work done merely because code was generated.

## Current checkpoint
Investigation Agent phase, immediately after six MCP servers. The owner completed RAG learning and approved the architecture recorded in ARCHITECTURE.md. The owner authorized Stage 1 implementation only (ingestion, chunking and citations). Later stages require explicit direction. Do not stage, commit or push Stage 1 before owner review and authorization.
