# Changelog

This project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

A pass over the whole code against the original design. Several parts existed but were not
connected, or could not work as written.

**After upgrading, end the running `lkhu daemon` process once** (or restart the computer). The old
daemon has no stop command. Later upgrades replace it automatically. If you had set
`encoder.model`, it was ignored until now: run `lkhu reembed --yes` to convert your memories.

### Changed
- **Only decoded text enters the conversation.** The hooks used to inject the stored texts and
  bypass the decoder. The MCP `recall` tool returned them in full next to the decoded text. It
  now adds them only with `full=true`.
- **Working memory works.** It was never connected. Each session now knows which memories are
  already in the conversation and does not get them again. Weak matches are not injected.
- **Short-term memory works.** It was written but never read. A new session now starts with the
  strongest memories plus whatever resonates with the last few days.
- **Decoder Tier 2 works.** Its threshold (0.7) was above the highest value a scent can reach
  (0.55), so it never fired.
- **Summaries say something.** They read `[session X: merged N items]` and ranked at the top. They
  now quote the most central members, and a session that continues is consolidated again.
- **Forgetting follows the calendar.** Days while the machine was off now count (up to 30), and
  sessions from before a gap are still consolidated.
- **Nightly jobs run at night.** 03:00 was UTC, and the Sunday job ran on Monday. Both are local
  time now, and a job missed during sleep runs on wake-up.
- `remember` keeps its `kind` and shows it. `init` and `install` are the same command. The CLI goes
  through the daemon.

### Added
- Automatic daily, weekly, and monthly snapshots with retention, `lkhu stop`, a daemon log, and a
  token-savings estimate in `lkhu status`.

### Fixed
- **Codebook safety.** A missing or damaged codebook is restored from its backups. Before,
  `lkhu install` generated a new one and overwrote the backups with it. Relocated stores and test
  runs no longer overwrite the backup in Documents.
- **`forget` could archive unrelated memories.** It archived the five nearest ones, however far
  away. It now requires a real match, and shows the matches first.
- **`encoder.model` was ignored.** It is honoured now, and scents of different models are never
  mixed. `reembed` rebuilds summaries from their members instead of from their caption.
- **Broken Claude config files are left alone.** One with a syntax error used to be replaced,
  losing the user's other settings.
- **Web pages could reach the daemon.** Requests with a foreign `Host` or `Origin` are refused.
- `import` keeps ids, kinds, and dates. `export` writes relative to where you run it.

## [0.1.0] — 2026-06-16

First release. lkhu (Like Human) gives Claude Code a memory that works like a human brain:
memories are stored as 1024-dimensional latent vectors ("scents") rather than natural-language
summaries, and the entire memory pipeline — save, recall, consolidate, decay, cleanse — runs with
**zero LLM calls** (local embeddings + vector math only).

### Memory engine
- **VSA / HRR core**: numpy FFT-based bind / unbind / bundle with unitary keys (no torch).
- **Codebook**: deterministic key derivation, regeneration guard, integrity checksum, triple backup.
- **Encoder**: `0.6 · semantic + 0.4 · structural` composition; an `Embedder` protocol with a local
  Ollama embedder and an offline `HashingEmbedder` for tests. Default embedder
  **`snowflake-arctic-embed2`** (1024-dim, multilingual) — set `encoder.model` to use another model.
- **Storage**: `LongTermVault` (SQLite source of truth + FAISS index rebuilt on open, thread-safe),
  monthly JSONL `AuditLog` (the natural-language shadow, kept for visibility — never the search
  target), `ShortTermBundle`, `WorkingMemory`.
- **Recall + 3-tier decoder**: FAISS top-K×3 → re-rank where strength and recency *multiplicatively*
  modulate similarity (`similarity × (0.6 + 0.2·strength/max + 0.2·recency)`) → gated Hebbian
  reinforcement (only matches above `reinforce_sim_threshold` are strengthened) → decode via audit
  excerpt, key-unbind probe, or an LLM fallback that degrades to a non-LLM excerpt by default.
  Optional `recall.min_similarity` floor trims low-relevance results.
- **Biomimetic lifecycle**: Ebbinghaus decay (×0.99/day), Hebbian boost on recall (×1.05),
  per-session consolidation (strength-weighted vector sum), glymphatic cleanse (merge cosine > 0.95,
  archive weak + old). The daemon runs any overdue lifecycle on startup, so it works even if the
  machine sleeps through the nightly schedule.

### Integration
- **Daemon** (`lkhu daemon`): a resident local HTTP service (127.0.0.1) that solely owns the engine;
  hooks, the MCP server, and the dashboard are clients, so they always share one consistent store.
- **Claude Code plugin**: repo-root marketplace + `plugins/lkhu/` (plugin.json, hooks.json, .mcp.json).
  SessionStart injects recent memories, UserPromptSubmit recalls + saves, Stop saves the reply gist —
  all language-agnostic, with a noise filter and `<private>` support, and a near-duplicate save dedup.
- **MCP server** (`lkhu serve`): recall / remember / forget / recall_session / status / export tools.
- **Web dashboard** (`lkhu dashboard`): live view of memories, strength/age distribution, and lifecycle.

### Tooling
- **CLI**: init, install, serve, status, remember, forget, recall, doctor, export, import, backup,
  uninstall, reset, dashboard, eval, reembed, daemon, hook, install-hooks, uninstall-hooks.
- **`lkhu eval`**: scores recall quality / noise / cross-lingual / save-filter against a fixed gold
  corpus in an isolated data dir (deterministic; never touches your memories). `--model` benchmarks
  any embedder. Default-embedder scorecard: hit@k 1.00, cross-lingual 1.00, noise 0.23, filter 100/100.
- **`lkhu reembed`**: re-encodes stored memories with the current model (the migration path when
  switching embedders).
- **Platform**: `platformdirs`-based paths (no hardcoded OS paths), 3-OS support, CI across
  ubuntu/macos/windows × Python 3.11–3.13.

### Requirements
- Python 3.11+, and [Ollama](https://ollama.com) with `ollama pull snowflake-arctic-embed2`.

[0.1.0]: https://github.com/iddk0321/lkhu/releases/tag/v0.1.0
