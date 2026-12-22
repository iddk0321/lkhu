"""LkhuEngine — facade tying all components together. Owned by the daemon.

How a memory flows, and which part of the brain each step stands for:

    observe/remember ─→ LongTermVault   (cortex: every scent, individually)
                     ├→ ShortTermBundle (hippocampus: what the last days smell like)
                     ├→ WorkingMemories (prefrontal: what this session already holds)
                     └→ AuditLog        (natural-language shadow, never searched)
    recall           ─→ scents similar to the query, minus what the session already holds
    wake             ─→ strongest memories + whatever resonates with the short-term scent
    lifecycle        ─→ decay / consolidation / cleanse / snapshots (see ``lifecycle``)

The codebook is fixed at init time and never changed at runtime (auto_discovery=False): every key
emitted by extract_kv is part of the initial key set, so no new key is ever derived.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from lkhu.config.loader import load_config
from lkhu.core import vsa
from lkhu.core.audit import AuditLog
from lkhu.core.codebook import Codebook, CodebookLostError
from lkhu.core.decoder import Decoder
from lkhu.core.encoder import Embedder, Encoder
from lkhu.core.lifecycle import Lifecycle
from lkhu.core.long_term import LongTermVault
from lkhu.core.memory import Memory, now_iso, repeats
from lkhu.core.recall import RecallEngine, RecallResult
from lkhu.core.short_term import ShortTermBundle
from lkhu.core.stats import dashboard_stats, memory_row
from lkhu.core.working_memory import WorkingMemories
from lkhu.platform.paths import LkhuPaths

__all__ = ["LkhuEngine", "ModelMismatchError", "initialize"]

_META_CODEBOOK = "codebook_checksum"
_META_MODEL = "embedding_model"
# Stores created before the model was recorded were always embedded with this one.
_LEGACY_MODEL = "snowflake-arctic-embed2"

_EXPLICIT_STRENGTH = 1.3


class ModelMismatchError(RuntimeError):
    """The store's scents were made by a different embedding model than the configured one."""


def _stored_memories(paths: LkhuPaths, dim: int) -> tuple[int, str | None]:
    """How many memories a store holds, and the checksum of the codebook they were made with."""
    if not paths.db_path.exists():
        return 0, None
    vault = LongTermVault(paths.db_path, dim=dim)
    try:
        return vault.count(include_archived=True), vault.get_meta(_META_CODEBOOK)
    finally:
        vault.close()


def _load_codebook(paths: LkhuPaths, dim: int) -> tuple[Codebook, bool] | None:
    """Load the codebook, restoring it from a backup if it is missing or damaged.

    Returns:
        ``(codebook, restored)``, or None if this store never had one.

    Raises:
        CodebookLostError: The store holds memories but no copy of its codebook is left.
    """
    path, backups = paths.codebook_path, paths.codebook_backup_targets()
    damaged = False
    if Codebook.is_initialized(path):
        try:
            return Codebook.load(path), False
        except (OSError, ValueError, KeyError):
            damaged = True
    count, checksum = _stored_memories(paths, dim)
    restored = Codebook.recover(path, backups, checksum=checksum)
    if restored is not None:
        return restored, True
    if count or damaged or path.exists():
        raise CodebookLostError(
            f"The codebook at {path} is missing or damaged and no intact backup was found. "
            f"Put a copy back (looked in: {', '.join(map(str, backups))}, snapshots are under "
            f"{paths.backups_dir}). A new one is not generated, because it could not read the "
            f"{count} existing memories."
        )
    return None


def initialize(base: str | Path | None = None) -> dict[str, Any]:
    """Create the data directory and the codebook (idempotent).

    An existing codebook is never regenerated (sacrosanct). A missing or damaged one is restored
    from its backups, and missing backups are written again.

    Args:
        base: Data root override (for testing).

    Returns:
        Initialization summary dictionary.
    """
    paths = LkhuPaths(base=base)
    paths.ensure()
    config = load_config(paths.config_path)
    dim = config["encoder"]["dim"]

    loaded = _load_codebook(paths, dim)
    if loaded is None:
        codebook = Codebook.generate(
            config["codebook"]["initial_keys"],
            dim=dim,
            seed=config["codebook"].get("random_seed"),
        )
        codebook.save(paths.codebook_path)
    else:
        codebook = loaded[0]
    backups = codebook.replicate(paths.codebook_path, paths.codebook_backup_targets())

    return {
        "data_dir": str(paths.data_dir),
        "codebook_created": loaded is None,
        "codebook_restored": loaded is not None and loaded[1],
        "codebook_path": str(paths.codebook_path),
        "codebook_backups": [str(p) for p in backups],
    }


class LkhuEngine:
    """lkhu memory system facade."""

    def __init__(
        self,
        paths: LkhuPaths,
        config: dict[str, Any],
        codebook: Codebook,
        embedder: Embedder,
    ):
        self.paths = paths
        self.config = config
        self.codebook = codebook
        self.embedder = embedder

        enc, rec, dec = config["encoder"], config["recall"], config["decoder"]
        lt, wm = config["long_term"], config["working_memory"]
        weights = rec["rerank_weights"]

        self.encoder = Encoder(
            embedder=embedder,
            codebook=codebook,
            semantic_weight=enc["semantic_weight"],
            structure_weight=enc["structure_weight"],
            auto_discovery=False,  # guarantees codebook immutability
        )
        self.vault = LongTermVault(paths.db_path, dim=codebook.dim)
        self.short_term = ShortTermBundle.load(paths.short_term_path, dim=codebook.dim)
        self.working = WorkingMemories(wm["max_turns"], wm["flush_idle_minutes"])
        self.audit = AuditLog(paths.audit_dir)
        self.max_strength: float = lt["max_strength"]
        self.dedup_threshold: float = lt["dedup_threshold"]
        self.dedup_reinforce: float = lt["dedup_reinforce"]
        self.default_k: int = rec["default_k"]
        self.inject_min_similarity: float = rec["inject_min_similarity"]
        self.forget_min_similarity: float = rec["forget_min_similarity"]
        self.recall_engine = RecallEngine(
            vault=self.vault,
            encoder=self.encoder,
            sim_weight=weights["similarity"],
            strength_weight=weights["strength"],
            recency_weight=weights["recency"],
            candidate_multiplier=rec["candidate_multiplier"],
            recall_boost=lt["recall_boost"],
            max_strength=self.max_strength,
            reinforce_sim_threshold=rec["reinforce_sim_threshold"],
            min_similarity=rec["min_similarity"],
        )
        self.decoder = Decoder(
            codebook=codebook,
            embedder=embedder,
            tier1_audit_max_len=dec["tier1_audit_max_len"],
            tier2_threshold=dec["tier2_unbind_threshold"],
            tier3_max_tokens=dec["tier3_llm_max_tokens"],
        )
        self.lifecycle = Lifecycle(self.vault, self.short_term, paths, config)

    # ----- Construction -----

    @classmethod
    def open(
        cls,
        embedder: Embedder,
        base: str | Path | None = None,
        allow_model_change: bool = False,
    ) -> LkhuEngine:
        """Open the engine from an existing data directory.

        Args:
            embedder: Semantic embedder (OllamaEmbedder or a test one).
            base: Data root override (for testing).
            allow_model_change: Open even if the stored scents came from another model. Only
                ``reembed`` wants this.

        Raises:
            FileNotFoundError: The store was never initialized (run ``lkhu install`` first).
            CodebookLostError: The codebook and all its backups are gone.
            ModelMismatchError: The scents came from another embedding model.
        """
        paths = LkhuPaths(base=base)
        config = load_config(paths.config_path)
        loaded = _load_codebook(paths, config["encoder"]["dim"])
        if loaded is None:
            raise FileNotFoundError(
                f"codebook not found: {paths.codebook_path}. Run 'lkhu install' first."
            )
        codebook = loaded[0]
        if embedder.dim != codebook.dim:
            raise ValueError(
                f"embedder dim ({embedder.dim}) differs from codebook dim ({codebook.dim})."
            )
        engine = cls(paths=paths, config=config, codebook=codebook, embedder=embedder)
        try:
            engine._check_store(allow_model_change)
        except ModelMismatchError:
            engine.vault.close()
            raise
        return engine

    def _check_store(self, allow_model_change: bool) -> None:
        """Verify that the stored scents are readable with this embedder, and record what made them.

        Embedders without a ``model`` name (tests, offline) are not tracked.
        """
        self.vault.set_meta(_META_CODEBOOK, self.codebook.checksum)
        model = getattr(self.embedder, "model", None)
        if model is None:
            return
        if self.vault.count(include_archived=True) == 0:
            self.vault.set_meta(_META_MODEL, model)
            return
        stored = self.vault.get_meta(_META_MODEL) or _LEGACY_MODEL
        if stored == model:
            self.vault.set_meta(_META_MODEL, model)
        elif not allow_model_change:
            raise ModelMismatchError(
                f"The stored memories were embedded with '{stored}', but encoder.model is "
                f"'{model}'. Run 'lkhu reembed --yes' to convert them, or set encoder.model back."
            )

    # ----- Saving -----

    def _store(self, mem: Memory) -> Memory:
        """Write a new memory everywhere it belongs."""
        self.vault.insert(mem)
        self.short_term.add(mem.vector)
        self.working.hold(mem.session_id, [mem.id])
        self._audit(mem, mem.audit_text, mem.created_at)
        return mem

    def _audit(self, mem: Memory, text: str, at: str, **extra: Any) -> None:
        self.audit.append(
            {
                "id": mem.id,
                "session_id": mem.session_id,
                "kind": mem.kind,
                "label": mem.label,
                "audit_text": text,
                "created_at": at,
                **extra,
            }
        )

    def remember(self, content: str, kind: str = "fact", session_id: str = "") -> Memory:
        """Store an explicit memory strongly (design §8.1 remember).

        Args:
            content: What to remember.
            kind: What it is about (``fact``, ``decision``, ``preference``, …). Kept as the
                memory's label; a plain fact needs none.
            session_id: Session it came from, if known.
        """
        return self._store(
            Memory.make(
                vector=self.encoder.encode(content),
                kind="explicit",
                audit_text=content,
                session_id=session_id,
                strength=_EXPLICIT_STRENGTH,
                label="" if kind == "fact" else kind,
            )
        )

    def observe(self, content: str, session_id: str = "", strength: float | None = None) -> Memory:
        """Store a conversation turn, reinforcing a near-identical one instead of duplicating it.

        Only turns of the same session are deduplicated: each session keeps the members its
        consolidation needs, and a casual turn never reinforces a curated memory. A repeat still
        reaches the short-term scent and the audit log (hard rule 4).
        """
        vec = self.encoder.encode(content)
        for existing, sim in self.vault.faiss_search(vec, k=1):
            if (
                sim >= self.dedup_threshold
                and existing.kind == "turn"
                and existing.session_id == session_id
            ):
                self.vault.reinforce([existing], self.dedup_reinforce, self.max_strength)
                self.short_term.add(vec)
                self.working.hold(session_id, [existing.id])
                self._audit(existing, content, now_iso(), deduped=True)
                return existing
        return self._store(
            Memory.make(
                vector=vec,
                kind="turn",
                audit_text=content,
                session_id=session_id,
                strength=strength,
            )
        )

    # ----- Recalling -----

    def recall(self, query: str, k: int | None = None) -> dict[str, Any]:
        """Search and decode relevant memories (design §8.1 recall)."""
        result = self.recall_engine.recall(query, k=k or self.default_k)
        return self._present(result)

    def associate(self, prompt: str, session_id: str = "", k: int = 3) -> dict[str, Any]:
        """What a prompt brings to mind, for automatic injection into the conversation.

        Unlike an explicit ``recall``, nobody asked for this, so it only speaks up when it has
        something: weak matches are dropped, and so is everything the session already holds.
        """
        result = self.recall_engine.recall(
            prompt,
            k=k,
            exclude=self.working.held(session_id),
            min_similarity=max(self.inject_min_similarity, self.recall_engine.min_similarity),
        )
        self.working.hold(session_id, [m.id for m in result.memories])
        return self._present(result)

    def wake(self, session_id: str = "", n: int = 6) -> dict[str, Any]:
        """What to have in mind when a session starts.

        Half are the strongest memories (long-held knowledge), the rest are whatever resonates
        with the short-term scent (what the last few days were about). The session's working
        memory starts over, because a new, cleared, or compacted context holds nothing yet.
        """
        self.working.clear(session_id)
        memories = self.recent(n)
        self.working.hold(session_id, [m.id for m in memories])
        return {
            "text": self.decoder.excerpt(memories),
            "sources": [memory_row(m) for m in memories],
        }

    def recent(self, n: int = 10) -> list[Memory]:
        """The memories closest to the surface right now (see ``wake``)."""
        strongest = sorted(
            self.vault.all(), key=lambda m: (m.strength, m.last_accessed_at), reverse=True
        )
        lately: list[Memory] = []
        if not self.short_term.is_empty:
            lately = self.recall_engine.recall(
                self.short_term.bundle(), k=n, reinforce=False, min_similarity=0.0
            ).memories
        picked: list[Memory] = []

        def take(pool: list[Memory], limit: int) -> None:
            for m in pool:
                if len(picked) >= limit:
                    return
                if not any(m.id == p.id or repeats(m, p) for p in picked):
                    picked.append(m)

        take(strongest, (n + 1) // 2)
        take(lately, n)
        take(strongest, n)
        return picked

    def _present(self, result: RecallResult) -> dict[str, Any]:
        """Decode a recall result into the reply every client gets."""
        output = self.decoder.decode(result)
        return {
            "text": output.text,
            "tier": output.tier,
            "llm_used": output.llm_used,
            "sources": [
                {"id": m.id, "audit_text": m.audit_text, "strength": round(m.strength, 3)}
                for m in result.memories
            ],
        }

    def forget(self, query: str, confirm: bool, k: int = 5) -> dict[str, Any]:
        """Archive memories matching the query (audit is preserved, design §8.1 forget).

        Only real matches qualify, and being looked up for deletion does not strengthen them.

        Args:
            query: What to forget.
            confirm: ``False`` only previews the matches.
            k: Most memories to archive at once.

        Returns:
            ``{"archived", "confirmed", "ids", "matches"}``.
        """
        result = self.recall_engine.recall(
            query, k=k, reinforce=False, min_similarity=self.forget_min_similarity
        )
        ids = [m.id for m in result.memories]
        if confirm:
            self.vault.archive(ids)
        return {
            "archived": len(ids) if confirm else 0,
            "confirmed": confirm,
            "ids": ids,
            "matches": [
                {"id": m.id, "text": m.line(150), "similarity": round(s, 3)}
                for m, s in zip(result.memories, result.similarities, strict=True)
            ],
        }

    def recall_session(self, session_id: str) -> str:
        """Restore the full audit for a specific session (design §8.1 recall_session)."""
        records = self.audit.by_session(session_id)
        return "\n".join(r.get("audit_text", "") for r in records)

    # ----- Looking inside -----

    def status(self) -> dict[str, Any]:
        """System statistics (design §8.1 status)."""
        mems = self.vault.all()
        strengths = [m.strength for m in mems]
        kinds: dict[str, int] = {}
        for m in mems:
            kinds[m.kind] = kinds.get(m.kind, 0) + 1
        return {
            "total_memories": len(mems),
            "archived": self.vault.count(include_archived=True) - len(mems),
            "kinds": kinds,
            "strength_avg": round(float(np.mean(strengths)), 3) if strengths else 0.0,
            "strength_max": round(float(np.max(strengths)), 3) if strengths else 0.0,
            "codebook_keys": len(self.codebook),
            "dim": self.codebook.dim,
            "embedding_model": self.vault.get_meta(_META_MODEL),
            "decoder": self.decoder.stats(),
            "short_term_norm": round(float(np.linalg.norm(self.short_term.raw)), 4),
            "active_sessions": len(self.working),
        }

    def dump(self, include_archived: bool = True) -> list[dict[str, Any]]:
        """Return all memories expanded with metadata (for the dashboard)."""
        return [memory_row(m) for m in self.vault.all(include_archived=include_archived)]

    def dashboard_stats(self) -> dict[str, Any]:
        """Dashboard aggregation."""
        return dashboard_stats(self.vault.all(include_archived=True), self.config)

    # ----- Moving and converting -----

    def export(self, out_path: str | Path) -> int:
        """Export audit data as JSONL (design §8.1 export). Returns the record count."""
        return self.audit.export_jsonl(out_path)

    def import_records(self, records: list[dict[str, Any]]) -> int:
        """Rebuild memories from exported audit records, keeping id, kind, and creation time.

        Memories already present are skipped, so importing the same file twice is harmless.

        Returns:
            Number of memories added.
        """
        added = 0
        for rec in records:
            text, mid = rec.get("audit_text", ""), rec.get("id")
            if not text or rec.get("deduped") or (mid and self.vault.get(mid)):
                continue
            mem = Memory.make(
                vector=self.encoder.encode(text),
                kind="explicit" if rec.get("kind") == "explicit" else "turn",
                audit_text=text,
                session_id=rec.get("session_id", ""),
                label=rec.get("label", ""),
            )
            mem.id = mid or mem.id
            mem.created_at = mem.last_accessed_at = rec.get("created_at") or mem.created_at
            # Not through _store: old memories are not what the last few days smell like.
            self.vault.insert(mem)
            self._audit(mem, text, mem.created_at)
            added += 1
        return added

    def reembed(self) -> int:
        """Rebuild every scent with the current embedder. Returns the count rebuilt.

        Use this after changing the embedding model: vectors saved in one model's space are
        meaningless to another. Turns and explicit memories are encoded again from their text.
        Summaries and merges are bundled again from their rebuilt sources, the way they were
        made. Metadata, strength, and the audit shadow are preserved.
        """
        mems = self.vault.all(include_archived=True)
        by_id = {m.id: m for m in mems}
        rebuilt: dict[str, np.ndarray] = {}

        def scent(m: Memory) -> np.ndarray | None:
            if m.id not in rebuilt:
                parts: list[np.ndarray] = []
                for source in (by_id[i] for i in m.source_ids if i in by_id):
                    vec = scent(source)
                    if vec is not None:
                        weight = source.strength if m.kind == "summary" else 1.0
                        parts.append(vec * weight)
                if parts:
                    rebuilt[m.id] = vsa.bundle(parts)
                elif m.audit_text:
                    rebuilt[m.id] = self.encoder.encode(m.audit_text)
            return rebuilt.get(m.id)

        for m in mems:
            scent(m)
        if rebuilt:
            self.vault.update_vectors(list(rebuilt.items()))
        self.short_term.clear()  # it was accumulated in the old model's space
        model = getattr(self.embedder, "model", None)
        if model is not None:
            self.vault.set_meta(_META_MODEL, model)
        return len(rebuilt)

    # ----- Closing -----

    def persist(self) -> None:
        """Persist volatile state to disk."""
        self.short_term.save(self.paths.short_term_path)

    def close(self) -> None:
        """Close the engine (save state + close connections)."""
        self.persist()
        self.vault.close()
