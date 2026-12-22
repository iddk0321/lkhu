"""The promises of the original design, checked end to end.

Each test names one thing lkhu was meant to do (v3 design doc, section in the docstring).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from lkhu.core import vsa
from lkhu.core.backup import BackupManager
from lkhu.core.codebook import Codebook, CodebookLostError
from lkhu.core.encoder import HashingEmbedder
from lkhu.core.engine import LkhuEngine, ModelMismatchError, initialize
from lkhu.core.metrics import estimate_tokens
from lkhu.eval.harness import build_engine
from lkhu.platform.paths import LkhuPaths

LONG = (
    "We should write the ingestion service in Python and keep its entry point in "
    "src/ingest/main.py, reading the queue, validating every record, and writing the results "
    "in batches so that nothing is lost when a worker restarts in the middle of a run. "
)


class NamedEmbedder(HashingEmbedder):
    """A hashing embedder that claims to be a particular model."""

    def __init__(self, model: str, dim: int = 1024):
        super().__init__(dim)
        self.model = model

    def embed(self, text: str) -> np.ndarray:
        return super().embed(f"{self.model} {text}")


@pytest.fixture
def engine(tmp_path):
    eng = build_engine(tmp_path, HashingEmbedder(dim=1024))
    yield eng
    eng.close()


# ── Working memory: a session is not told what it already knows (§2.1-1) ─────


def test_a_memory_is_injected_once_per_session(engine) -> None:
    engine.remember("the primary database is PostgreSQL", kind="decision")
    first = engine.associate("which primary database is it", session_id="s")
    again = engine.associate("which primary database is it", session_id="s")
    other = engine.associate("which primary database is it", session_id="other")
    assert "PostgreSQL" in first["text"]
    assert again["text"] == ""
    assert "PostgreSQL" in other["text"]


def test_a_prompt_does_not_recall_the_same_conversation(engine) -> None:
    engine.observe("the primary database is PostgreSQL", session_id="s")
    assert engine.associate("primary database PostgreSQL", session_id="s")["sources"] == []


def test_compaction_empties_working_memory(engine) -> None:
    engine.remember("the primary database is PostgreSQL")
    engine.associate("primary database", session_id="s")
    assert "PostgreSQL" in engine.wake(session_id="s")["text"]


def test_unrelated_memories_are_not_injected(engine) -> None:
    engine.remember("the primary database is PostgreSQL")
    assert engine.associate("banana bread recipe", session_id="s")["text"] == ""


# ── Short-term memory: a new session starts with what was going on (§2.2) ────


def test_waking_up_brings_back_recent_topics(engine) -> None:
    for i in range(12):
        engine.remember(f"old curated fact number {i} about subject{i}")
    engine.short_term.clear()  # weeks later, none of that is recent
    for text in ("payment webhook retries", "payment webhook signature", "payment webhook logs"):
        engine.observe(text, session_id="yesterday")
    text = engine.wake(session_id="today")["text"]
    assert "payment webhook" in text
    assert "old curated fact" in text


# ── Decoder: bounded output, Tier 2 really works (§7.3) ──────────────────────


def test_tier2_reads_facts_out_of_a_real_scent(engine) -> None:
    engine.observe(LONG, session_id="a")
    out = engine.recall("ingestion service Python src/ingest/main.py")
    assert out["tier"] == 2
    assert "FILE=src/ingest/main.py" in out["text"]
    assert "LANGUAGE=Python" in out["text"]


def test_long_memories_never_reach_the_reader_whole(engine) -> None:
    for i in range(5):
        engine.observe(f"topic{i} " + LONG * 5, session_id=f"s{i}")
    out = engine.recall("ingestion service Python", k=5)
    assert len(out["text"].splitlines()) == 6  # the facts, then a line for each memory
    assert estimate_tokens(out["text"]) < 250
    assert engine.status()["decoder"]["tokens_saved"] > 1000


# ── Consolidation: the summary says something (§7.4) ─────────────────────────


def test_summary_carries_words_from_its_session(engine) -> None:
    for text in ("api uses rest", "api auth uses jwt", "api errors use json"):
        engine.observe(text, session_id="s")
    engine.lifecycle.run_daily()
    (summary,) = [m for m in engine.vault.all() if m.kind == "summary"]
    assert "api" in summary.audit_text
    assert "session" not in summary.audit_text


def test_continued_session_is_consolidated_again(engine) -> None:
    for text in ("api uses rest", "auth uses jwt", "errors use json"):
        engine.observe(text, session_id="s")
    engine.lifecycle.run_daily()
    engine.observe("deploys go through github actions", session_id="s")
    engine.lifecycle.run_daily()
    summaries = [m for m in engine.vault.all() if m.kind == "summary"]
    assert len(summaries) == 1
    assert len(summaries[0].source_ids) == 4


def test_recall_does_not_repeat_a_summary_and_its_members(engine) -> None:
    for text in ("api uses rest", "api auth uses jwt", "api errors use json"):
        engine.observe(text, session_id="s")
    engine.lifecycle.run_daily()
    shown = engine.recall_engine.recall("api", k=5).memories
    lines = "\n".join(m.line() for m in shown)
    assert lines.count("api uses rest") == 1
    assert "api auth uses jwt" in lines and "api errors use json" in lines  # nothing lost either


# ── Forgetting follows the calendar (§2.1-4) ─────────────────────────────────


def _pretend_last_run(engine, **ago) -> None:
    stamp = (datetime.now(UTC) - timedelta(**ago)).isoformat()
    engine.paths.lifecycle_state_path.write_text(
        json.dumps({"last_daily": stamp, "last_weekly": stamp})
    )


def test_decay_covers_the_days_the_machine_was_off(engine) -> None:
    mem = engine.remember("a fact")
    _pretend_last_run(engine, days=5)
    engine.lifecycle.run_due()
    assert engine.vault.get(mem.id).strength == pytest.approx(1.3 * 0.99**5, rel=1e-3)


def test_a_long_break_does_not_erase_everything(engine) -> None:
    mem = engine.remember("a fact")
    engine.vault.set_created_at(mem.id, "2000-01-01T00:00:00+00:00")
    _pretend_last_run(engine, days=400)
    engine.lifecycle.run_due()
    assert not engine.vault.get(mem.id).archived


def test_sessions_from_before_a_break_are_still_consolidated(engine) -> None:
    old = (datetime.now(UTC) - timedelta(days=6)).isoformat()
    for text in ("api uses rest", "auth uses jwt", "errors use json"):
        engine.vault.set_created_at(engine.observe(text, session_id="s").id, old)
    _pretend_last_run(engine, days=6)
    assert engine.lifecycle.run_due()["daily"]["consolidated"] == 1


# ── forget only forgets what was meant (§8.1) ────────────────────────────────


def test_forget_leaves_unrelated_memories_alone(engine) -> None:
    keep = engine.remember("the primary database is PostgreSQL")
    res = engine.forget("banana bread recipe", confirm=True)
    assert res["archived"] == 0
    assert not engine.vault.get(keep.id).archived


def test_forget_previews_without_strengthening(engine) -> None:
    mem = engine.remember("the primary database is PostgreSQL")
    res = engine.forget("primary database PostgreSQL", confirm=False)
    assert [m["id"] for m in res["matches"]] == [mem.id]
    assert engine.vault.get(mem.id).strength == pytest.approx(1.3)


def test_remember_keeps_what_kind_of_memory_it_is(engine) -> None:
    engine.remember("use PostgreSQL as the database", kind="decision")
    assert engine.recall("PostgreSQL database")["text"].startswith("[decision] ")


# ── The codebook is sacrosanct (§6.2) ────────────────────────────────────────


@pytest.fixture
def store(tmp_path):
    initialize(base=tmp_path)
    engine = LkhuEngine.open(HashingEmbedder(1024), base=tmp_path)
    engine.remember("a fact")
    checksum = engine.codebook.checksum
    engine.close()
    return LkhuPaths(base=tmp_path), checksum


@pytest.mark.parametrize("damage", ["delete", "corrupt"])
def test_a_lost_codebook_comes_back_from_its_backup(store, damage) -> None:
    paths, checksum = store
    if damage == "delete":
        paths.codebook_path.unlink()
    else:
        paths.codebook_path.write_bytes(b"garbage")
    info = initialize(base=paths.data_dir)
    assert info["codebook_restored"] and not info["codebook_created"]
    assert Codebook.load(paths.codebook_path).checksum == checksum


def test_a_new_codebook_is_never_made_for_existing_memories(store) -> None:
    paths, _ = store
    for path in (paths.codebook_path, *paths.codebook_backup_targets()):
        path.unlink()
    with pytest.raises(CodebookLostError):
        initialize(base=paths.data_dir)


def test_recovery_ignores_the_backup_of_another_store(store) -> None:
    paths, _ = store
    foreign = Codebook.generate(["K_FILE"], dim=1024, seed=1)
    for path in (paths.codebook_path, *paths.codebook_backup_targets()):
        path.unlink()
        path.with_name(path.name + ".meta.json").unlink()
    foreign.save(paths.codebook_backup_path)
    with pytest.raises(CodebookLostError):
        LkhuEngine.open(HashingEmbedder(1024), base=paths.data_dir)


def test_another_stores_backup_is_never_overwritten(tmp_path) -> None:
    shared = tmp_path / "Documents" / "codebook.backup.npy"
    books = [Codebook.generate(["K_FILE"], dim=64, seed=s) for s in (1, 2)]
    for i, book in enumerate(books):
        path = tmp_path / str(i) / "codebook.npy"
        book.save(path, backups=[shared])
    assert Codebook.load(shared).checksum == books[0].checksum
    lost = tmp_path / "1" / "codebook.npy"
    lost.unlink()
    restored = Codebook.recover(lost, [shared], checksum=books[1].checksum)
    assert restored is not None and restored.checksum == books[1].checksum


# ── Switching the embedding model (CLAUDE.md, encoder.model) ─────────────────


def test_a_model_switch_is_noticed_and_reembed_fixes_it(tmp_path) -> None:
    initialize(base=tmp_path)
    old = LkhuEngine.open(NamedEmbedder("old"), base=tmp_path)
    for text in ("api uses rest", "auth uses jwt", "errors use json"):
        old.observe(text, session_id="s")
    old.lifecycle.run_daily()
    old.close()

    with pytest.raises(ModelMismatchError):
        LkhuEngine.open(NamedEmbedder("new"), base=tmp_path)

    new = LkhuEngine.open(NamedEmbedder("new"), base=tmp_path, allow_model_change=True)
    new.reembed()
    turns = [m for m in new.vault.all() if m.kind == "turn"]
    (summary,) = [m for m in new.vault.all() if m.kind == "summary"]
    # The summary is the sum of its rebuilt members, not the embedding of its own caption.
    expected = vsa.bundle([m.vector * m.strength for m in turns])
    assert vsa.cosine(summary.vector, expected) == pytest.approx(1.0, abs=1e-5)
    new.close()
    LkhuEngine.open(NamedEmbedder("new"), base=tmp_path).close()


# ── Snapshots (§10.2) and older stores ───────────────────────────────────────


def test_daily_run_takes_a_restorable_snapshot(engine) -> None:
    engine.remember("a fact worth keeping")
    engine.lifecycle.run_daily()
    (snapshot,) = BackupManager(engine.paths).snapshots("daily")
    db = sqlite3.connect(snapshot / "memories.db")
    assert db.execute("SELECT audit_text FROM memories").fetchall() == [("a fact worth keeping",)]
    db.close()
    assert Codebook.load(snapshot / "codebook.npy").checksum == engine.codebook.checksum


def test_snapshots_rotate(engine) -> None:
    backups = BackupManager(engine.paths, retention={"daily": 2})
    start = datetime(2026, 1, 1, tzinfo=UTC)
    for day in range(4):
        backups.snapshot("daily", now=start + timedelta(days=day))
    assert [p.name[:8] for p in backups.snapshots("daily")] == ["20260103", "20260104"]


def test_a_store_from_0_1_0_opens(tmp_path) -> None:
    initialize(base=tmp_path)
    vec = HashingEmbedder(1024).embed("old memory")
    db = sqlite3.connect(tmp_path / "memories.db")
    db.execute(
        """CREATE TABLE memories (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL,
            vector BLOB NOT NULL, strength REAL NOT NULL, created_at TEXT NOT NULL,
            last_accessed_at TEXT NOT NULL, access_count INTEGER NOT NULL DEFAULT 0,
            session_id TEXT NOT NULL DEFAULT '', kind TEXT NOT NULL DEFAULT 'turn',
            audit_text TEXT NOT NULL DEFAULT '', source_ids TEXT NOT NULL DEFAULT '[]',
            archived INTEGER NOT NULL DEFAULT 0)"""
    )
    now = datetime.now(UTC).isoformat()
    db.execute(
        "INSERT INTO memories (id, vector, strength, created_at, last_accessed_at, audit_text) "
        "VALUES ('x', ?, 1.0, ?, ?, 'old memory')",
        (vec.tobytes(), now, now),
    )
    db.commit()
    db.close()
    engine = LkhuEngine.open(HashingEmbedder(1024), base=tmp_path)
    assert engine.recall("old memory")["text"] == "old memory"
    engine.close()


def test_import_restores_kind_and_age_and_is_repeatable(engine, tmp_path) -> None:
    engine.remember("use PostgreSQL", kind="decision", session_id="s")
    engine.observe("a normal turn in the session", session_id="s")
    out = tmp_path / "export.jsonl"
    engine.export(out)
    records = [json.loads(line) for line in out.read_text("utf-8").splitlines()]
    other = build_engine(tmp_path / "other", HashingEmbedder(dim=1024))
    assert other.import_records(records) == 2
    assert other.import_records(records) == 0
    before = {m.id: (m.kind, m.label, m.created_at) for m in engine.vault.all()}
    after = {m.id: (m.kind, m.label, m.created_at) for m in other.vault.all()}
    assert before == after
    other.close()
