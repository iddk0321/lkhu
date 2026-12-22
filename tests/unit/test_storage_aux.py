"""Phase 3 — Audit / ShortTerm / WorkingMemory tests."""

from __future__ import annotations

import numpy as np

from lkhu.core import vsa
from lkhu.core.audit import AuditLog
from lkhu.core.short_term import ShortTermBundle
from lkhu.core.working_memory import WorkingMemories, WorkingMemory

DIM = 32


# ----- AuditLog -----


def test_audit_append_and_read_all(tmp_path) -> None:
    log = AuditLog(tmp_path / "audit")
    log.append({"id": "1", "session_id": "s1", "audit_text": "first memory"})
    log.append({"id": "2", "session_id": "s2", "audit_text": "second"})
    records = list(log.read_all())
    assert len(records) == 2
    assert {r["id"] for r in records} == {"1", "2"}


def test_audit_monthly_file_layout(tmp_path) -> None:
    log = AuditLog(tmp_path / "audit")
    log.append({"id": "1", "audit_text": "x", "created_at": "2026-03-15T10:00:00+00:00"})
    f = tmp_path / "audit" / "2026-03" / "15.jsonl"
    assert f.exists()


def test_audit_by_session(tmp_path) -> None:
    log = AuditLog(tmp_path / "audit")
    log.append({"id": "1", "session_id": "A", "audit_text": "a"})
    log.append({"id": "2", "session_id": "B", "audit_text": "b"})
    log.append({"id": "3", "session_id": "A", "audit_text": "c"})
    got = log.by_session("A")
    assert len(got) == 2
    assert {r["id"] for r in got} == {"1", "3"}


# ----- ShortTermBundle -----


def test_short_term_membership() -> None:
    st = ShortTermBundle(dim=DIM)
    rng = np.random.default_rng(0)
    members = [vsa.normalize(rng.standard_normal(DIM).astype(np.float32)) for _ in range(3)]
    outsider = vsa.normalize(rng.standard_normal(DIM).astype(np.float32))
    for m in members:
        st.add(m)
    b = st.bundle()
    for m in members:
        assert vsa.cosine(b, m) > vsa.cosine(b, outsider)


def test_short_term_decay_reduces_norm() -> None:
    st = ShortTermBundle(dim=DIM)
    rng = np.random.default_rng(1)
    st.add(vsa.normalize(rng.standard_normal(DIM).astype(np.float32)))
    before = float(np.linalg.norm(st.raw))
    st.decay(0.7)
    after = float(np.linalg.norm(st.raw))
    assert after < before
    assert np.isclose(after, before * 0.7, atol=1e-5)


def test_short_term_save_load_roundtrip(tmp_path) -> None:
    st = ShortTermBundle(dim=DIM)
    rng = np.random.default_rng(2)
    st.add(vsa.normalize(rng.standard_normal(DIM).astype(np.float32)))
    path = tmp_path / "short_term.npy"
    st.save(path)

    st2 = ShortTermBundle.load(path, dim=DIM)
    assert np.allclose(st2.raw, st.raw)


def test_short_term_load_missing_is_empty(tmp_path) -> None:
    st = ShortTermBundle.load(tmp_path / "nope.npy", dim=DIM)
    assert np.linalg.norm(st.raw) == 0.0


# ----- WorkingMemory -----


def test_working_memory_evicts_oldest() -> None:
    wm = WorkingMemory(max_turns=3)
    wm.hold([f"m{i}" for i in range(5)])
    assert wm.held == ["m2", "m3", "m4"]


def test_working_memory_reholding_refreshes_position() -> None:
    wm = WorkingMemory(max_turns=2)
    wm.hold(["a", "b"])
    wm.hold(["a"])
    wm.hold(["c"])
    assert wm.held == ["a", "c"]


def test_working_memory_idle() -> None:
    wm = WorkingMemory(max_turns=10)
    wm.hold(["x"], at=1000.0)
    assert wm.is_idle(idle_minutes=30, now=1000.0 + 31 * 60)
    assert not wm.is_idle(idle_minutes=30, now=1000.0 + 10 * 60)


def test_working_memories_are_separate_per_session() -> None:
    wms = WorkingMemories()
    wms.hold("s1", ["a"])
    wms.hold("s2", ["b"])
    wms.hold("", ["c"])  # no session, nothing to hold it in
    assert wms.held("s1") == {"a"}
    assert wms.held("") == set()
    wms.clear("s1")
    assert wms.held("s1") == set()
    assert wms.held("s2") == {"b"}


def test_working_memories_forget_idle_sessions() -> None:
    wms = WorkingMemories(idle_minutes=0)
    wms.hold("s1", ["a"])
    assert wms.held("s1") == set()
