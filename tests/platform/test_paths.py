"""Phase 2 — platform path layer tests.

A single gateway that guarantees no hardcoded paths (hard rule 1). All artifacts
must live under data_dir.
"""

from __future__ import annotations

from pathlib import Path

from lkhu.platform.paths import LkhuPaths


def test_explicit_base_roots_data_dir(tmp_path) -> None:
    paths = LkhuPaths(base=tmp_path)
    assert paths.data_dir == tmp_path


def test_env_override(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LKHU_DATA", str(tmp_path / "custom"))
    paths = LkhuPaths()
    assert paths.data_dir == tmp_path / "custom"


def test_default_uses_platformdirs(monkeypatch) -> None:
    monkeypatch.delenv("LKHU_DATA", raising=False)
    paths = LkhuPaths()
    assert "lkhu" in str(paths.data_dir).lower()


def test_runtime_artifacts_under_data_dir(tmp_path) -> None:
    paths = LkhuPaths(base=tmp_path)
    for p in [
        paths.codebook_path,
        paths.codebook_backup_path,
        paths.db_path,
        paths.short_term_path,
        paths.audit_dir,
        paths.backups_dir,
        paths.logs_dir,
    ]:
        assert Path(p).is_relative_to(paths.data_dir)


def test_tertiary_codebook_backup_is_in_documents_for_the_main_store(monkeypatch) -> None:
    monkeypatch.delenv("LKHU_DATA", raising=False)
    targets = LkhuPaths().codebook_backup_targets()
    assert len(targets) == 2  # plus the original: three copies
    assert targets[1].parent == Path.home() / "Documents"


def test_relocated_store_never_touches_documents(monkeypatch, tmp_path) -> None:
    """A test run or a second store must not overwrite the main store's backup."""
    monkeypatch.setenv("LKHU_DATA", str(tmp_path / "env"))
    for paths in (LkhuPaths(), LkhuPaths(base=tmp_path / "base")):
        targets = paths.codebook_backup_targets()
        assert len(set(targets)) == 2
        assert all(t.is_relative_to(paths.data_dir) for t in targets)


def test_explicit_base_ignores_the_users_config(tmp_path) -> None:
    assert LkhuPaths(base=tmp_path).config_path.is_relative_to(tmp_path)


def test_ensure_creates_directories(tmp_path) -> None:
    paths = LkhuPaths(base=tmp_path / "deep" / "nested")
    paths.ensure()
    assert paths.data_dir.is_dir()
    assert paths.audit_dir.is_dir()
    assert paths.backups_dir.is_dir()
    assert paths.logs_dir.is_dir()
