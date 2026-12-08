from pathlib import Path

import pytest

from docqa.config import Settings
from docqa.documents import discover_files, load_directory


def test_settings_from_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TOP_K", "7")
    monkeypatch.setenv("CHUNK_SIZE", "not-a-number")
    monkeypatch.setenv("RETRIEVAL_MODE", "BM25")
    monkeypatch.setenv("DATA_DIR", "my_docs")
    monkeypatch.setenv("AUTO_SYNC", "false")

    settings = Settings.from_env()

    assert settings.top_k == 7
    assert settings.chunk_size == 512  # invalid value falls back to default
    assert settings.retrieval_mode == "bm25"
    assert settings.data_dir == (tmp_path / "my_docs").resolve()
    assert settings.auto_sync is False


def test_invalid_choice_is_rejected(monkeypatch):
    monkeypatch.setenv("VECTOR_STORE", "pinecone")
    with pytest.raises(ValueError, match="VECTOR_STORE"):
        Settings.from_env()


def test_fingerprint_tracks_index_relevant_settings():
    base = Settings()
    assert base.index_fingerprint() == base.with_overrides(top_k=10).index_fingerprint()
    assert base.index_fingerprint() != base.with_overrides(chunk_size=256).index_fingerprint()
    assert base.index_fingerprint() != base.with_overrides(embed_model="other").index_fingerprint()


def test_discover_skips_hidden_unsupported_and_temp_files(tmp_path: Path):
    (tmp_path / "a.docx").write_text("x", encoding="utf-8")
    (tmp_path / "b.exe").write_text("x", encoding="utf-8")
    (tmp_path / "notes.md").write_text("x", encoding="utf-8")  # Markdown is not a legal format
    (tmp_path / "~$draft.docx").write_text("x", encoding="utf-8")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "c.txt").write_text("x", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "d.TXT").write_text("x", encoding="utf-8")

    names = [p.relative_to(tmp_path).as_posix() for p in discover_files(tmp_path)]
    assert names == ["a.docx", "sub/d.TXT"]


def test_documents_have_stable_ids_and_content_hashes(data_dir: Path):
    first = load_directory(data_dir).documents
    (data_dir / "quy_dinh.txt").touch()  # mtime change only
    second = load_directory(data_dir).documents

    assert [d.id_ for d in first] == [
        f"{f}::{i}" for f in ("bao_mat.txt", "quy_dinh.txt") for i in range(3)
    ]
    assert [d.hash for d in first] == [d.hash for d in second]
    assert first[0].metadata["source"] == "bao_mat.txt"
    assert first[0].metadata["section"] == "Điều 1. Chính sách mật khẩu"


def test_unreadable_file_is_reported_not_fatal(data_dir: Path):
    (data_dir / "broken.pdf").write_bytes(b"this is not a pdf")
    (data_dir / "empty.txt").write_text("   ", encoding="utf-8")

    result = load_directory(data_dir)

    sources = {d.metadata["source"] for d in result.documents}
    assert sources == {"bao_mat.txt", "quy_dinh.txt"}
    assert sorted(result.failed) == ["broken.pdf", "empty.txt"]


def test_hashing_embedding_is_local_and_lexical():
    from docqa.providers import HashingEmbedding, build_embed_model

    model = build_embed_model(Settings(embed_provider="hash"))
    assert isinstance(model, HashingEmbedding)
    a = model.get_text_embedding("Đăng ký biến động đất đai")
    b = model.get_query_embedding("đăng ký biến động")
    c = model.get_query_embedding("bảng giá đất của tỉnh")
    assert a == model.get_text_embedding("Đăng ký biến động đất đai")  # deterministic
    dot = lambda x, y: sum(p * q for p, q in zip(x, y, strict=True))  # noqa: E731
    assert dot(a, b) > dot(a, c)
    assert abs(dot(a, a) - 1.0) < 1e-9
