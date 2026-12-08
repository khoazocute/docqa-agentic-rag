import json

import pytest

from docqa.engine import DocQAEngine
from tests.conftest import FakeEmbedding, FakeLLM


def law(text: str) -> str:
    """A minimal legal text (three articles) whose first article says ``text``."""
    return (
        f"Điều 1. Nội dung chính\n{text}\n"
        "Điều 2. Hiệu lực\nVăn bản này có hiệu lực từ ngày ký.\n"
        "Điều 3. Tổ chức thực hiện\nCác đơn vị có trách nhiệm thi hành văn bản này.\n"
    )


# ----------------------------------------------------------------------- ingestion


def test_first_use_builds_and_persists_index(engine, settings):
    stats = engine.stats()

    assert stats.documents == 2
    assert stats.chunks >= 2
    current = (settings.storage_dir / "CURRENT").read_text(encoding="utf-8")
    manifest = json.loads(
        (settings.storage_dir / "versions" / current / "manifest.json").read_text("utf-8")
    )
    assert manifest["fingerprint"] == settings.index_fingerprint()


def test_sync_only_embeds_changed_files(engine, settings, fake_embed):
    engine.ensure_ready()
    embedded_before = len(fake_embed.embedded_texts)

    (settings.data_dir / "moi.txt").write_text(
        law("Nhân viên được nghỉ phép năm 12 ngày."), encoding="utf-8"
    )
    (settings.data_dir / "bao_mat.txt").write_text(law("Mật khẩu tối thiểu 16 ký tự."), "utf-8")
    (settings.data_dir / "quy_dinh.txt").unlink()

    report = engine.sync()

    assert report.added == ["moi.txt"]
    assert report.updated == ["bao_mat.txt"]
    assert report.deleted == ["quy_dinh.txt"]
    # One chunk per article of the changed files; unchanged articles are not re-embedded.
    assert len(fake_embed.embedded_texts) - embedded_before == 6
    assert {d.source for d in engine.list_documents()} == {"bao_mat.txt", "moi.txt"}

    again = engine.sync()
    assert not again.changed and again.unchanged == 6


def test_index_survives_restart(engine, settings):
    engine.ensure_ready()
    restarted = DocQAEngine(settings, llm=FakeLLM(), embed_model=FakeEmbedding())

    result = restarted.query("Mật khẩu phải có ít nhất bao nhiêu ký tự?")

    assert result.status == "ok"
    assert restarted.stats().index_version == engine.stats().index_version


def test_sync_on_fresh_engine_reports_the_initial_build(engine):
    report = engine.sync()
    assert report.mode == "rebuild"
    assert report.added == ["bao_mat.txt", "quy_dinh.txt"]


def test_failed_rebuild_keeps_previous_index(engine, settings, fake_embed):
    version = engine.stats().index_version
    fake_embed.fail = True

    with pytest.raises(RuntimeError):
        engine.rebuild()

    fake_embed.fail = False
    assert engine._storage.current_version() == version
    assert engine.query("Mật khẩu phải có ít nhất bao nhiêu ký tự?").status == "ok"


def test_failed_sync_does_not_corrupt_index(engine, settings, fake_embed):
    engine.ensure_ready()
    (settings.data_dir / "quy_dinh.txt").write_text(law("Nội dung mới hoàn toàn."), "utf-8")
    fake_embed.fail = True

    with pytest.raises(RuntimeError):
        engine.sync()

    fake_embed.fail = False
    # The persisted (old) version is reloaded, then the pending change is applied.
    assert engine.sync().updated == ["quy_dinh.txt"]


def test_changed_chunking_triggers_rebuild(engine, settings):
    first_version = engine.stats().index_version
    other = DocQAEngine(
        settings.with_overrides(chunk_size=256), llm=FakeLLM(), embed_model=FakeEmbedding()
    )
    assert other.stats().index_version != first_version


def test_engine_reloads_index_written_by_another_process(engine, settings):
    engine.ensure_ready()
    writer = DocQAEngine(settings, llm=FakeLLM(), embed_model=FakeEmbedding())
    (settings.data_dir / "moi.txt").write_text(
        law("Phụ cấp ăn trưa 50.000 đồng mỗi ngày."), encoding="utf-8"
    )
    writer.sync()

    assert "moi.txt" in {d.source for d in engine.list_documents()}


def test_only_previous_version_is_kept(engine, settings):
    for i in range(3):
        (settings.data_dir / f"f{i}.txt").write_text(law(f"Văn bản số {i}."), encoding="utf-8")
        engine.sync()
    assert len(list((settings.storage_dir / "versions").iterdir())) == 2


def test_add_and_remove_file(engine, settings):
    engine.ensure_ready()
    report = engine.add_file("../../evil name?.txt", law("Gửi xe miễn phí.").encode())
    assert report.added == ["uploads/evil name_.txt"]
    assert (settings.data_dir / "uploads" / "evil name_.txt").exists()

    assert engine.remove_file("uploads/evil name_.txt").deleted == ["uploads/evil name_.txt"]
    with pytest.raises(ValueError):
        engine.remove_file("../outside.txt")
    with pytest.raises(ValueError):
        engine.add_file("virus.exe", b"x")
    with pytest.raises(ValueError):
        engine.add_file("ghi_chu.md", b"# Markdown is not a legal format")


# ------------------------------------------------------------------------ querying


def test_answer_contains_citations_and_sources(engine):
    result = engine.query("Mật khẩu phải có ít nhất bao nhiêu ký tự?")

    assert result.status == "ok"
    assert "12 ký tự" in result.answer and "[1]" in result.answer
    assert result.sources[0].file == "bao_mat.txt"
    assert result.sources[0].cited is True
    assert {"retrieval", "generation", "total"} <= result.latency_ms.keys()


def test_low_similarity_question_skips_llm(engine, fake_llm):
    result = engine.query("Thủ đô nước Pháp tên gì?")

    assert result.status == "not_found"
    assert result.reason == "low_similarity"
    assert fake_llm.prompts == []


def test_llm_refusal_becomes_not_found(engine, fake_llm):
    fake_llm.forced_answer = "Tôi không tìm thấy thông tin này trong tài liệu đã cung cấp."
    result = engine.query("Mật khẩu phải có ít nhất bao nhiêu ký tự?")

    assert result.status == "not_found"
    assert result.reason == "answer_not_in_context"
    assert result.sources == []


def test_empty_corpus_returns_not_found(settings, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    engine = DocQAEngine(
        settings.with_overrides(data_dir=empty), llm=FakeLLM(), embed_model=FakeEmbedding()
    )

    assert engine.query("Bất kỳ câu hỏi nào?").status == "not_found"


def test_blank_question_is_rejected(engine):
    with pytest.raises(ValueError):
        engine.query("   ")


def test_query_embeddings_are_cached(engine, fake_embed):
    engine.ensure_ready()

    for mode in ("vector", "hybrid", "vector"):
        engine.retrieve("Mật khẩu bao nhiêu ký tự?", mode=mode)
    engine.retrieve("  mật khẩu   bao nhiêu ký tự? ", mode="hybrid")
    engine.retrieve("Câu khác", mode="bm25")  # BM25 needs no embedding

    assert fake_embed.queries == ["Mật khẩu bao nhiêu ký tự?"]


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_all_retrieval_modes_find_the_right_document(engine, mode):
    result = engine.retrieve("báo cáo sự cố bảo mật trong bao lâu", mode=mode)
    assert result.chunks[0].source == "bao_mat.txt"


@pytest.fixture
def qdrant_settings(settings, tmp_path):
    pytest.importorskip("qdrant_client")
    return settings.with_overrides(vector_store="qdrant", storage_dir=tmp_path / "qdrant_storage")


def qdrant_collections(engine):
    return sorted(c.name for c in engine._storage._qdrant().get_collections().collections)


def test_qdrant_backend_query_sync_and_reload(qdrant_settings, settings):
    engine = DocQAEngine(qdrant_settings, llm=FakeLLM(), embed_model=FakeEmbedding())
    result = engine.query("Mật khẩu phải có ít nhất bao nhiêu ký tự?")
    assert result.status == "ok"
    assert result.sources[0].vector_score is not None  # cosine similarity from Qdrant

    (settings.data_dir / "quy_dinh.txt").unlink()
    assert engine.sync().deleted == ["quy_dinh.txt"]
    assert [d.source for d in engine.list_documents()] == ["bao_mat.txt"]
    hits = engine.retrieve("Sinh viên thực tập mấy giờ", mode="vector").chunks
    assert all(c.source == "bao_mat.txt" for c in hits)  # deleted vectors are gone from Qdrant

    restarted = DocQAEngine(qdrant_settings, llm=FakeLLM(), embed_model=FakeEmbedding())
    assert restarted.query("Mật khẩu phải có ít nhất bao nhiêu ký tự?").status == "ok"


def test_qdrant_rebuild_replaces_collection(qdrant_settings):
    engine = DocQAEngine(qdrant_settings, llm=FakeLLM(), embed_model=FakeEmbedding())
    engine.ensure_ready()
    first = qdrant_collections(engine)

    engine.rebuild()
    second = qdrant_collections(engine)
    engine.rebuild()
    third = qdrant_collections(engine)

    assert len(first) == 1 and len(second) == 2  # current + previous kept for rollback
    assert len(third) == 2 and first[0] not in third  # older collections are dropped


def test_missing_qdrant_collection_triggers_rebuild(qdrant_settings):
    engine = DocQAEngine(qdrant_settings, llm=FakeLLM(), embed_model=FakeEmbedding())
    version = engine.stats().index_version
    client = engine._storage._qdrant()
    for name in qdrant_collections(engine):
        client.delete_collection(name)

    restarted = DocQAEngine(qdrant_settings, llm=FakeLLM(), embed_model=FakeEmbedding())
    assert restarted.stats().index_version != version
    assert restarted.query("Mật khẩu phải có ít nhất bao nhiêu ký tự?").status == "ok"


def test_low_similarity_refusal_says_what_the_system_covers(engine):
    from docqa.config import NOT_FOUND_MESSAGE, SCOPE_NOTE

    answer = engine.query("Thủ đô nước Pháp tên gì?").answer
    assert answer.startswith(NOT_FOUND_MESSAGE) and SCOPE_NOTE in answer


def test_a_refusal_keeps_the_models_explanation(engine, fake_llm):
    fake_llm.forced_answer = (
        "Tôi không tìm thấy thông tin này trong tài liệu đã cung cấp. "
        "Câu hỏi thuộc lĩnh vực lao động, ngoài phạm vi của Luật Đất đai."
    )
    result = engine.query("Mật khẩu phải có ít nhất bao nhiêu ký tự?")

    assert result.status == "not_found" and result.sources == []
    assert "lĩnh vực lao động" in result.answer


def test_a_partial_answer_that_starts_with_the_refusal_sentence_is_still_an_answer(
    engine, fake_llm
):
    fake_llm.forced_answer = (
        "Tôi không tìm thấy thông tin này trong tài liệu đã cung cấp. "
        "Tuy nhiên mật khẩu phải có ít nhất 12 ký tự [1]."
    )
    result = engine.query("Mật khẩu phải có ít nhất bao nhiêu ký tự?")

    assert result.status == "ok" and result.sources[0].cited is True


def test_a_question_naming_a_missing_article_is_told_so(engine, fake_llm):
    result = engine.query("Trích nguyên văn Điều 99 về mật khẩu.")

    # The fixture texts have Điều 1 to 3, so Điều 99 is missing; the LLM is called (the
    # similarity gate is skipped) and receives the note.
    assert fake_llm.prompts, "the LLM should have been called"
    assert "Văn bản chỉ có Điều 1 đến Điều 3; không có Điều 99" in fake_llm.prompts[-1]
    assert result.status in {"ok", "not_found"}


def test_an_existing_article_gets_no_note(engine, fake_llm):
    engine.query("Điều 2 quy định gì?")
    assert "Ghi chú của hệ thống" not in fake_llm.prompts[-1]
