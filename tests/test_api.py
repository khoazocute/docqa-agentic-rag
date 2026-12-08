import pytest
from fastapi.testclient import TestClient

from docqa.api.app import create_app
from docqa.engine import DocQAEngine
from tests.conftest import FakeEmbedding, FakeLLM


@pytest.fixture
def make_client(settings):
    def factory(**overrides):
        engine = DocQAEngine(
            settings.with_overrides(**overrides), llm=FakeLLM(), embed_model=FakeEmbedding()
        )
        return TestClient(create_app(lambda: engine))

    return factory


def test_health_and_stats(make_client):
    client = make_client()
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/stats").json()["documents"] == 2


def test_query_endpoint(make_client):
    client = make_client()
    body = client.post(
        "/query", json={"question": "Mật khẩu phải có ít nhất bao nhiêu ký tự?"}
    ).json()

    assert body["status"] == "ok"
    assert body["sources"][0]["file"] == "bao_mat.txt"


def test_query_validation(make_client):
    assert make_client().post("/query", json={"question": ""}).status_code == 422


def test_upload_list_delete(make_client):
    client = make_client()
    client.get("/stats")  # build the initial index first
    law = "\n".join(f"Điều {n}. Phí gửi xe loại {n}\nPhí là {n}00.000 đồng." for n in (1, 2, 3))
    files = {"file": ("gui_xe.txt", law.encode(), "text/plain")}

    assert client.post("/documents", files=files).json()["added"] == ["uploads/gui_xe.txt"]
    assert "uploads/gui_xe.txt" in [d["source"] for d in client.get("/documents").json()]
    assert client.delete("/documents/uploads/gui_xe.txt").json()["deleted"] == [
        "uploads/gui_xe.txt"
    ]
    assert client.delete("/documents/uploads/gui_xe.txt").status_code == 404


def test_upload_of_a_non_legal_text_is_reported(make_client):
    client = make_client()
    client.get("/stats")
    files = {"file": ("ghi_chu.txt", "Ghi chú họp nhóm tuần này.".encode(), "text/plain")}

    report = client.post("/documents", files=files).json()
    assert report["added"] == [] and report["failed"] == ["uploads/ghi_chu.txt"]
    assert client.post("/chat", json={"message": "x"}).status_code == 404  # no agent endpoint


def test_upload_rejects_bad_files(make_client):
    client = make_client(max_upload_mb=1)
    bad_type = client.post("/documents", files={"file": ("x.exe", b"MZ")})
    too_big = client.post("/documents", files={"file": ("big.txt", b"a" * (1024 * 1024 + 10))})
    assert bad_type.status_code == 400
    assert too_big.status_code == 400


def test_mutating_endpoints_require_api_key_when_configured(make_client):
    client = make_client(api_key="secret")

    assert client.post("/index/sync").status_code == 401
    assert client.post("/index/sync", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/index/sync", headers={"X-API-Key": "secret"}).status_code == 200
    assert (
        client.post("/query", json={"question": "mật khẩu"}).status_code == 200
    )  # reads stay open
