"""공개 배포 보호 장치 테스트. 네트워크·모델·API 키를 쓰지 않는다."""

import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from web import fastapi_app, security

TOKEN = "test-admin-token-0123456789abcdef"
PROFILE = {
    "age": 30,
    "region": "경남",
    "business_stage": "예비창업",
    "business_field": "IT",
    "target_type": "청년",
}


class FakeGraph:
    def __init__(self):
        self.calls = 0
        self.error = None
        self.delay = 0

    def stream(self, state):
        yield {"generate": self.invoke(state)}

    def invoke(self, state):
        self.calls += 1
        time.sleep(self.delay)
        if self.error:
            raise self.error
        return {"answer": "답변", "final_docs": [], "reasoning_trace": [], "structured_facts": []}


@pytest.fixture
def graph(monkeypatch):
    fake = FakeGraph()
    monkeypatch.setenv("ADMIN_TOKEN", TOKEN)
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "100")
    monkeypatch.setenv("RATE_LIMIT_PER_DAY_TOTAL", "1000")
    monkeypatch.delenv("TRUSTED_PROXY_HOPS", raising=False)
    monkeypatch.setattr(fastapi_app, "graph_app", fake)
    monkeypatch.setattr(fastapi_app, "llm", None)
    monkeypatch.setattr(fastapi_app, "cfg", SimpleNamespace(LLM_PROVIDER="google", LLM_MODEL_NAME="m"))
    security.rate_limiter.reset()
    return fake


@pytest.fixture
def client(graph):
    # with 문을 쓰지 않으므로 모델을 불러오는 startup 이벤트는 실행되지 않는다.
    return TestClient(fastapi_app.app)


ADMIN_CALLS = [
    ("GET", "/api/llm/config", None),
    ("POST", "/api/llm/config", {"provider": "transformers", "model": "evil/qwen-instruct"}),
    ("GET", "/api/admin/rebuild-index", None),
    ("POST", "/api/admin/rebuild-index", None),
    ("POST", "/api/match", {"profile": PROFILE, "use_cache": False}),
]


@pytest.mark.parametrize("method,path,body", ADMIN_CALLS)
@pytest.mark.parametrize("server_token", [TOKEN, "", "short"])
@pytest.mark.parametrize("sent", [None, "", "short", "wrong-token-0123456789abcdef"])
def test_admin_actions_rejected(client, monkeypatch, method, path, body, server_token, sent):
    monkeypatch.setenv("ADMIN_TOKEN", server_token)
    ran = []
    monkeypatch.setattr(fastapi_app, "_rebuild_runtime_with_cfg", lambda *_: ran.append("llm"))
    monkeypatch.setattr(fastapi_app, "_perform_rebuild_index_job", lambda: ran.append("rebuild"))
    headers = {} if sent is None else {"X-Admin-Token": sent}
    assert client.request(method, path, json=body, headers=headers).status_code == 403
    assert ran == []


def test_admin_token_allows_rebuild(client, monkeypatch):
    ran = []
    monkeypatch.setattr(fastapi_app, "_run_rebuild_index_job", lambda: ran.append(1))
    monkeypatch.setattr(fastapi_app, "rebuild_status", {"running": False})
    headers = {"X-Admin-Token": TOKEN}
    assert client.post("/api/admin/rebuild-index", headers=headers).json()["status"] == "queued"
    assert ran == [1]
    assert client.get("/api/llm/config", headers=headers).status_code == 200


def test_chat_and_match_still_work(client):
    assert client.post("/api/chat", json={"question": "지원사업"}).json()["answer"] == "답변"
    assert client.post("/api/match", json={"profile": PROFILE}).json()["status"] == "SUCCESS"
    stream = client.post("/api/chat/stream", json={"question": "지원사업"}).text
    assert "event: final" in stream and "답변" in stream


@pytest.mark.parametrize("path", ["/api/chat", "/api/match"])
def test_errors_do_not_leak_details(client, graph, path):
    graph.error = RuntimeError("https://api.example/?serviceKey=SECRET")
    res = client.post(path, json={"question": "지원사업"})
    assert res.status_code == 500
    assert "SECRET" not in res.text


def test_stream_errors_do_not_leak_details(client, monkeypatch):
    def broken(**_):
        raise RuntimeError("SECRET")
        yield

    monkeypatch.setattr(fastapi_app, "_stream_agentic_chat", broken)
    res = client.post("/api/chat/stream", json={"question": "지원사업"})
    assert "event: error" in res.text
    assert "SECRET" not in res.text


def test_rate_limit_per_client_and_spoofed_header(client, graph, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "2")
    codes = [
        client.post(
            "/api/chat", json={"question": "q"}, headers={"X-Forwarded-For": f"1.1.1.{i}"}
        ).status_code
        for i in range(3)
    ]
    assert codes == [200, 200, 429]
    assert graph.calls == 2


def test_daily_total_applies_across_clients_and_window_expires(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1")
    monkeypatch.setenv("RATE_LIMIT_PER_DAY_TOTAL", "2")
    limiter = security.RateLimiter()
    limiter.check("a", now=0)
    with pytest.raises(HTTPException):
        limiter.check("a", now=59)
    limiter.check("a", now=60)
    with pytest.raises(HTTPException):
        limiter.check("b", now=61)
    limiter.check("b", now=86400)


def test_proxy_hops_use_rightmost_address(monkeypatch):
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    request = SimpleNamespace(
        headers=SimpleNamespace(getlist=lambda _: ["6.6.6.6, 2.2.2.2"]),
        client=SimpleNamespace(host="10.0.0.1"),
    )
    assert security.client_ip(request) == "2.2.2.2"


def test_health_and_ready(client, monkeypatch):
    assert client.get("/api/ready").status_code == 503
    assert client.get("/api/health").json()["status"] == "degraded"
    monkeypatch.setattr(fastapi_app, "llm", SimpleNamespace(client=object(), backend="google"))
    assert client.get("/api/ready").status_code == 200
    assert client.get("/api/health").json()["status"] == "ok"


def test_health_responds_and_second_request_is_refused_while_busy(client, graph, monkeypatch):
    monkeypatch.setenv("WORK_SLOT_WAIT_SECONDS", "0.05")
    graph.delay = 1.0
    monkeypatch.setattr(fastapi_app, "_rebuild_runtime_with_cfg", lambda *_: None)
    first = []
    with client:  # 같은 이벤트 루프를 공유해야 서버 멈춤을 재현할 수 있다.
        monkeypatch.setattr(fastapi_app, "graph_app", graph)
        worker = threading.Thread(
            target=lambda: first.append(client.post("/api/chat", json={"question": "q"}))
        )
        worker.start()
        while not graph.calls:
            time.sleep(0.01)
        started = time.monotonic()
        assert client.get("/api/health").status_code == 200
        assert time.monotonic() - started < 0.5
        assert client.post("/api/chat", json={"question": "q"}).status_code == 503
        worker.join()
    assert first[0].status_code == 200


def test_question_length_limited(client, graph):
    assert client.post("/api/chat", json={"question": "가" * 1001}).status_code == 422
    assert graph.calls == 0


VISITOR_TEXT = "홍길동 010-0000-0000 지원사업 알려줘"


@pytest.mark.parametrize("path", ["/api/chat", "/api/chat/stream"])
@pytest.mark.parametrize("fails", [False, True])
def test_visitor_question_is_not_logged(client, graph, capfd, caplog, path, fails):
    if fails:
        graph.error = RuntimeError(f"bad request: {VISITOR_TEXT}")
    client.post(path, json={"question": VISITOR_TEXT})
    out = capfd.readouterr()
    logged = out.out + out.err + caplog.text
    assert "[chat] mode=" in logged
    assert "홍길동" not in logged and "010-0000" not in logged
    if fails:
        assert "RuntimeError at " in logged


def test_llm_failure_hides_question_and_error_text(capfd):
    from agentic_hybrid.main_agentic import SimpleLLM
    from agentic_hybrid.nodes.generate_node import generate_node

    def fail(**_):
        raise RuntimeError(f"SECRET {VISITOR_TEXT}")

    llm = SimpleLLM.__new__(SimpleLLM)
    llm.cfg = SimpleNamespace(LLM_MODEL_NAME="m", LLM_TEMPERATURE=0.0, LLM_MAX_TOKENS=100)
    llm.backend, llm.last_error, llm.init_error = "openai", None, None
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fail)))
    llm.model = llm.tokenizer = llm.hf_model_name = None

    docs = [{"title": "공고", "content": "지원 내용", "metadata": {"type": "announcement"}}]
    state = {"question": VISITOR_TEXT, "user_question": VISITOR_TEXT, "retrieved_docs": docs, "reasoning_trace": []}
    result = generate_node(state, llm)

    out = capfd.readouterr()
    assert "[LLM complete error]" in out.out and "RuntimeError" in out.out
    assert "홍길동" not in out.out + out.err
    assert "SECRET" not in out.out + out.err + str(result["reasoning_trace"]) + result["answer"]
