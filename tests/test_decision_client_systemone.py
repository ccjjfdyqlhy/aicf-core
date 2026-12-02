"""原生 typed-decision 通道（infra/decision/client）测试。

用一个假的 llama-server（http.server）验证三件事：
  1. 请求体长什么样（state / questions / files）
  2. 响应怎么读回来（answers / model / latency）
  3. 探针怎么区分"有决策头"(400) 和 "没有"(501)

不连真模型、不需要网络（127.0.0.1 上的临时端口）。
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aicf.infra.decision.client import (  # noqa: E402
    DecisionClient,
    DecisionUnavailable,
)


class _Handler(BaseHTTPRequestHandler):
    """一个只会说 /v1/systemone 的假 llama-server。"""

    #: 收到的请求体（测试用来断言请求长什么样）
    received: dict = {}

    #: 空 body 探针的 HTTP 状态码：400 = 有决策头，501 = 没有
    probe_status = 400

    def log_message(self, *args):  # noqa: D102 - 测试里不要日志
        pass

    def _send(self, status: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/props":
            self._send(200, {"model_path": "/models/h2o-lightning-4b-Q8_0.gguf"})
            return
        self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            body = {}

        if self.path != "/v1/systemone":
            self._send(404, {"error": "not found"})
            return

        type(self).received = body
        if not body:
            # 探针：空 body。有决策头的模型会抱怨 state 缺失（400），
            # 没有决策头的模型直接 501。
            self._send(type(self).probe_status, {"error": "probe"})
            return

        self._send(200, {
            "model": "h2oai/h2o-lightning-4b",
            "answers": {
                "q1": {"type": "choice", "choice": "A",
                       "probabilities": {"A": 0.7, "B": 0.3},
                       "confidence": 0.4},
            },
            "usage": {"input_tokens": 412, "output_tokens": 0},
        })


@pytest.fixture
def fake_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _Handler.received = {}
    _Handler.probe_status = 400
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_systemone_posts_the_body_and_reads_the_answer(fake_server):
    client = DecisionClient(fake_server)
    raw = client.systemone({
        "state": "邮件正文",
        "questions": {"q1": {"type": "choice", "instructions": "分派给谁？",
                             "criteria": {"A": "billing", "B": "technical"}}},
        "files": ["data:image/png;base64,AAA"],
    })
    # 请求体原样送过去了
    assert _Handler.received["state"] == "邮件正文"
    assert _Handler.received["questions"]["q1"]["type"] == "choice"
    assert _Handler.received["files"] == ["data:image/png;base64,AAA"]
    # 答案读回来了
    assert raw.answers["q1"]["choice"] == "A"
    assert raw.answers["q1"]["probabilities"] == {"A": 0.7, "B": 0.3}
    assert raw.model == "h2oai/h2o-lightning-4b"
    assert raw.latency_ms >= 0


def test_systemone_rejects_an_empty_body(fake_server):
    client = DecisionClient(fake_server)
    with pytest.raises(DecisionUnavailable):
        client.systemone({})


def test_the_probe_accepts_a_model_with_a_decision_head(fake_server):
    client = DecisionClient(fake_server)
    ok, reason = client.systemone_supported(
        expect_model_path="/models/h2o-lightning-4b-Q8_0.gguf")
    assert ok is True
    assert reason == ""


def test_the_probe_rejects_a_model_without_a_decision_head(fake_server):
    _Handler.probe_status = 501
    client = DecisionClient(fake_server)
    ok, reason = client.systemone_supported()
    assert ok is False
    assert reason


def test_the_probe_checks_the_model_identity(fake_server):
    """端口上跑着别的模型 —— 不能把它的答案当成自己模型的。"""
    client = DecisionClient(fake_server)
    ok, reason = client.systemone_supported(
        expect_model_path="/models/some-other-model.gguf")
    assert ok is False
    assert "not loaded" in reason


def test_the_error_carries_the_http_status_code(fake_server):
    """路由要靠状态码判断"该退回 logprobs 通道"。"""
    _Handler.probe_status = 501
    client = DecisionClient(fake_server)
    with pytest.raises(DecisionUnavailable) as excinfo:
        client._post_json("/v1/systemone", {})
    assert excinfo.value.status_code == 501


# ── 通道切换：decision-only 构建必须自动路由到 /v1/systemone ──

def test_decide_routes_to_systemone_on_501():
    """candidates 通道 501（decision-only 构建拒绝文本生成）→ decide 必须把
    同一请求走 systemone 通道并用同一套语义读回，而不是降级。"""
    from aicf.harness.decisions import DecisionService
    from aicf.infra.decision.client import DecisionUnavailable, RawSystemOne

    calls = {"candidates": 0, "systemone": 0}

    class _Client:
        model = "h2o-lightning-4b"

        def candidates(self, messages, **kw):
            calls["candidates"] += 1
            raise DecisionUnavailable(
                "/v1/chat/completions returned HTTP 501: "
                '{"error":{"message":"This model is a decision model without '
                'text generation, use /v1/systemone"}}',
                status_code=501)

        def systemone(self, body, timeout=None):
            calls["systemone"] += 1
            assert body["questions"]["q1"]["type"] == "noul"
            return RawSystemOne(
                answers={"q1": {"type": "noul", "noul": 0.93,
                                "confidence": 0.86}},
                model=self.model,
                latency_ms=1.0,
            )

    svc = DecisionService(lambda: _Client())
    res = svc.decide_yes_no("这段话是否在对助手说话", "帮我设个闹钟")
    assert calls == {"candidates": 1, "systemone": 1}
    assert res.answer is True
    assert res.probability == pytest.approx(0.93)
    assert res.type == "yes_no"


def test_decide_does_not_route_on_other_status():
    """非 501 的失败（连接拒绝等）必须照常抛出 —— 只有决策头构建才换通道。"""
    import pytest as _pytest
    from aicf.harness.decisions import DecisionService
    from aicf.infra.decision.client import DecisionUnavailable

    class _Client:
        model = "x"

        def candidates(self, messages, **kw):
            raise DecisionUnavailable("connection refused", status_code=0)

        def systemone(self, body, timeout=None):  # pragma: no cover
            raise AssertionError("不应走到 systemone 通道")

    svc = DecisionService(lambda: _Client())
    with _pytest.raises(DecisionUnavailable):
        svc.decide_yes_no("问题", "状态")
