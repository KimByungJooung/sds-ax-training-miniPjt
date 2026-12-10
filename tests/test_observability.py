"""관측(Langfuse) 테스트: 실제 Langfuse에는 보내지 않는다 (키 없음 또는 가짜 클라이언트)."""

from __future__ import annotations

import dataclasses
from contextlib import contextmanager

import pytest

from src.config import load_settings
from src.observability import Tracer
from src.redact import MASK, langfuse_mask, redact, redact_text


@pytest.fixture
def settings(tmp_path):
    s = load_settings(env_file=tmp_path / "none.env", toml_file=tmp_path / "none.toml")
    return dataclasses.replace(s, langfuse_public_key="", langfuse_secret_key="")


# -- 키 없음: no-op -------------------------------------------------------------


def test_disabled_without_keys(settings):
    tracer = Tracer(settings)
    assert not tracer.enabled
    ok, msg = tracer.check()
    assert not ok and "키 없음" in msg
    with tracer.trace("q", session_id="s1", input="hi") as run:
        assert run.callbacks == [] and run.trace_id is None
        run.score("input_guard", True)
        run.update(output="x")
    assert run.scores == {"input_guard": 1}
    tracer.flush()
    tracer.shutdown()


# -- 가짜 클라이언트로 호출 형태 확인 -----------------------------------------


class FakeSpan:
    def __init__(self):
        self.updates = []

    def update(self, **kw):
        self.updates.append(kw)


class FakeLangfuse:
    def __init__(self):
        self.scores = []
        self.observations = []
        self.span = FakeSpan()

    @contextmanager
    def start_as_current_observation(self, **kw):
        self.observations.append(kw)
        yield self.span

    def get_current_trace_id(self):
        return "trace-123"

    def get_trace_url(self, trace_id=None):
        return f"https://cloud.example/trace/{trace_id}"

    def create_score(self, **kw):
        self.scores.append(kw)

    def auth_check(self):
        return True

    def flush(self):
        pass

    def shutdown(self):
        pass


@pytest.fixture
def fake_tracer(settings, monkeypatch):
    s = dataclasses.replace(settings, langfuse_public_key="pk-lf-FAKE", langfuse_secret_key="sk-lf-FAKE")
    fake = FakeLangfuse()
    seen = {}

    @contextmanager
    def fake_propagate(**kw):
        seen.update(kw)
        yield

    import langfuse

    monkeypatch.setattr(langfuse, "propagate_attributes", fake_propagate)
    return Tracer(s, client=fake), fake, seen


def test_trace_attributes_and_scores(fake_tracer):
    tracer, fake, seen = fake_tracer
    with tracer.trace("question", session_id="thread-1", tags=["local_only"], metadata={"model": "m"}, input="질문") as run:
        assert run.trace_id == "trace-123"
        assert run.url.endswith("trace-123")
        assert len(run.callbacks) == 1  # Langfuse CallbackHandler
        run.score("input_guard", True)
        run.score("output_guard_retries", 1)
        run.score("hitl_web", "supplemented", comment="token=abcd1234efgh")
        run.update(output="답변")
    assert seen["session_id"] == "thread-1"
    assert seen["tags"] == ["local_only"]
    assert seen["metadata"] == {"model": "m"}
    assert fake.observations[0]["name"] == "question"
    types = {s["name"]: s["data_type"] for s in fake.scores}
    assert types == {"input_guard": "BOOLEAN", "output_guard_retries": "NUMERIC", "hitl_web": "CATEGORICAL"}
    assert all(s["trace_id"] == "trace-123" for s in fake.scores)
    # score 코멘트도 마스킹
    assert "abcd1234efgh" not in fake.scores[2]["comment"]
    assert fake.span.updates == [{"output": "답변", "metadata": None}]


def test_add_tags_creates_tagged_event(fake_tracer):
    tracer, fake, seen = fake_tracer
    with tracer.trace("question", session_id="s") as run:
        run.add_tags("web_supplemented")
    assert run.tags == ["web_supplemented"]
    assert seen["tags"] == ["web_supplemented"]  # 마지막 propagate_attributes 호출
    assert fake.observations[-1]["name"] == "tags"


def test_add_tags_noop_when_disabled(settings):
    with Tracer(settings).trace("q", session_id="s", tags=["a"]) as run:
        run.add_tags("local_only")
    assert run.tags == ["a", "local_only"]


def test_check_with_fake(fake_tracer):
    tracer, _, _ = fake_tracer
    ok, msg = tracer.check()
    assert ok and "연결됨" in msg


def test_score_failure_does_not_raise(fake_tracer):
    tracer, fake, _ = fake_tracer

    def boom(**kw):
        raise RuntimeError("network")

    fake.create_score = boom
    with tracer.trace("q", session_id="s") as run:
        run.score("input_guard", False)  # 예외 없이 지나가야 한다


# -- 비밀값 마스킹 ------------------------------------------------------------
# 테스트 값은 모두 형태만 흉내 낸 가짜 값이다.

FAKE_AWS_ID = "AKIA" + "FAKEFAKEFAKE1234"
FAKE_AWS_SECRET = "Fake" + "S3cretKeyForTestOnly0123456789abcdEF"  # 40자
assert len(FAKE_AWS_SECRET) == 40


@pytest.mark.parametrize(
    "text,secret",
    [
        (f"키는 {FAKE_AWS_ID} 입니다", FAKE_AWS_ID),
        (f"aws_secret={FAKE_AWS_SECRET}", FAKE_AWS_SECRET),
        (f"secret {FAKE_AWS_SECRET} end", FAKE_AWS_SECRET),
        ("pk-lf-1234abcd-5678-efgh", "pk-lf-1234abcd-5678-efgh"),
        ("sk-lf-1234abcd-5678-efgh", "sk-lf-1234abcd-5678-efgh"),
        ("tvly-dev-ABCDEFGH12345678", "tvly-dev-ABCDEFGH12345678"),
        ("sk-ant-FAKEFAKEFAKEFAKE1234", "sk-ant-FAKEFAKEFAKEFAKE1234"),
        ("password=hunter2hunter2", "hunter2hunter2"),
        ('api_key: "abcd-efgh-ijkl"', "abcd-efgh-ijkl"),
        ("TOKEN = qwertyuiop", "qwertyuiop"),
        ("-----BEGIN RSA PRIVATE KEY-----\nMIIEFAKE\n-----END RSA PRIVATE KEY-----", "MIIEFAKE"),
    ],
)
def test_redact_text(text, secret):
    out, n = redact_text(text)
    assert secret not in out
    assert MASK in out and n >= 1


@pytest.mark.parametrize(
    "text",
    [
        "LangChain의 create_agent는 미들웨어를 받는다",
        "git commit 9d52a3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0",  # 40자 소문자 hex (커밋 해시)
        "password를 설정하는 방법은 .env에 넣는 것이다",
        "def train(epochs: int = 3) -> float:",
        "TAVILY_API_KEY 환경변수를 설정하세요",
    ],
)
def test_redact_keeps_normal_text(text):
    assert redact_text(text) == (text, 0)


def test_redact_nested():
    data = {"messages": [{"content": f"key {FAKE_AWS_ID}"}], "n": 3, "t": ("password=abcdef",)}
    out = redact(data)
    assert FAKE_AWS_ID not in str(out) and "abcdef" not in str(out)
    assert out["n"] == 3


def test_langfuse_mask_signature():
    assert langfuse_mask(data=f"x {FAKE_AWS_ID}") == f"x {MASK}"
