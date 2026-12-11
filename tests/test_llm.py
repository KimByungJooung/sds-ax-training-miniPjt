import pytest
from langchain_aws import ChatBedrockConverse

from src.config import ConfigError, Settings
from src.llm import explain_error, get_chat_model, get_guard_model


def make_settings(**overrides) -> Settings:
    base = dict(
        code_root=None,
        aws_access_key_id="",
        aws_secret_access_key="",
        aws_region="us-east-1",
        bedrock_model_id="test-answer-model",
        bedrock_guard_model_id="test-guard-model",
        tavily_api_key="",
        langfuse_public_key="",
        langfuse_secret_key="",
        langfuse_host="",
    )
    base.update(overrides)
    return Settings(**base)


@pytest.fixture(autouse=True)
def fake_aws(monkeypatch):
    # 모델 객체 생성만 확인하므로 네트워크 호출은 일어나지 않는다
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAFAKEFAKEFAKE0000")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake")


def test_chat_model_uses_answer_model_id():
    model = get_chat_model(make_settings())
    assert isinstance(model, ChatBedrockConverse)
    assert model.model_id == "test-answer-model"


def test_guard_model_uses_guard_id_and_zero_temperature():
    model = get_guard_model(make_settings())
    assert model.model_id == "test-guard-model"
    assert model.temperature == 0


def test_missing_model_id_raises():
    with pytest.raises(ConfigError):
        get_chat_model(make_settings(bedrock_model_id=""))


@pytest.mark.parametrize(
    "message, expected",
    [
        ("An error occurred (AccessDeniedException) ...", "AccessDeniedException"),
        ("An error occurred (ValidationException) ...", "ValidationException"),
        ("Unable to locate credentials", "자격 증명"),
    ],
)
def test_explain_error(message, expected):
    assert expected in explain_error(RuntimeError(message))


def test_models_use_extended_timeout_and_retries():
    """botocore 기본 읽기 제한(60초)으로 긴 답변이 ReadTimeoutError로 끊기지 않게 한다."""
    s = make_settings(bedrock_read_timeout=123, bedrock_connect_timeout=7, bedrock_max_attempts=4)
    for model in (get_chat_model(s), get_guard_model(s)):
        cfg = model.client.meta.config
        assert cfg.read_timeout == 123 and cfg.connect_timeout == 7
        assert cfg.retries["total_max_attempts"] == 4 and cfg.retries["mode"] == "adaptive"


def test_explain_read_timeout():
    from botocore.exceptions import ReadTimeoutError

    msg = explain_error(ReadTimeoutError(endpoint_url="https://bedrock-runtime.us-east-1.amazonaws.com/x"))
    assert "제한 시간" in msg and "read_timeout" in msg
