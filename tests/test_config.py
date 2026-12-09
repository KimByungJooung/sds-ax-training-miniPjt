from pathlib import Path

import pytest

from src.config import ConfigError, load_settings

ENV_KEYS = [
    "CODE_ROOT",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_DEFAULT_REGION",
    "BEDROCK_MODEL_ID",
    "BEDROCK_GUARD_MODEL_ID",
    "TAVILY_API_KEY",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
]

FAKE_ACCESS_KEY = "AKIAFAKEFAKEFAKE0000"
FAKE_SECRET = "fake/secret/value/for/tests/only/000000000"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_env_and_toml(tmp_path):
    code_root = tmp_path / "practice"
    code_root.mkdir()
    env = write(
        tmp_path / ".env",
        f"CODE_ROOT={code_root}\n"
        f"AWS_ACCESS_KEY_ID={FAKE_ACCESS_KEY}\n"
        f"AWS_SECRET_ACCESS_KEY={FAKE_SECRET}\n"
        "AWS_DEFAULT_REGION=us-east-1\n"
        "BEDROCK_MODEL_ID=model-a\n"
        "BEDROCK_GUARD_MODEL_ID=model-b\n",
    )
    toml = write(
        tmp_path / "config.toml",
        '[rag]\ntop_k = 3\n[web]\nallowed_domains = ["docs.python.org"]\n',
    )

    s = load_settings(env, toml)

    assert s.code_root == code_root
    assert s.code_root_available
    assert s.aws_region == "us-east-1"
    assert s.bedrock_model_id == "model-a"
    assert s.bedrock_guard_model_id == "model-b"
    assert s.top_k == 3
    assert s.chunk_size == 800  # toml에 없으면 기본값
    assert s.allowed_domains == ("docs.python.org",)
    s.require_bedrock()  # 예외 없음


def test_optional_features_off_when_keys_empty(tmp_path):
    s = load_settings(tmp_path / "none.env", tmp_path / "none.toml")
    assert not s.web_available
    assert not s.langfuse_enabled
    assert not s.code_root_available


def test_require_bedrock_reports_missing(tmp_path):
    env = write(tmp_path / ".env", "AWS_DEFAULT_REGION=us-east-1\n")
    s = load_settings(env, tmp_path / "none.toml")
    with pytest.raises(ConfigError) as e:
        s.require_bedrock()
    assert "BEDROCK_MODEL_ID" in str(e.value)
    assert "BEDROCK_GUARD_MODEL_ID" in str(e.value)


def test_repr_masks_secrets(tmp_path):
    env = write(
        tmp_path / ".env",
        f"AWS_ACCESS_KEY_ID={FAKE_ACCESS_KEY}\n"
        f"AWS_SECRET_ACCESS_KEY={FAKE_SECRET}\n"
        "TAVILY_API_KEY=tvly-fake\n"
        "LANGFUSE_SECRET_KEY=sk-lf-fake\n",
    )
    s = load_settings(env, tmp_path / "none.toml")
    text = repr(s) + str(s)
    for secret in (FAKE_ACCESS_KEY, FAKE_SECRET, "tvly-fake", "sk-lf-fake"):
        assert secret not in text
    assert "***" in text


def test_existing_env_vars_not_overwritten(tmp_path, monkeypatch):
    monkeypatch.setenv("BEDROCK_MODEL_ID", "from-shell")
    env = write(tmp_path / ".env", "BEDROCK_MODEL_ID=from-file\n")
    s = load_settings(env, tmp_path / "none.toml")
    assert s.bedrock_model_id == "from-shell"
