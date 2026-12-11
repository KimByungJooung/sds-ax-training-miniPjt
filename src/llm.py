"""Amazon Bedrock의 Claude 모델 생성.

모델은 이 모듈에서만 만든다. 접속 방식이 바뀌면 이 파일만 고친다.
AWS 키는 boto3 기본 자격 증명 체인(환경변수)으로 읽고 코드에 직접 넘기지 않는다.
"""

from __future__ import annotations

import sys
import time

from botocore.config import Config
from langchain_aws import ChatBedrockConverse

from src.config import ConfigError, Settings, load_settings


def client_config(settings: Settings) -> Config:
    """Bedrock 클라이언트 제한 시간·재시도 (config.toml [bedrock]).

    botocore 기본 읽기 제한(60초)은 긴 답변을 한 번에 생성할 때 ReadTimeoutError가 날 수 있어 늘린다.
    """
    return Config(
        read_timeout=settings.bedrock_read_timeout,
        connect_timeout=settings.bedrock_connect_timeout,
        retries={"total_max_attempts": settings.bedrock_max_attempts, "mode": "adaptive"},  # 첫 시도 포함
    )


def get_chat_model(settings: Settings | None = None, **kwargs) -> ChatBedrockConverse:
    """답변용 모델."""
    settings = settings or load_settings()
    settings.require_bedrock()
    kwargs.setdefault("config", client_config(settings))
    return ChatBedrockConverse(
        model=settings.bedrock_model_id,
        region_name=settings.aws_region,
        **kwargs,
    )


def get_guard_model(settings: Settings | None = None, **kwargs) -> ChatBedrockConverse:
    """입력 가드 분류용 모델 (결정적 판정을 위해 temperature=0)."""
    settings = settings or load_settings()
    settings.require_bedrock()
    kwargs.setdefault("temperature", 0)
    kwargs.setdefault("config", client_config(settings))
    return ChatBedrockConverse(
        model=settings.bedrock_guard_model_id,
        region_name=settings.aws_region,
        **kwargs,
    )


_ERROR_HINTS = {
    "AccessDeniedException": "IAM 권한(bedrock:InvokeModel) 또는 Bedrock 모델 접근 허용을 확인하세요.",
    "ValidationException": "모델 ID(추론 프로필 ID)가 올바른지, 리전에서 지원되는지 확인하세요.",
    "ResourceNotFoundException": "모델 ID가 이 리전에 없습니다. AWS_DEFAULT_REGION과 모델 ID를 확인하세요.",
    "UnrecognizedClientException": "AWS 액세스 키가 잘못되었거나 비활성화되었습니다.",
    "InvalidSignatureException": "AWS 비밀 키가 잘못되었습니다.",
    "ExpiredTokenException": "AWS 자격 증명이 만료되었습니다.",
    "ThrottlingException": "요청이 너무 많습니다. 잠시 후 다시 시도하세요.",
}


def explain_error(exc: Exception) -> str:
    """Bedrock 호출 실패 원인을 한국어로 설명한다 (비밀값은 포함하지 않음)."""
    text = f"{type(exc).__name__}: {exc}"
    for code, hint in _ERROR_HINTS.items():
        if code in text:
            return f"{code} - {hint}"
    if "ReadTimeout" in text or "ConnectTimeout" in text or "EndpointConnectionError" in text:
        return (
            f"{type(exc).__name__} - Bedrock 응답이 제한 시간 안에 오지 않았습니다. 잠시 후 다시 시도하고, "
            "자주 나면 config.toml [bedrock] read_timeout을 늘리거나 네트워크(프록시·VPN)를 확인하세요."
        )
    if "NoCredentials" in text or "Unable to locate credentials" in text:
        return "AWS 자격 증명을 찾지 못했습니다. .env의 AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY를 확인하세요."
    return f"알 수 없는 오류 ({type(exc).__name__}). 메시지를 확인하세요."


def check_connection() -> int:
    """`python -m src.llm`: 답변용·가드용 모델에 질문 1건씩 보내 접속을 확인한다."""
    try:
        settings = load_settings()
        settings.require_bedrock()
    except ConfigError as e:
        print(f"[설정 오류] {e}")
        return 1

    ok = True
    for label, factory, model_id in (
        ("답변용", get_chat_model, settings.bedrock_model_id),
        ("가드용", get_guard_model, settings.bedrock_guard_model_id),
    ):
        print(f"[{label}] {model_id} (리전 {settings.aws_region})")
        try:
            model = factory(settings, max_tokens=50)
            start = time.perf_counter()
            reply = model.invoke("'연결 성공'이라고만 답해.")
            elapsed = time.perf_counter() - start
            print(f"  성공 ({elapsed:.1f}s): {reply.content if isinstance(reply.content, str) else reply.text}")
        except Exception as e:  # noqa: BLE001 - 원인을 사용자에게 안내
            ok = False
            print(f"  실패: {explain_error(e)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(check_connection())
