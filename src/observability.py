"""Observability / Trace: Langfuse (v5, OpenTelemetry 기반).

질문 1건 = Langfuse 트레이스 하나 (HITL 재개까지 포함).
    tracer = Tracer(settings)
    with tracer.trace("question", session_id=thread_id, input=question) as run:
        result = await graph.ainvoke(state, config={"callbacks": run.callbacks, ...})
        ...                                   # 답변 출력, "웹 검색으로 보완할까요?"
        result = await graph.ainvoke(Command(resume=True), config=...)  # 같은 트레이스
        run.add_tags("web_supplemented")      # 또는 "local_only"
        run.score("hitl_web", "supplemented")
        run.update(output=answer)
    print(run.url)

- 루트 observation 안에서 CallbackHandler를 만들면 그래프 노드·에이전트·LLM·도구 호출이
  모두 그 트레이스의 하위로 묶인다.
- `propagate_attributes`로 session_id(=thread_id)·태그·메타데이터를 트레이스에 붙인다.
- 전송 전 `src.redact.langfuse_mask`로 비밀값을 가린다.
- 키가 없으면 아무것도 보내지 않는 no-op으로 동작한다 (테스트도 이 모드).

사용법:
    python -m src.observability   # 접속 확인 + 테스트 트레이스 1건 전송
"""

from __future__ import annotations

import logging
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

from src.config import Settings, load_settings
from src.redact import langfuse_mask, redact

logger = logging.getLogger(__name__)


@dataclass
class TraceRun:
    """실행 중인 트레이스 한 건. 키가 없으면 callbacks가 비어 있고 score/update는 아무것도 안 한다."""

    callbacks: list = field(default_factory=list)
    trace_id: str | None = None
    url: str | None = None
    _client: Any = None
    _span: Any = None
    scores: dict[str, Any] = field(default_factory=dict)  # 기록한 score (테스트·CLI 확인용)
    tags: list[str] = field(default_factory=list)

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def score(self, name: str, value: float | str | bool, comment: str | None = None) -> None:
        """가드레일 결과·재시도 횟수·HITL 결정 등을 이 트레이스의 score로 남긴다."""
        if isinstance(value, bool):
            value, data_type = (1 if value else 0), "BOOLEAN"
        elif isinstance(value, str):
            data_type = "CATEGORICAL"
        else:
            data_type = "NUMERIC"
        self.scores[name] = value
        if not self.enabled:
            return
        try:
            self._client.create_score(
                name=name,
                value=value,
                data_type=data_type,
                trace_id=self.trace_id,
                comment=redact(comment) if comment else None,
            )
        except Exception as e:  # noqa: BLE001 - 관측 실패가 앱을 멈추지 않게
            logger.warning("Langfuse score 기록 실패: %s", type(e).__name__)

    def add_tags(self, *tags: str, event: str = "tags") -> None:
        """트레이스 도중에 태그를 더한다 (예: HITL 결정 후 `web_supplemented` / `local_only`).

        v5 SDK는 태그를 propagate_attributes 안에서 만든 observation에 싣고,
        Langfuse가 트레이스 단위로 합친다. 그래서 짧은 이벤트 span 하나를 남긴다.
        """
        self.tags.extend(tags)
        if not self.enabled:
            return
        try:
            from langfuse import propagate_attributes

            with propagate_attributes(tags=list(tags)):
                with self._client.start_as_current_observation(name=event, as_type="span", input=list(tags)):
                    pass
        except Exception as e:  # noqa: BLE001
            logger.warning("Langfuse 태그 추가 실패: %s", type(e).__name__)

    def update(self, *, output: Any = None, metadata: dict | None = None) -> None:
        """루트 observation에 최종 출력·메타데이터를 남긴다."""
        if not self.enabled or self._span is None:
            return
        try:
            self._span.update(output=output, metadata=metadata)
        except Exception as e:  # noqa: BLE001
            logger.warning("Langfuse update 실패: %s", type(e).__name__)


class Tracer:
    """Langfuse 클라이언트를 한 번 만들어 앱 종료까지 재사용한다."""

    def __init__(self, settings: Settings, client: Any = None):
        self.settings = settings
        self.error: str | None = None
        self.client = client
        if self.client is None and settings.langfuse_enabled:
            try:
                from langfuse import Langfuse

                self.client = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host or None,
                    mask=langfuse_mask,
                )
            except Exception as e:  # noqa: BLE001
                self.error = f"Langfuse 초기화 실패: {type(e).__name__}"
                self.client = None

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def check(self) -> tuple[bool, str]:
        """접속 확인 (시작 화면·/status 용). 비밀값은 메시지에 넣지 않는다."""
        if not self.settings.langfuse_enabled:
            return False, "추적 끔 (LANGFUSE 키 없음)"
        if not self.enabled:
            return False, self.error or "추적 끔"
        try:
            ok = self.client.auth_check()
        except Exception as e:  # noqa: BLE001
            return False, f"연결 실패: {type(e).__name__}"
        return (True, f"연결됨 ({self.settings.langfuse_host})") if ok else (False, "인증 실패 (키 확인)")

    @contextmanager
    def trace(
        self,
        name: str,
        *,
        session_id: str,
        tags: list[str] | None = None,
        metadata: dict[str, str] | None = None,
        input: Any = None,
    ) -> Iterator[TraceRun]:
        if not self.enabled:
            yield TraceRun(tags=list(tags or []))
            return

        from langfuse import propagate_attributes
        from langfuse.langchain import CallbackHandler

        with self.client.start_as_current_observation(name=name, as_type="chain", input=input) as span:
            with propagate_attributes(
                session_id=session_id,
                tags=tags or [],
                metadata=metadata or {},
                trace_name=name,
            ):
                trace_id = self.client.get_current_trace_id()
                run = TraceRun(
                    callbacks=[CallbackHandler(public_key=self.settings.langfuse_public_key)],
                    trace_id=trace_id,
                    url=self._trace_url(trace_id),
                    _client=self.client,
                    _span=span,
                    tags=list(tags or []),
                )
                yield run

    def score_trace(self, trace_id: str, name: str, value: float | str | bool, comment: str | None = None) -> None:
        """이미 끝난 트레이스에 score를 단다 (예: 나중에 계산한 RAGAS 점수를 평가 트레이스에 기록)."""
        TraceRun(trace_id=trace_id, _client=self.client).score(name, value, comment)

    def _trace_url(self, trace_id: str | None) -> str | None:
        try:
            return self.client.get_trace_url(trace_id=trace_id)
        except Exception:  # noqa: BLE001
            return None

    def flush(self) -> None:
        if self.enabled:
            try:
                self.client.flush()
            except Exception as e:  # noqa: BLE001
                logger.warning("Langfuse flush 실패: %s", type(e).__name__)

    def shutdown(self) -> None:
        if self.enabled:
            try:
                self.client.shutdown()
            except Exception as e:  # noqa: BLE001
                logger.warning("Langfuse shutdown 실패: %s", type(e).__name__)


def _main() -> int:
    """접속 확인: 인증 → 테스트 트레이스(LangChain 체인 1개 + score) 전송 → 링크 출력."""
    import uuid

    from langchain_core.runnables import RunnableLambda

    settings = load_settings()
    tracer = Tracer(settings)
    ok, message = tracer.check()
    print(f"Langfuse: {message}")
    if not ok:
        return 1

    echo = RunnableLambda(lambda x: f"echo: {x}").with_config(run_name="echo_chain")
    with tracer.trace(
        "connection_check",
        session_id=f"check-{uuid.uuid4().hex[:8]}",
        tags=["connection_check"],
        metadata={"model": settings.bedrock_model_id},
        # 마스킹 확인용 가짜 키 (실제 값 아님)
        input="연결 확인 password=FAKE_FOR_MASK_TEST",
    ) as run:
        out = echo.invoke("hello", config={"callbacks": run.callbacks})
        run.score("connection_check", True, comment="python -m src.observability")
        run.update(output=out)
    tracer.flush()
    print(f"테스트 트레이스 전송 완료: {run.url or run.trace_id}")
    print("트레이스 입력에 'password=***'로 가려져 있으면 마스킹도 정상입니다.")
    tracer.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(_main())
