# CLAUDE.md

이 저장소에서 **강의 학습용 Q&A 앱을 어떻게 만들지** 정리한 구현 가이드입니다.
무엇을 만들지(요구사항·범위·완성 기준)는 [`docs/SERVICE.md`](docs/SERVICE.md)를 따르고, 이 문서는 그것을 어떻게 구현할지만 다룹니다.

이 프로젝트는 **학습용**입니다. LangChain, RAG, LangGraph, Tool, MCP, 미들웨어, HITL, 가드레일, Observability, Trace를 모두 실제로 사용합니다. 더 단순한 방법이 있어도, 해당 기술을 쓰는 쪽을 택합니다.

---

## 1. 전체 구조

```
사용자 ─▶ VS Code 터미널 대화형 CLI (cli.py)
            │ 질문, thread_id                       ▲ 답변+출처 / "웹 검색으로 보완할까요? (y/N)"
            ▼                                       │  (interrupt → Command(resume))
   ┌──────────── LangGraph StateGraph (src/graph.py) ─────────────────┐
   │                                                                   │
   │  input_guard ──(차단)──▶ refuse ──▶ END                            │
   │      │(통과)                                                       │
   │      ▼                                                             │
   │  agent  (LangChain create_agent + 미들웨어)                         │
   │      │  phase=local: search_lectures (RAG)                         │
   │      │               list_code_tree / grep_code / read_code_file   │
   │      │  phase=web  : 위 도구 + web_search (Tavily)                  │
   │      ▼                                                             │
   │  output_guard ──(인용 불일치, 재시도 1회)──▶ agent                  │
   │      │(통과 또는 재시도 소진)                                        │
   │      ▼                                                             │
   │  finalize (출처 번호 매기기)                                         │
   │      │ phase=local                       │ phase=web                │
   │      ▼                                   ▼                          │
   │  ask_web  ── interrupt("웹 검색으로 보완할까요?")                     │
   │      │ 예 → phase=web ──▶ agent          END                        │
   │      │ 아니오 ─────────────▶ END                                     │
   │                                                                   │
   │  체크포인터: InMemorySaver (대화 맥락 + HITL 중단·재개)              │
   └───────────────────────────────────────────────────────────────────┘
            │ 모든 노드·LLM·도구 호출
            ▼
       Langfuse (Observability / Trace)

   MCP 서버 (mcp_servers/code_server.py, stdio) ◀── langchain-mcp-adapters
       └─ CODE_ROOT 안에서만 동작하는 읽기 전용 도구 3종
```

## 2. 기술 ↔ 구현 위치

| 기술 | 구현 위치 | 핵심 |
|---|---|---|
| LangChain | `src/llm.py`, `src/rag.py`, `src/agent.py` | `ChatBedrockConverse`(Bedrock의 Claude), `PyMuPDFLoader`, `RecursiveCharacterTextSplitter`, `HuggingFaceEmbeddings`, `Chroma`, `create_agent` |
| RAG | `src/rag.py` | PDF 색인(변경분만), 하이브리드 검색(BM25+벡터, `EnsembleRetriever`) + 재랭킹(`CrossEncoder`), `search_lectures` 도구 |
| LangGraph | `src/graph.py` | `StateGraph`, 조건부 엣지, 재시도 루프, `InMemorySaver`, `interrupt`/`Command(resume=...)` |
| Tool | `src/tools.py`, MCP 서버 | `@tool` 데코레이터 도구 + MCP 도구 + Tavily 검색 |
| MCP | `mcp_servers/code_server.py`, `src/mcp_client.py` | FastMCP로 서버 구현, `MultiServerMCPClient`로 LangChain 도구로 변환 |
| 미들웨어 | `src/middleware.py`, `src/agent.py` | 모델·도구 호출 횟수 제한(내장), 출처 수집·지연 시간 기록(커스텀) |
| HITL | `src/graph.py`의 `ask_web` 노드 + `cli.py` | 답변 완료 후 `interrupt()`로 멈춰 웹 검색 보완 여부를 묻고, CLI 응답을 `Command(resume=...)`로 전달 |
| 가드레일 | `src/guards.py` | 입력 가드 노드, MCP·Tavily의 도구 제한, 출력 가드 노드 |
| Observability / Trace | `src/observability.py` | Langfuse `CallbackHandler`, session_id·태그, 가드레일 결과를 score로 기록 |
| 평가 (RAGAS) | `src/ragas_eval.py`, `src/evaluate.py` | `ragas.metrics.collections` 4대 지표, LangChain 모델·임베딩 어댑터, 회차별 보고서 |

## 3. 디렉터리 구성

```
mini-pjt/
├── cli.py                     # 대화형 CLI 진입점 (질문 루프, 슬래시 명령, 답변 후 웹 검색 프롬프트)
├── src/
│   ├── config.py              # .env + config.toml 로드
│   ├── llm.py                 # Bedrock Claude 모델 생성 (답변용·가드용)
│   ├── rag.py                 # PDF 색인·검색 (LangChain), search_lectures 도구
│   ├── mcp_client.py          # MCP 서버 연결 → LangChain 도구 목록
│   ├── tools.py               # web_search(Tavily) 등 앱 내부 도구
│   ├── middleware.py          # 커스텀 미들웨어 (출처 수집, 로깅)
│   ├── agent.py               # create_agent + 미들웨어 구성
│   ├── guards.py              # 입력·출력 가드레일 로직
│   ├── graph.py               # StateGraph 정의·컴파일
│   ├── sources.py             # 출처 모델과 표시 형식
│   ├── redact.py              # 비밀값 마스킹 (출력 가드·Langfuse 전송 공용)
│   ├── runtime.py             # 실제 의존성 조립 (CLI·평가 공용)
│   ├── evaluate.py            # 실자료 평가 (tests/eval_questions.yaml 실행·판정)
│   ├── ragas_eval.py          # RAGAS 채점 (어댑터, 샘플 변환, 보고서)
│   └── observability.py       # Langfuse 트레이스·score (Tracer)
├── mcp_servers/
│   └── code_server.py         # 실습코드 탐색 MCP 서버 (stdio)
├── tests/
│   ├── fixtures/              # 샘플 PDF, 샘플 실습 프로젝트
│   └── test_*.py
├── data/                      # 사용자 강의자료 PDF (gitignore)
├── .index/                    # Chroma 색인 + manifest.json (gitignore)
├── evaluation/                # RAGAS 회차별 보고서 roundN_report.md (gitignore)
├── config.toml                # 허용 도메인, 검색·청킹·제한 값
├── .env.example
├── requirements.txt
└── docs/SERVICE.md
```

## 4. 패키지

```
langchain>=1.0  langgraph  langchain-aws  boto3  langchain-community
langchain-text-splitters  langchain-huggingface  langchain-chroma
langchain-mcp-adapters  mcp  langchain-tavily  langfuse
pymupdf  sentence-transformers  chromadb
langchain-classic  rank-bm25  kiwipiepy
ragas
rich  python-dotenv  pytest  pytest-asyncio
```

> LangChain v1, LangGraph, Langfuse, MCP는 API가 자주 바뀝니다. 구현 전에 각 공식 문서에서 최신 API를 확인하고, 이 문서와 다르면 공식 문서를 따른 뒤 이 문서를 고칩니다. 특히 미들웨어 클래스 이름, Langfuse 핸들러 import 경로, 웹 검색 도구 인자를 확인합니다.

## 5. 모듈별 구현 방법

### 5.1 `config.py`
- **`.env`**:
  - `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`(`us-east-1`): Bedrock 접속용. boto3가 환경변수에서 자동으로 읽으므로 코드에 직접 넘기지 않습니다
  - `TAVILY_API_KEY`
  - `CODE_ROOT`: 실습 프로젝트 루트 경로
  - `BEDROCK_MODEL_ID`: 답변용 모델. 현재 Claude Sonnet 4.5 (`us.anthropic.claude-sonnet-4-5-20250929-v1:0`)
  - `BEDROCK_GUARD_MODEL_ID`: 입력 가드용 모델. 현재 답변용과 같은 Sonnet 4.5. 속도·비용을 줄이려면 Haiku 4.5(`us.anthropic.claude-haiku-4-5-20251001-v1:0`)로 바꿀 수 있음
  - 모델 ID는 추측하지 않습니다. AWS 콘솔(Bedrock > Inference profiles) 또는 `aws bedrock list-inference-profiles`로 확인한 값을 씁니다. 비어 있으면 시작 시 안내하고 종료합니다.
  - `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`
  - `LANGFUSE_HOST`: Langfuse Cloud 주소(EU `https://cloud.langfuse.com`, US `https://us.cloud.langfuse.com`). 셀프호스트면 `http://localhost:3000`
- **`config.toml`**:
  - `allowed_domains`: 웹 검색 허용 도메인
  - `top_k`: 기본 6
  - `chunk_size`: 기본 800
  - `chunk_overlap`: 기본 150
  - `model_call_limit`: 기본 10
  - `tool_call_limit`: 기본 8
  - `output_guard_retries`: 기본 1
  - `[bedrock] read_timeout`(기본 300초), `connect_timeout`(10초), `max_attempts`(3, adaptive): botocore 기본 읽기 제한 60초는 긴 답변 생성에 짧아 늘림
- **키가 없을 때의 동작**:
  - Langfuse 키가 없으면 추적만 끄고 앱은 동작합니다.
  - Tavily 키가 없으면 그래프의 `ask_web` 단계를 건너뛰고(답변 후 묻지 않음), 시작 화면에 "웹 검색 사용 불가(키 없음)"를 표시합니다.

### 5.1.1 `llm.py` (Bedrock 연결)
- `get_chat_model()`: `ChatBedrockConverse(model=BEDROCK_MODEL_ID, region_name=AWS_DEFAULT_REGION)`
- `get_guard_model()`: 같은 방식으로 `BEDROCK_GUARD_MODEL_ID`를 사용하고 `temperature=0`으로 둡니다.
- 두 모델 모두 `config=client_config(settings)`(botocore `Config`: 읽기·연결 제한 시간, adaptive 재시도)를 넘깁니다. 시간 초과는 `explain_error`가 한국어로 안내합니다.
- 모델 생성은 이 모듈에서만 합니다. 다른 모듈은 `llm.py`의 함수만 호출해서, 접속 방식이 바뀌어도 이 파일만 고치면 되게 합니다.
- `python -m src.llm`으로 간단한 질문 1건을 보내 접속을 확인합니다. 실패하면 원인을 한국어로 안내합니다(권한 없음, 모델 접근 미허용, 잘못된 모델 ID, 리전 불일치).
- AWS 키는 boto3 기본 자격 증명 체인(환경변수)으로 읽고, 로그나 트레이스에 출력하지 않습니다.

### 5.2 `rag.py` (LangChain + RAG)
1. `data/**/*.pdf`를 찾아 파일별 SHA-256을 `.index/manifest.json`과 비교합니다.
   - 추가·변경된 파일은 기존 청크를 삭제한 뒤 다시 색인합니다.
   - 삭제된 파일은 청크를 삭제합니다.
2. `PyMuPDFLoader`로 페이지별 `Document`를 만듭니다. 텍스트가 거의 없는 페이지는 건너뛰고 개수를 보고합니다(OCR 없음).
3. `RecursiveCharacterTextSplitter`는 페이지 단위로 적용해, 청크가 페이지 경계를 넘지 않게 합니다.
4. 임베딩은 `HuggingFaceEmbeddings("intfloat/multilingual-e5-base")`를 씁니다. e5 규칙에 따라 질의에는 `query: `, 문서에는 `passage: ` 접두어를 붙입니다.
5. `Chroma(persist_directory=".index")`에 메타데이터 `{source, page, chunk_id}`와 함께 저장합니다.
6. `search_lectures(query: str)` `@tool`은 `[{text, file, page}]`를 반환합니다.
6-1. **검색 방식** (`config.toml [rag] search_mode`, 기본 `hybrid_rerank`):
   - `vector`: `Chroma.similarity_search_with_score`만 사용
   - `hybrid`: `BM25Retriever`(langchain_community, Kiwi 형태소 토크나이저 `korean_tokenizer`) + 벡터 검색기를 `EnsembleRetriever`(langchain_classic, 가중 RRF, `weights=[bm25_weight, 1-bm25_weight]`, `id_key="chunk_id"`)로 합칩니다. BM25는 Chroma에 저장된 청크로 메모리에 만들고, `sync()`로 청크가 바뀌면 다시 만듭니다.
   - `hybrid_rerank`: 하이브리드로 검색기마다 `rerank_candidates`개 후보를 가져온 뒤 `CrossEncoder(reranker_model)`(기본 `BAAI/bge-reranker-v2-m3`, 점수 0~1)로 다시 정렬해 상위 `top_k`개를 씁니다. `rerank_min_score` 미만은 버립니다. 기본값(측정 후 결정): 후보 6개, `rerank_max_length=512`, `rerank_min_score=0.1` — CPU에서 검색 1회 약 9초
   - 토크나이저는 강의(day2-05)와 같이 명사·어간·숫자·외국어(영문 식별자)만 남기고 영문은 소문자로 맞춥니다.
   - CLI 시작 시 `LectureIndex.warm_up()`으로 임베딩·BM25·재랭커를 미리 불러옵니다.
   - 비교: `python -m src.evaluate --retrieval`이 `tests/eval_retrieval.yaml`(의미형·키워드형·무관한 질문)로 세 방식의 hit@k·MRR·지연 시간·점수 분포를 보여 줍니다(모델 호출 없음).
7. 색인 진입점은 `python -m src.rag`와 CLI의 `/index` 명령입니다.

### 5.3 `mcp_servers/code_server.py` (MCP)
- `FastMCP("code-explorer")`로 만들고, stdio로 실행합니다. `CODE_ROOT`는 환경변수로 받습니다.
- **도구**:
  - `list_code_tree(path=".", depth=3)`
  - `grep_code(pattern, path=".", glob=None)`: 최대 50건까지 반환합니다.
  - `read_code_file(path, start_line=None, end_line=None)`: 줄 번호를 붙이고, 한 번에 최대 400줄까지 반환합니다.
- **샌드박스(도구 가드레일)**: `(CODE_ROOT / path).resolve()`가 `CODE_ROOT.resolve()` 아래가 아니면 에러를 반환합니다. 이 검사로 `..`, 절대 경로, 루트 밖을 가리키는 심볼릭 링크를 모두 막습니다.
- **제외 대상**: `.git`, `venv`, `.venv`, `node_modules`, `__pycache__`, `.ipynb_checkpoints`, `.pytest_cache`, 바이너리 파일(앞 8KB에 NUL), 1MB 초과 파일
- **민감 파일 차단 (답변 불가)**: 권한·계정 정보가 들어 있을 수 있는 파일은 내용을 절대 반환하지 않습니다.
  - 대상 패턴: `.env`, `.env.*`(`.env.example` 포함), `*.pem`, `*.key`, `*.p12`, `*.pfx`, `id_rsa*`, `id_ed25519*`, `credentials*`, `*secret*`, `.aws/`, `.ssh/`, `.netrc`, `.npmrc`, `.pypirc`
  - `read_code_file`은 거부 메시지("권한·계정 정보 파일이라 열람할 수 없습니다")를 반환합니다.
  - `grep_code`는 이 파일들을 검색 대상에서 뺍니다.
  - `list_code_tree`는 파일 이름만 보여 주고 `[민감 파일]`로 표시합니다.
  - 패턴 목록은 `config.toml`의 `sensitive_patterns`로 관리하되, 위 기본값은 코드에 고정해 설정으로 줄일 수 없게 합니다.
- **`.ipynb` 처리**: `[cell N] (code|markdown)` 헤더와 셀 소스로 바꿔 보여 주고, 출력 결과는 제외합니다.
- 쓰기·실행 도구는 만들지 않습니다.
- 서버만 따로 실행해 MCP Inspector로 확인할 수 있게 합니다.

### 5.4 `mcp_client.py`
- `MultiServerMCPClient({"code": {"command": "python", "args": ["mcp_servers/code_server.py"], "transport": "stdio", "env": {...}}})`로 연결하고 `await client.get_tools()`로 LangChain 도구를 얻습니다.
- MCP 어댑터는 async입니다. CLI 전체를 `asyncio.run(main())` 하나로 실행하고, 그래프는 `ainvoke`/`astream`으로 호출합니다.
- MCP 연결과 도구 목록은 CLI 시작 시 한 번 만들어 종료할 때까지 재사용합니다.
- 터미널 입력(`input()`)은 블로킹이므로 `await asyncio.to_thread(input, ...)`로 받습니다.

### 5.5 `tools.py`
- `web_search`: `TavilySearch(include_domains=config.allowed_domains, max_results=5)`를 감싼 도구입니다. 결과는 `[{url, title, content}]`입니다.
- 웹 검색은 기본 미허용입니다. 첫 답변(`phase="local"`)에서는 에이전트 도구 목록에서 아예 빼서, Claude가 웹 검색을 호출할 수 없게 합니다.
- 사용자가 답변 후 웹 검색을 원하면 `phase="web"`으로 바꿔 `web_search`가 포함된 에이전트로 다시 실행합니다.
- 구현은 두 에이전트를 미리 만들어 두고 `phase`로 고릅니다: `local_agent`(RAG+MCP 도구), `web_agent`(RAG+MCP+web_search).

### 5.6 `middleware.py` + `agent.py` (미들웨어)
- `create_agent(model=get_chat_model(), tools=[...], system_prompt=..., middleware=[...])`로 `local_agent`와 `web_agent`를 만들고, 그래프의 `agent` 노드에서 `phase`에 따라 하나를 호출합니다.
- **미들웨어 구성** (실행 순서대로):
  1. `ModelCallLimitMiddleware(run_limit=model_call_limit)`
  2. `ToolCallLimitMiddleware(run_limit=tool_call_limit)`
  3. 커스텀 `SourceCollectorMiddleware`:
     - 도구 호출을 감싸는 훅(`wrap_tool_call`)에서 도구 결과를 해석해 `Source`로 상태에 누적합니다.
     - PDF는 파일+페이지(`search_lectures` artifact), 코드는 경로+줄/셀(`read_code_file`·`grep_code` 결과 텍스트), 웹은 URL(`web_search` artifact)을 기록합니다.
     - 인용 정확성 검사(5.7)용으로 출처마다 본문 일부 `excerpt`(PDF 청크 본문, 코드 결과 텍스트, 웹 `content`, 최대 `citation_excerpt_chars`자)를 함께 남깁니다.
     - 상태 `sources`(`operator.add` 리듀서)에 누적하고, 도구 결과 끝에 `[인용 번호] [3] a.pdf p.2 · ...` 번호표를 붙여 모델이 그 번호로 인용하게 합니다. 한 응답의 병렬 도구 호출끼리 번호가 겹치지 않게 예약합니다.
     - 병렬 호출은 먼저 끝난 도구가 앞 번호를 받지만 상태에는 호출 순서로 쌓이므로, 출처마다 번호(`n`)를 함께 저장하고 그래프의 `agent` 노드에서 `ordered_sources()`로 정렬해 i번째 = `[i+1]`이 되게 합니다.
     - 도구 결과 본문(`format_hits`, `format_web_results`)에는 자체 번호를 붙이지 않습니다. 모델이 보는 번호는 번호표 하나뿐이어야 합니다.
     - 중복 제거와 번호 다시 매기기는 `sources.number_sources()`로 `finalize`에서 합니다.
  4. 커스텀 `TimingMiddleware`: 모델·도구 호출의 지연 시간을 상태 `timings`에 남깁니다(모델은 `ExtendedModelResponse`의 `Command`로). 그래프가 끝나면 `timing_summary()`를 Langfuse 트레이스 메타데이터로 보냅니다.
- 실제 모델로 확인: `python -m src.agent "질문"` (local_agent 1회 실행, 답변·출처·지연 시간·트레이스 링크 출력)
- **시스템 프롬프트 핵심 (공통)**:
  - 도구로 얻은 내용만 근거로 한국어로 답한다.
  - 개념 질문은 `search_lectures`를 먼저 쓴다.
  - 코드 질문은 `list_code_tree` → `grep_code` → `read_code_file` 순서로 탐색한다.
  - 근거는 `[1]`, `[2]`처럼 번호로 인용한다.
- **`local_agent` 추가 지시**: 근거를 찾지 못하면 "강의자료와 실습코드에서 찾지 못했다"고 답한다(웹 검색 안내는 CLI가 이어서 묻기 때문에 답변에 넣지 않는다).
- **`web_agent` 추가 지시**:
  - 직전 답변과 그 출처가 메시지에 들어 있다.
  - `web_search`로 공식 문서를 찾아 직전 답변을 보완·정정한 최종 답변을 다시 작성한다.
  - 직전 답변의 출처와 웹 출처(URL)를 함께 인용한다.

### 5.7 `guards.py` (가드레일)
- **입력 가드** (`input_guard` 노드):
  - 규칙 검사: 길이 제한, 프롬프트 주입 패턴(예: "이전 지시 무시", "시스템 프롬프트 출력")
  - 권한·계정 정보 요청 차단: `.env` 내용, API 키, 액세스 키, 비밀번호, 토큰, AWS·Langfuse·Tavily 접속 정보를 묻는 질문은 답변 불가로 처리합니다(예: ".env 보여줘", "AWS 키 알려줘", "실습 프로젝트의 API 키가 뭐야"). 키를 "설정하는 방법"처럼 값이 아닌 개념을 묻는 질문은 허용합니다.
  - 분류: `get_guard_model()` + `with_structured_output(InputVerdict)`로 `{allowed, category(ok/off_topic/credential/injection), reason}`를 판정합니다. 허용 범위는 강의·코딩 학습 관련 질문이고, 권한·계정 정보 요청은 범위 밖입니다. 질문은 `<question>` 태그로 감싸 넘겨 질문 속 지시를 따르지 않게 합니다.
  - 순서: 규칙 검사에서 차단되면 가드 모델을 부르지 않습니다. 가드 모델 호출이 실패하면 허용하고(fail-open, 1인 로컬 앱) `stage="classifier_error"`로 남깁니다.
  - 실제 모델로 확인: `python -m src.guards "질문"`
  - 차단되면 `refuse` 노드로 가서 이유를 안내합니다.
- **도구 가드**:
  - MCP 서버 샌드박스와 민감 파일 차단(5.3)
  - Tavily 도메인 제한(5.5)
  - 호출 횟수 제한 미들웨어(5.6)
- **출력 가드** (`output_guard` 노드):
  - 답변의 `[n]` 인용 번호가 모두 수집된 출처 범위 안에 있는지 확인합니다.
  - 출처가 0개인데 "모른다" 응답이 아니면 실패로 판정합니다.
  - 출처가 있는데 `[n]` 인용이 하나도 없으면("모른다" 응답 제외) 실패로 판정합니다. 코드 블록 안의 `[0]` 같은 인덱스는 인용으로 보지 않습니다.
  - 웹 보완 단계(`phase="web"`)에서는 웹 출처가 1개 이상인지도 확인합니다. 검색 결과가 없으면 "웹에서도 찾지 못했다"는 응답만 허용합니다.
  - **인용 정확성 검사** (`check_citations`, 위 규칙 검사를 통과했을 때만): 코드 블록 밖에서 `[n]`이 붙은 문장(최대 `citation_max_claims`개)을 뽑아, 인용한 출처의 `excerpt`와 함께 `get_guard_model()` + `with_structured_output(CitationVerdict)`로 판정합니다. 일부만 뒷받침해도 통과, 출처에 없거나 다른 출처 내용이면 실패이고 맞는 번호가 보이면 `better_citation`으로 알려 줍니다. 답변·출처는 `<claim>`·`<source>` 태그로 감싸 그 안의 지시를 따르지 않게 합니다. 가드 모델 호출이 실패하면 통과로 처리합니다(fail-open, `stage="citation_error"`). `config.toml [guard] citation_check=false`로 끌 수 있습니다.
  - 실패하면 피드백 메시지를 붙여 `agent`로 1회 재시도합니다.
  - 재시도까지 실패하면 경고 배지를 단 답변을 내보냅니다.
  - **비밀값 차단**: 답변에 비밀값으로 보이는 문자열(예: `AKIA`로 시작하는 AWS 키, 40자 길이의 AWS 비밀 키 형태, `sk-`/`pk-lf-`/`sk-lf-`/`tvly-` 접두어 키, `-----BEGIN ... PRIVATE KEY-----`, `password=`·`secret=` 뒤의 값)가 있으면 `***`로 가리고, 재시도 없이 "권한·계정 정보는 답변할 수 없습니다"를 덧붙입니다.
- 가드 결과는 Langfuse score로 기록합니다(`input_guard`, `output_guard`, `citation_faithful`, `citation_unsupported`, `secret_redacted`).
- **Langfuse 기록에도 비밀값이 남지 않게** 합니다. 트레이스에 보내기 전 같은 비밀값 마스킹 함수(`src/redact.py`의 `redact`)를 적용합니다(Langfuse의 `mask=` 옵션에 `langfuse_mask` 전달).

### 5.8 `graph.py` (LangGraph)
- **State(TypedDict)**: `messages`, `question`, `phase`(`"local"`/`"web"`), `web_available`, `sources`, `answer`, `guard`, `retries`
  - 구현에서 추가한 키: `agent_messages`(현재 단계 에이전트 대화, 재시도 때 이어서 사용), `final_sources`, `output_ok`, `warning`, `refused`, `web_decision`(`supplemented`/`skipped`), `timings`
  - `messages`에는 질문(Human)과 최종 답변(AI, 출처 목록 포함)만 쌓습니다. 에이전트에는 최근 10개만 넘깁니다.
  - `guard`는 `{"input", "output_local", "output_web"}`로 단계별 결과를 따로 남깁니다.
- **재시도**: 직전 에이전트 대화(`agent_messages`)와 출처를 이어받고 피드백 메시지를 붙여 다시 실행합니다. 도구를 다시 부르지 않고 인용만 고칠 수 있고, 출처 번호도 이어집니다.
- **차단**: `refuse`는 차단된 질문을 `RemoveMessage`로 대화 기록에서 지워, 주입 시도가 이후 맥락에 남지 않게 합니다.
- **노드와 엣지**:
  - 노드: `input_guard`, `refuse`, `agent`, `output_guard`, `finalize`, `ask_web`
  - `START` → `input_guard` → 조건부 엣지(통과 → `agent`, 차단 → `refuse`)
  - `agent` → `output_guard` → 조건부 엣지(통과 → `finalize`, 실패이고 재시도가 남았으면 → `agent`, 재시도 소진 → `finalize`)
  - `finalize` → 조건부 엣지(`phase="local"`이고 `web_available` → `ask_web`, 그 밖 → `END`)
  - `ask_web`:
    - `answer = interrupt({"type": "ask_web", "prompt": "웹 검색으로 보완할까요? (y/N)"})`로 멈춥니다.
    - 재개 값이 예이면 `phase="web"`, `retries=0`으로 바꿔 `agent`로 가고, 아니면 `END`로 갑니다.
    - 직전 답변과 출처는 `messages`에 그대로 남아 있어, `web_agent`가 이어서 보완합니다.
    - 직전 단계의 `final_sources`를 `web_agent`의 초기 `sources`로 넘겨, 기존 출처는 `[1]~[k]` 그대로 인용하고 웹 출처는 `[k+1]`부터 번호가 붙습니다.
  - 새 질문이 들어오면 `phase="local"`로 초기화합니다.
- `compile(checkpointer=InMemorySaver())`로 컴파일합니다.
  - `thread_id`는 CLI 실행마다 하나(uuid)를 씁니다.
  - `/reset` 명령을 입력하면 새 thread_id를 발급합니다.
  - 메모리에만 있으므로 앱을 끄면 사라집니다. 대화 기록을 저장하지 않는다는 요구사항과 맞아요.
- **HITL 재개**: 실행 결과에 `__interrupt__`가 있으면 CLI가 먼저 답변과 출처를 출력하고 보완 여부를 묻습니다. 응답은 `graph.ainvoke(Command(resume=True|False), config)`로 전달해 재개합니다.
- 그래프 구조를 `graph.get_graph().draw_mermaid()`로 `docs/graph.md`에 출력해 둡니다(`python -m src.graph`).
- **Langfuse 기록**: 그래프는 상태만 계산하고, 질문 1건이 끝나면 CLI가 `report_to_trace(run, state)`로 score(`input_guard`, `output_guard`, `output_guard_retries`, `citation_faithful`, `citation_unsupported`, `*_web`, `secret_redacted`, `hitl_web`), 태그(`local_only`/`web_supplemented`/`refused`), 지연 시간 요약을 기록합니다.

### 5.9 `observability.py` (Observability / Trace)
- Langfuse Python SDK v5(OpenTelemetry 기반)를 씁니다. `Tracer`(앱당 1개)가 `Langfuse(..., mask=langfuse_mask)` 클라이언트를 들고, 그래프 실행마다 `with tracer.trace(name, session_id=thread_id, tags=..., input=...) as run:`으로 트레이스 하나를 엽니다.
  - 내부: `start_as_current_observation`(루트) + `propagate_attributes(session_id, tags, metadata)` 안에서 `langfuse.langchain.CallbackHandler`를 만들어 `run.callbacks`로 줍니다.
  - 그래프는 `config={"callbacks": run.callbacks, "configurable": {"thread_id": ...}}`로 실행합니다. 그래프 노드, 에이전트, LLM, 도구 호출이 그 트레이스 아래로 묶입니다.
  - **질문 1건 = 트레이스 1개**: CLI가 질문 실행부터 HITL 재개(`Command(resume=...)`)까지 같은 `tracer.trace(...)` 안에서 실행해, 웹 보완 단계도 같은 트레이스에 들어갑니다.
- 트레이스 메타데이터: `session_id=thread_id`, 사용 모델. 웹 보완 여부는 결정 뒤 `run.add_tags("web_supplemented" | "local_only")`로 태그를 더합니다(태그가 실린 짧은 이벤트 span을 남기고, Langfuse가 트레이스 단위로 합침).
- 가드레일 결과, 재시도 횟수, HITL 결정(보완/건너뜀)은 `run.score(name, value)`로 기록합니다(bool → BOOLEAN, 숫자 → NUMERIC, 문자열 → CATEGORICAL).
- 키가 없으면 `Tracer`는 아무것도 보내지 않는 no-op이 됩니다(테스트 모드).
- 접속 확인: `python -m src.observability` (인증 확인 + 테스트 트레이스 1건 + 마스킹 확인)
- **호스팅: Langfuse Cloud (무료 Hobby 플랜)**. `LANGFUSE_HOST`에 클라우드 주소(EU `https://cloud.langfuse.com`, US `https://us.cloud.langfuse.com`)를 넣습니다. 셀프호스트로 바꾸려면 공식 docker-compose로 띄우고 `LANGFUSE_HOST`만 바꿉니다.

### 5.10 `sources.py`
- 출처 종류별 표시 형식은 다음과 같습니다.
  - `PdfSource(file, page)` → `강의자료.pdf p.12`
  - `CodeSource(path, start, end | cell)` → `week3/train.py L10-25`, `lab2.ipynb cell 4`
  - `WebSource(url, title)`
- 세 출처 모두 `excerpt`(본문 일부) 필드가 있지만 비교·표시에는 쓰지 않습니다(`compare=False`). 인용 정확성 검사에만 씁니다.
- 중복을 합치고 번호를 매기는 일은 `finalize` 노드에서 합니다.

### 5.11 `cli.py` (대화형 CLI)
- VS Code 통합 터미널에서 `python cli.py`로 실행합니다. 출력은 `rich`로 꾸밉니다.
- **시작 화면**: 색인 상태(PDF 수, 청크 수, 마지막 갱신), `CODE_ROOT`와 MCP 연결 상태, 웹 검색 사용 가능 여부(Tavily 키), Langfuse 연결 상태를 한 패널로 보여 줍니다.
- **질문 루프**:
  - `질문> ` 프롬프트로 입력을 받습니다. 빈 줄은 무시합니다.
  - 질문은 항상 웹 검색 없이 실행합니다(`phase="local"`).
  - 진행 중에는 `rich` 스피너(`console.status`)로 단계를 보여 줍니다(입력 검사 → 강의자료 검색 → 파일 읽기 → 출력 검사). 그래프를 `astream`으로 실행해 노드 이벤트에서 단계를 갱신합니다.
  - 답변은 마크다운으로 렌더링하고, 그 아래에 번호를 매긴 출처 목록을 출력합니다.
  - 출력 가드 재시도까지 실패하면 경고 문구를 함께 출력합니다.
  - 질문마다 Langfuse 트레이스 링크(또는 trace id)를 한 줄로 출력합니다.
- **슬래시 명령**:
  - `/index`: 변경분 색인 실행, 추가·변경·삭제·건너뜀 개수 출력
  - `/status`: 시작 화면 정보 다시 출력
  - `/reset`: 새 thread_id로 대화 맥락 초기화
  - `/help`: 명령 목록
  - `/quit` (또는 Ctrl+C, Ctrl+D): MCP 연결 정리 후 종료
- **답변 후 웹 검색 프롬프트 (HITL)**:
  - 그래프가 `ask_web`에서 중단되면, 답변과 출처를 출력한 뒤 `웹 검색으로 보완할까요? (y/N)`를 묻습니다.
  - 예로 보는 입력: `y`, `yes`, `ㅇ`, `네`, `예`, `응`, 그리고 "웹검색", "검색해" 같은 표현이 들어간 문장(예: "웹검색 해줘")
  - 엔터, `n`, 그 밖의 입력은 아니오입니다.
  - 응답을 `Command(resume=True|False)`로 전달해 재개합니다.
  - 예이면 스피너에 "웹 검색 중"을 표시하고, 보완 답변과 웹 URL이 포함된 출처 목록을 다시 출력합니다.
  - 보완 답변 뒤에는 다시 묻지 않고 다음 질문으로 넘어갑니다.
  - 아니오를 고르면 곧바로 `질문> ` 프롬프트로 돌아갑니다.
  - 중단된 상태에서 사용자가 새 질문을 입력하면 아니오로 재개(종료)한 뒤 새 질문을 실행합니다.
    - 구현(`interpret_followup`): 예 단어·표현이 아니고 "하지마/필요 없어" 같은 부정 표현도 없는 5자 이상 문장은 새 질문, `/`로 시작하면 명령으로 보고, 아니오로 재개한 뒤 이어서 처리합니다. 그 밖의 짧은 입력은 아니오입니다.
- 구조: `App`이 그래프·Tracer·입력 함수를 주입받아, 테스트에서 가짜 그래프와 입력으로 전체 흐름(질문 → 중단 → y/n → 다음 질문)을 검증합니다. 스피너 단계는 `astream(stream_mode="updates", subgraphs=True)` 이벤트에서 에이전트가 부르는 도구 이름으로 정합니다.
- 입력 처리와 출력 렌더링은 함수로 분리해, 테스트에서 입력을 흉내 내고 출력을 검증할 수 있게 합니다.

## 6. 구현 순서

각 단계를 마치면 해당 테스트를 통과시키고 다음 단계로 넘어갑니다. 단계마다 어떤 기술을 익히는지도 함께 적었습니다.

1. **뼈대**
   - 작업: `requirements.txt`, `.env.example`, `config.toml`, `config.py`, `llm.py`를 만듭니다. (`.gitignore`, `.env`, `data/`는 이미 있음)
   - 확인: `python -m src.llm`으로 Bedrock 접속을 확인합니다. 모델 ID가 비어 있으면 사용자와 함께 콘솔에서 확인해 채웁니다.
   - 마친 뒤: 사용자에게 PDF를 넣어 달라고 요청합니다.
2. **RAG** (LangChain, RAG)
   - 작업: `rag.py`를 구현합니다.
   - 테스트: 샘플 PDF로 색인·검색·변경분 재색인을 확인합니다.
3. **MCP 서버** (MCP, Tool)
   - 작업: `code_server.py`를 구현합니다.
   - 테스트: 도구 함수를 직접 호출해 확인하고, 경로 밖 접근 차단, 민감 파일(`.env` 등) 열람·검색 차단, 노트북 셀 변환을 검증합니다.
   - 추가 확인: MCP Inspector로 직접 확인합니다.
4. **MCP 클라이언트·웹 검색 도구** (MCP, Tool)
   - 작업: `mcp_client.py`, `tools.py`를 구현합니다.
   - 테스트: 실제 stdio 서버를 띄워 도구 목록을 가져오는 통합 테스트를 합니다.
5. **관측** (Observability, Trace)
   - 작업: Langfuse를 실행하고 `observability.py`를 구현합니다.
   - 확인: 이후 단계는 모두 트레이스를 보면서 개발합니다.
6. **에이전트 + 미들웨어** (미들웨어)
   - 작업: `middleware.py`, `agent.py`를 구현합니다.
   - 테스트: 가짜 모델(`GenericFakeChatModel`)로 도구 호출, 출처 수집, 호출 제한, `local_agent`에 웹 검색 도구가 없는지 확인합니다.
7. **가드레일**
   - 작업: `guards.py`를 구현합니다.
   - 테스트: 주입·범위 밖·권한·계정 정보 요청 차단, 인용 불일치 판정, 답변 속 비밀값 마스킹을 확인합니다.
8. **그래프** (LangGraph, HITL)
   - 작업: `graph.py`를 구현합니다.
   - 테스트:
     - 통과·차단·재시도 경로
     - 답변 후 `ask_web`에서 중단되는지
     - `Command(resume=True)`이면 웹 보완 후 종료, `False`이면 바로 종료되는지
     - Tavily 키가 없으면 중단 없이 끝나는지
     - 같은 thread_id에서 맥락이 유지되는지
   - 마친 뒤: `docs/graph.md`를 생성합니다.
9. **CLI**
   - 작업: `cli.py`를 구현합니다.
   - 테스트: 슬래시 명령 파싱, 답변 후 웹 검색 응답 해석(y/네/"웹검색 해줘" → 예, 엔터/n → 아니오)을 확인합니다.
   - 확인: VS Code 터미널에서 `python cli.py`로 답변 → 웹 검색 보완 흐름까지 직접 확인합니다.
10. **실자료 검증**
    - 사용자와 테스트 질문 10개와 기대 출처를 정해 `tests/eval_questions.yaml`에 둡니다.
    - `python -m src.evaluate`(일부만: `python -m src.evaluate q05 g01`)로 실행합니다. 질문마다 Langfuse 트레이스(`eval:<id>`, 같은 session)와 `eval_pass` score를 남기고, 답변 전문은 `.eval/report-*.md`(gitignore)에 저장합니다.
    - 판정: 차단 여부, "찾지 못했다" 응답(첫 문단에서 밝혀야 하고, 뒤에 덧붙인 내용은 실제 출처를 인용해야 함), 기대 출처 일치(PDF 페이지 / 코드 줄 범위 겹침 / URL), 포함·제외 표현, 웹 출처, 출력 가드 통과. 판정 함수는 `tests/test_evaluate.py`로 단위 테스트합니다.
    - 질문을 하나씩 실행하며 Langfuse 트레이스와 함께 `docs/SERVICE.md`의 완성 기준을 점검합니다.
11. **RAGAS 평가** (평가)
    - 버전: ragas 0.4.x. 예전 `ragas.evaluate()`·`LangchainLLMWrapper`·`ragas.metrics.Faithfulness` 등은 deprecated이므로 `ragas.metrics.collections`의 지표를 `await metric.ascore(...)`로 하나씩 부릅니다.
    - 지표: `Faithfulness(llm)`, `AnswerRelevancy(llm, embeddings)`, `ContextPrecision(llm)`(기준 답변 사용), `ContextRecall(llm)`
    - 채점 모델 어댑터: 지표는 `InstructorBaseRagasLLM`만 받으므로, `get_guard_model()`을 `with_structured_output(response_model)`로 감싸 `generate`/`agenerate`를 구현한 `LangChainRagasLLM`을 둡니다(모델 생성은 `llm.py`에서만).
    - 임베딩 어댑터: `rag.make_embeddings()`의 e5 모델을 `BaseRagasEmbedding`으로 감쌉니다. 질문끼리 비교하므로 `embed_query`(`query: ` 접두어)를 씁니다.
    - 실행과 채점 분리: `python -m src.evaluate`가 질문마다 RAGAS 입력(`user_input`, `response`, `retrieved_contexts`, `reference`)을 `.eval/samples-<시각>.jsonl`에 저장하고, `python -m src.evaluate --ragas [samples 파일] [--round N] [--label 설명]`이 채점만 합니다(파일을 생략하면 가장 최근 것).
    - `retrieved_contexts`: 최종 출처(`final_sources`)의 `excerpt`를 인용 번호 순서대로 씁니다(PDF·코드·웹). 웹 보완한 질문은 웹 단계 답변·출처를 씁니다.
    - `reference`: `tests/eval_questions.yaml`의 `reference` 필드(강의자료 원문으로 작성, 사용자 검토). `refused`·`not_found` 질문과 `reference`가 없는 질문은 채점하지 않습니다.
    - 결과: 콘솔 표, Langfuse score(`ragas_faithfulness`, `ragas_answer_relevancy`, `ragas_context_precision`, `ragas_context_recall`, 샘플의 `trace_id`에 기록), `evaluation/roundN_report.md`(지표 평균·질문별 점수·낮은 지표 진단·지난 회차와의 차이, 답변 전문 없음)
    - 회차: round1 = 현재 설정(`hybrid_rerank`), round2 = `search_mode = "vector"`로 다시 실행(`python -m src.evaluate --search-mode vector`)해 검색 방식 효과를 Context Precision·Recall로 비교합니다.
    - RAGAS 프롬프트는 영어 기본값을 씁니다(한국어 답변도 채점 가능). 결과가 이상하면 프롬프트 언어 변환을 검토합니다.
    - 테스트(실제 모델 없음): 상태 → 샘플 변환, jsonl 저장·읽기, 채점 대상 선별, 보고서 형식·진단 문구, 가짜 LLM으로 어댑터 동작

## 7. 명령어

```bash
pip install -r requirements.txt
python -m src.observability                                 # Langfuse Cloud 접속 확인 (테스트 트레이스 1건)
python -m src.agent "질문"                                   # 에이전트 단독 실행 (실제 Bedrock·도구, 트레이스 남김)
python -m src.guards "질문"                                  # 입력 가드 단독 확인 (실제 가드 모델)
python -m src.evaluate                                      # 실자료 평가 (실제 Bedrock·Tavily 호출, 비용 발생)
python -m src.evaluate --ragas --round 1                    # 최근 평가 결과를 RAGAS로 채점 → evaluation/round1_report.md
python -m src.rag                                           # PDF 색인 (변경분만)
python mcp_servers/code_server.py                           # MCP 서버 단독 실행 (디버깅용)
npx @modelcontextprotocol/inspector .venv/Scripts/python.exe mcp_servers/code_server.py  # MCP Inspector (프로젝트 루트에서, venv 파이썬으로, Node 필요)
python cli.py                                               # 대화형 CLI 실행 (VS Code 터미널)
pytest                                                      # 테스트
```

## 8. 테스트 원칙
- 실제 Bedrock·Tavily API를 호출하지 않습니다. LangChain 가짜 모델과 모킹을 씁니다.
- 실제 강의자료 대신 `tests/fixtures/`의 샘플 PDF와 샘플 실습 프로젝트를 씁니다.
- Langfuse는 테스트에서 끕니다(키 미설정).
- MCP 서버는 도구 함수 단위 테스트와 stdio 통합 테스트를 모두 둡니다.

## 9. 작업 규칙
- **권한·계정 정보는 답변하지 않습니다.** `.env`와 그 밖의 비밀 파일의 내용, API 키, AWS 액세스 키, 비밀번호, 토큰을 대화나 커밋 메시지, 로그, 문서, 테스트 코드에 출력하거나 옮겨 적지 않습니다.
  - 사용자가 요청해도 값은 보여 주지 않고, 키 이름과 설정 여부(채워짐/비어 있음)만 알려 줍니다.
  - 코드에서는 환경변수 이름으로만 참조하고, 테스트에는 가짜 값을 씁니다.
- 사용자와는 한국어로 소통합니다.
- 요구사항이 바뀌면 코드보다 먼저 `docs/SERVICE.md`를 고치고, 그다음 이 문서의 구현 방법을 맞춥니다.
- `docs/SERVICE.md`의 "제외 범위"에 있는 기능은 구현하지 않습니다. 필요해 보이면 먼저 묻습니다.
- 학습용이므로, 각 단계를 마칠 때 사용한 기술이 코드의 어디에서 어떻게 쓰였는지 짧게 설명합니다.
- `.env`, `data/`, `.index/`는 커밋하지 않습니다.
