# QA Pipeline — 상담 품질 자동 채점 시스템

상담사와 고객 간의 대화(STT JSON)를 입력받아 **자동 NLP**, **자동 LLM**, **수동 평가** 세 가지 방식으로 100점 만점 QA 채점을 수행하는 백엔드 파이프라인입니다.

## 평가 체계

| 대분류 | 배점 | 주요 항목 |
|--------|------|-----------|
| 응대품질 | 60점 | 인사, 화답인사, 공감, 말겹침, 무응답, 전문적 태도, 신속성, 어조 등 |
| 응대내용 | 25점 | 개인정보 처리, 정확도, 문제 해결, 쉬운 설명, 적극적 응대 |
| 서비스 | 15점 | 취소/환불 수수료, 금액 안내, 상품 정보, 취소 가능 시점 |

### 세 가지 평가 방식

- **자동 NLP (~44%)** — 룰 기반 키워드 매칭 + 타이밍 분석 (9개 항목)
- **자동 LLM (~56%)** — LLM 프롬프트 기반 시맨틱 평가 (10개 항목)
- **수동 평가** — 평가자 직접 판정 (어조, 한숨/단선, 과도한 개인정보 확인)

## 빠른 시작

### 1. 의존성 설치

```bash
pip install -r requirements.txt
```

### 2. 환경변수 설정

```bash
cp .env.example .env
# .env 파일에서 OPENAI_API_KEY 설정 (LLM 평가 사용 시)
```

### 3. 서버 실행

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. API 문서 확인

브라우저에서 `http://localhost:8000/docs` 접속

## API 엔드포인트

### 평가 API

| Method | Path | 설명 |
|--------|------|------|
| `POST` | `/api/v1/evaluate` | 자동 평가 실행 (NLP + LLM) |
| `POST` | `/api/v1/evaluate/manual` | 수동 평가 입력 + 최종 점수 산출 |
| `GET` | `/api/v1/evaluate/{call_id}` | 평가 결과 조회 |
| `POST` | `/api/v1/evaluate/batch` | 일괄 평가 (다건) |

### Admin API

| Method | Path | 설명 |
|--------|------|------|
| `GET` | `/api/v1/admin/config/scoring` | 채점 설정 조회 |
| `GET` | `/api/v1/admin/config/dictionaries` | NLP 사전 조회 |
| `GET` | `/api/v1/admin/config/thresholds` | 임계값 설정 조회 |
| `GET/PUT/DELETE` | `/api/v1/admin/dictionaries/{dict_id}` | 키워드 사전 CRUD |
| `GET/POST/PUT/DELETE` | `/api/v1/admin/faq/{faq_id}` | FAQ 관리 |
| `GET/POST/PUT` | `/api/v1/admin/services/{service_id}` | 서비스 프로필 관리 |
| `GET/POST/PUT/DELETE` | `/api/v1/admin/exceptions/{rule_id}` | 예외 규정 관리 |

## 평가 요청 예시

```json
{
  "call_id": "CALL-001",
  "service_id": "musinsa",
  "channel": "call",
  "call_start_epoch": 1740063600.0,
  "call_end_epoch": 1740063660.0,
  "agent_name": "김철수",
  "utterances": [
    {
      "speaker": "agent",
      "text": "안녕하세요 패션을 사랑하는 무신사 서포터 김철수입니다",
      "start_time": 0.5,
      "end_time": 3.2
    },
    {
      "speaker": "customer",
      "text": "네 안녕하세요 주문 취소 좀 하려구요",
      "start_time": 3.5,
      "end_time": 6.1
    }
  ]
}
```

## 프로젝트 구조

```
QA-Pipeline/
├── app/
│   ├── main.py                     # FastAPI 엔트리포인트
│   ├── schemas/                    # Pydantic 데이터 스키마
│   │   ├── stt_input.py            #   STT 입력
│   │   ├── evaluation_result.py    #   평가 결과
│   │   ├── manual_input.py         #   수동 평가 입력
│   │   └── admin.py                #   Admin 관리 (사전/임계값/배점 등)
│   ├── core/                       # 핵심 모듈
│   │   ├── preprocessor.py         #   전처리 (턴 파싱, gap/overlap 계산)
│   │   ├── aggregator.py           #   점수 집계 (FAIL 우선 → 항목별 합산)
│   │   └── config_loader.py        #   설정 로더 (YAML)
│   ├── engines/
│   │   ├── nlp/                    # NLP 엔진 (룰 기반)
│   │   │   ├── engine.py           #   NLP 메인 (9개 룰 통합 실행)
│   │   │   ├── keyword_matcher.py  #   키워드 매칭 유틸
│   │   │   ├── timing_analyzer.py  #   타이밍 분석 유틸
│   │   │   ├── fail_detector.py    #   FAIL 검출기 (욕설)
│   │   │   └── rules/             #   9개 개별 룰
│   │   │       ├── greeting.py         # 인사 (첫/끝)
│   │   │       ├── reply_greeting.py   # 화답인사 + 불편 화답
│   │   │       ├── overlap.py          # 말겹침
│   │   │       ├── no_response.py      # 무응답
│   │   │       ├── profanity.py        # 욕설/금지어 FAIL
│   │   │       ├── interruption.py     # 말끊기
│   │   │       ├── speech_ending.py    # 상담어미
│   │   │       ├── promptness.py       # 신속성
│   │   │       └── personal_info.py    # 개인정보 확인
│   │   └── llm/                    # LLM 엔진 (프롬프트 기반)
│   │       ├── engine.py           #   LLM 메인 (10개 항목 병렬 호출)
│   │       ├── prompt_manager.py   #   프롬프트 템플릿 관리
│   │       ├── llm_caller.py       #   OpenAI API 비동기 호출
│   │       └── response_parser.py  #   JSON 응답 파싱/정규화
│   ├── api/
│   │   ├── routes.py               # 평가 API (4개 엔드포인트)
│   │   └── admin_routes.py         # Admin API (19개 엔드포인트)
│   └── storage/
│       ├── base.py                 # 추상 저장소 인터페이스
│       └── json_storage.py         # JSON 파일 기반 MVP 저장소
├── config/
│   ├── scoring_config.yaml         # 배점/감점/임계값 전체 설정
│   ├── nlp_dictionaries.yaml       # NLP 키워드 사전 (참조 1~11)
│   └── llm_prompts/                # LLM 프롬프트 10개
│       ├── empathy.txt             #   공감
│       ├── customer_oriented.txt   #   고객향 상담
│       ├── professional_speech.txt #   전문적 화법
│       ├── proactiveness.txt       #   적극성/회피
│       ├── convenience.txt         #   편리/재질의
│       ├── privacy_notice.txt      #   개인정보 취급 안내
│       ├── accuracy.txt            #   정확도
│       ├── problem_solving.txt     #   문제 해결
│       ├── easy_explanation.txt    #   쉬운 설명
│       └── active_response.txt     #   적극적 응대
└── tests/
    ├── fixtures/sample_stt.json    # 테스트용 STT 샘플
    ├── test_preprocessor.py        # 전처리 테스트 (11개)
    └── test_nlp_engine.py          # NLP 엔진 테스트 (7개)
```

## 파이프라인 흐름

```
STT JSON 입력
    │
    ▼
┌─────────────┐
│  전처리      │  턴 파싱 → gap/overlap 계산 → 구간 분리
└──────┬──────┘
       │
       ▼
┌─────────────┐     ┌─────────────────────────────────┐
│ FAIL 검사   │────▶│  욕설 검출 → 전 항목 0점 처리    │
└──────┬──────┘     └─────────────────────────────────┘
       │ PASS
       ▼
┌──────────────────────────────────────────────┐
│          병렬 실행                             │
│  ┌────────────┐        ┌───────────────┐     │
│  │ NLP 엔진   │        │  LLM 엔진     │     │
│  │ (9개 룰)   │        │ (10개 프롬프트)│     │
│  └────────────┘        └───────────────┘     │
└──────────────────────────┬───────────────────┘
                           │
                           ▼
                   ┌──────────────┐
                   │  점수 집계    │  항목별 합산 → 카테고리 분류
                   └──────┬───────┘
                          │
                          ▼
                ┌─────────────────┐
                │ 자동 평가 결과   │ + 수동 평가 대기 항목
                └────────┬────────┘
                         │
                    (수동 평가 입력)
                         │
                         ▼
                ┌─────────────────┐
                │  최종 리포트     │  100점 만점
                └─────────────────┘
```

## 설정 관리

### 배점/임계값 (`config/scoring_config.yaml`)

항목별 배점, 감점 단계, 채널별 활성화, 평가 방법 등을 YAML로 관리합니다.
주요 임계값:

| 설정 | 기본값 | 설명 |
|------|--------|------|
| `th_opening_window` | 5.0초 | 첫인사 판정 구간 |
| `th_closing_window` | 20.0초 | 끝인사 판정 구간 |
| `th_overlap_min` | 0.15초 | 말겹침 최소 시간 |
| `th_no_response` | 15.0초 | 무응답 판정 시간 |
| `th_promptness_immediate` | 1.0초 | 즉각 응답 기준 |
| `th_promptness_delayed` | 3.0초 | 지연 응답 기준 |

### NLP 사전 (`config/nlp_dictionaries.yaml`)

11개 참조 사전(금지어, 무시/무관심 표현, 비언어 발화, 내부용어 등)을 관리합니다.
Admin API를 통해 프론트에서 동적으로 추가/수정/삭제가 가능합니다.

### LLM 프롬프트 (`config/llm_prompts/`)

10개 평가 항목별 프롬프트 템플릿. `{CALL_STT}` 플레이스홀더에 STT 텍스트가 자동 삽입됩니다.

## FAIL 조건

아래 조건 발생 시 **전 항목 0점** 처리:

- 상담원 발화에서 욕설/금지어 검출 (자동 NLP)
- 상담원의 한숨/단선 (수동 평가)
- 불필요한 개인정보 확인 (수동 평가)

## 테스트

```bash
python3 -m pytest tests/ -v
```

## 기술 스택

- **Python 3.10+** / **FastAPI** / **Pydantic v2**
- **OpenAI API** (LLM 평가)
- **PyYAML** (설정 관리)
- **pytest** (테스트)

## 라이선스

내부 프로젝트
