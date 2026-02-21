# QA Pipeline 개발 플랜 (Development Plan)

> 상담사-고객 대화 STT JSON을 입력받아 자동 NLP / 자동 LLM / 수동평가 세 가지 방식으로  
> 100점 만점 QA 채점을 수행하는 백엔드 파이프라인

---

## 1. 프로젝트 구조

```
QA-Pipeline/
├── README.md
├── requirements.txt
├── .env.example                    # LLM API 키 등 환경변수 템플릿
├── config/
│   ├── scoring_config.yaml         # 항목별 배점/감점 설정
│   ├── nlp_dictionaries.yaml       # NLP 키워드 사전 (참조 1~11)
│   └── llm_prompts/                # LLM 프롬프트 템플릿
│       ├── empathy.txt             # 공감 (3.0)
│       ├── customer_oriented.txt   # 고객향 상담 (7.2)
│       ├── professional_speech.txt # 전문적 화법 (7.4)
│       ├── proactiveness.txt       # 적극성/회피 (7.5)
│       ├── convenience.txt         # 편리/재질의 (7.6) ← 신규 작성
│       ├── privacy_notice.txt      # 개인정보 취급 안내 (8.1) ← 신규 작성
│       ├── accuracy.txt            # 정확도 (9.0) ← 신규 작성
│       ├── problem_solving.txt     # 문제 해결 (10.1)
│       ├── easy_explanation.txt    # 쉬운 설명 (10.2)
│       └── active_response.txt     # 적극적 응대 (10.3)
├── app/
│   ├── __init__.py
│   ├── main.py                     # FastAPI 엔트리포인트
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── stt_input.py            # STT 입력 스키마
│   │   ├── evaluation_result.py    # 평가 결과 스키마
│   │   └── manual_input.py         # 수동 평가 입력 스키마
│   ├── core/
│   │   ├── __init__.py
│   │   ├── preprocessor.py         # 전처리 모듈
│   │   ├── aggregator.py           # 점수 집계기
│   │   └── config_loader.py        # 설정 로더
│   ├── engines/
│   │   ├── __init__.py
│   │   ├── nlp/
│   │   │   ├── __init__.py
│   │   │   ├── engine.py           # NLP 엔진 메인
│   │   │   ├── keyword_matcher.py  # 키워드 매칭기
│   │   │   ├── timing_analyzer.py  # 타이밍 분석기
│   │   │   ├── fail_detector.py    # FAIL 검출기
│   │   │   └── rules/
│   │   │       ├── __init__.py
│   │   │       ├── greeting.py         # 1.0 인사
│   │   │       ├── reply_greeting.py   # 2.0 화답인사 + 불편화답
│   │   │       ├── overlap.py          # 4.0 말겹침
│   │   │       ├── no_response.py      # 5.0 무응답
│   │   │       ├── profanity.py        # 6.0 FAIL-욕설
│   │   │       ├── interruption.py     # 7.1 말끊기
│   │   │       ├── speech_ending.py    # 7.3 상담어미
│   │   │       ├── promptness.py       # 7.7 신속성
│   │   │       └── personal_info.py    # 8.2 개인정보 확인
│   │   └── llm/
│   │       ├── __init__.py
│   │       ├── engine.py           # LLM 엔진 메인
│   │       ├── prompt_manager.py   # 프롬프트 관리
│   │       ├── llm_caller.py       # LLM API 호출
│   │       └── response_parser.py  # 응답 파싱/검증
│   └── api/
│       ├── __init__.py
│       └── routes.py               # API 라우트
└── tests/
    ├── __init__.py
    ├── fixtures/
    │   └── sample_stt.json         # 테스트용 STT 샘플
    ├── test_preprocessor.py
    ├── test_nlp_engine.py
    ├── test_llm_engine.py
    └── test_aggregator.py
```

---

## 2. 데이터 스키마

### 2.1 STT 입력 스키마 (`schemas/stt_input.py`)

```python
from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum

class ChannelType(str, Enum):
    CALL = "call"
    CHAT = "chat"
    BOARD = "board"

class Speaker(str, Enum):
    AGENT = "agent"
    CUSTOMER = "customer"
    SYSTEM = "system"

class Utterance(BaseModel):
    speaker: Speaker
    text: str
    start_time: float = Field(..., description="발화 시작 시각 (초)")
    end_time: float = Field(..., description="발화 종료 시각 (초)")

class STTInput(BaseModel):
    call_id: str
    channel: ChannelType = ChannelType.CALL
    call_start_epoch: float = Field(..., description="콜 시작 Unix timestamp")
    call_end_epoch: float = Field(..., description="콜 종료 Unix timestamp")
    agent_name: Optional[str] = None
    utterances: List[Utterance]
```

### 2.2 전처리 결과 스키마 (`core/preprocessor.py` 내부)

```python
class Turn(BaseModel):
    """연속된 같은 화자 발화를 하나로 묶은 단위"""
    speaker: Speaker
    texts: List[str]
    combined_text: str
    start_time: float
    end_time: float
    turn_index: int

class GapInfo(BaseModel):
    """발화 간 무음 구간"""
    after_turn_index: int
    gap_start: float
    gap_end: float
    duration: float           # gap_end - gap_start (초)
    prev_speaker: Speaker
    next_speaker: Speaker

class OverlapInfo(BaseModel):
    """발화 겹침 구간"""
    utterance_a_index: int    # 먼저 시작한 발화
    utterance_b_index: int    # 나중에 시작한 발화
    overlap_start: float
    overlap_end: float
    duration: float           # 겹침 시간 (초)
    speaker_a: Speaker
    speaker_b: Speaker

class Segment(str, Enum):
    OPENING = "opening"       # 첫 5초
    BODY = "body"             # 본문
    CLOSING = "closing"       # 마지막 20초

class PreprocessedData(BaseModel):
    call_id: str
    channel: ChannelType
    total_duration: float      # 전체 통화 시간 (초)
    turns: List[Turn]
    gaps: List[GapInfo]
    overlaps: List[OverlapInfo]
    agent_turns: List[Turn]    # 상담원 턴만 필터
    customer_turns: List[Turn] # 고객 턴만 필터
    opening_utterances: List[Utterance]  # 첫 5초 내 발화
    closing_utterances: List[Utterance]  # 마지막 20초 내 발화
    full_stt_text: str         # LLM 전달용 전체 텍스트 (화자 표시 포함)
```

### 2.3 평가 결과 스키마 (`schemas/evaluation_result.py`)

```python
class ItemScore(BaseModel):
    item_id: str                  # 예: "1.0_greeting"
    item_name: str                # 예: "인사"
    category: str                 # "응대품질" | "응대내용" | "서비스"
    max_score: float              # 배점
    deduction: float              # 감점 (0 이하)
    final_score: float            # max_score + deduction
    eval_method: str              # "nlp" | "llm" | "manual"
    grade: str                    # "pass" | "minor" | "major" | "fail"
    evidence: List[str]           # 감점 근거 문장
    details: Optional[dict]       # 엔진별 상세 결과 (LLM JSON 등)

class FailFlag(BaseModel):
    fail_type: str                # "profanity" | "sigh" | "disconnect" | "excessive_privacy"
    evidence: str
    detected_by: str              # "nlp" | "manual"

class EvaluationResult(BaseModel):
    call_id: str
    channel: ChannelType
    evaluated_at: str             # ISO 8601
    is_fail: bool                 # FAIL 여부
    fail_flags: List[FailFlag]

    # 카테고리별 점수
    quality_score: float          # 응대품질 (60점 만점)
    content_score: float          # 응대내용 (25점 만점)
    service_score: float          # 서비스 (15점 만점)
    total_score: float            # 합산 (100점 만점)

    # 항목별 상세
    item_scores: List[ItemScore]

    # 수동 평가 대기 항목
    pending_manual: List[str]     # 수동 평가 필요 item_id 목록

    # 자동 평가 완료 점수 (수동 평가 제외)
    auto_score: float             # NLP + LLM 합산
    auto_max: float               # 자동 평가 가능 최대 점수
```

### 2.4 수동 평가 입력 스키마 (`schemas/manual_input.py`)

```python
class ManualItemInput(BaseModel):
    item_id: str                  # "6.2_sigh" | "7.8_tone" | "8.3_excessive_privacy"
    score: float                  # 평가 점수
    is_fail: bool = False         # FAIL 여부
    comment: Optional[str] = None # 평가자 코멘트

class ManualEvaluationInput(BaseModel):
    call_id: str
    evaluator_id: str
    items: List[ManualItemInput]
```

---

## 3. 백엔드 API 엔드포인트

### 3.1 API 라우트 설계 (`api/routes.py`)

```
POST   /api/v1/evaluate              # 자동 평가 실행 (NLP + LLM)
POST   /api/v1/evaluate/manual       # 수동 평가 입력 + 최종 점수 산출
GET    /api/v1/evaluate/{call_id}    # 평가 결과 조회
POST   /api/v1/evaluate/batch        # 일괄 평가 (다건)
GET    /api/v1/config/scoring        # 현재 채점 설정 조회
GET    /api/v1/config/dictionaries   # NLP 사전 조회
GET    /api/v1/health                # 헬스 체크
```

#### `POST /api/v1/evaluate` - 자동 평가 실행

**Request:**
```json
{
  "call_id": "CALL-20250220-001",
  "channel": "call",
  "call_start_epoch": 1740063600.0,
  "call_end_epoch": 1740063930.0,
  "agent_name": "김철수",
  "utterances": [
    {
      "speaker": "agent",
      "text": "안녕하세요 패션을 사랑하는 무신사 서포터 김철수입니다 무엇을 도와드릴까요",
      "start_time": 0.5,
      "end_time": 4.2
    },
    {
      "speaker": "customer",
      "text": "네 안녕하세요 주문 취소 좀 하려구요",
      "start_time": 4.5,
      "end_time": 6.8
    },
    {
      "speaker": "agent",
      "text": "네 안녕하세요 감사합니다 주문 취소 문의시군요 확인 도와드리겠습니다",
      "start_time": 7.0,
      "end_time": 10.5
    }
  ]
}
```

**Response:**
```json
{
  "call_id": "CALL-20250220-001",
  "channel": "call",
  "evaluated_at": "2025-02-20T19:00:00+09:00",
  "is_fail": false,
  "fail_flags": [],
  "quality_score": 55.0,
  "content_score": 22.0,
  "service_score": 0.0,
  "total_score": 77.0,
  "auto_score": 77.0,
  "auto_max": 94.0,
  "pending_manual": ["6.2_sigh", "7.8_tone", "8.3_excessive_privacy"],
  "item_scores": [
    {
      "item_id": "1.0_greeting",
      "item_name": "인사",
      "category": "응대품질",
      "max_score": 5.0,
      "deduction": 0.0,
      "final_score": 5.0,
      "eval_method": "nlp",
      "grade": "pass",
      "evidence": [],
      "details": {
        "opening_detected": true,
        "closing_detected": true,
        "opening_keywords": {"안녕": true, "무신사": true, "서포터": true},
        "opening_time": 0.5,
        "closing_time": null
      }
    }
  ]
}
```

#### `POST /api/v1/evaluate/manual` - 수동 평가 입력

**Request:**
```json
{
  "call_id": "CALL-20250220-001",
  "evaluator_id": "QA-001",
  "items": [
    {
      "item_id": "6.2_sigh",
      "score": 0.0,
      "is_fail": false,
      "comment": "한숨 없음"
    },
    {
      "item_id": "7.8_tone",
      "score": 3.0,
      "is_fail": false,
      "comment": "전반적으로 친절한 어조"
    },
    {
      "item_id": "8.3_excessive_privacy",
      "score": 0.0,
      "is_fail": false,
      "comment": "해당 없음"
    }
  ]
}
```

**Response:** `EvaluationResult` (수동 점수 반영된 최종 결과)

---

## 4. NLP 엔진 상세 스펙

### 4.1 전체 NLP 항목 목록 (9개 항목)

| item_id | 항목 | 배점 | 감점단계 | 카테고리 |
|---------|------|------|----------|----------|
| `1.0_greeting` | 인사 | 5 | -5/-2/0 | 응대품질 |
| `2.0_reply_greeting` | 화답인사 | 5 | -5/-3/0 | 응대품질 |
| `2.1_discomfort_reply` | 불편 화답 | 5 | -5/-3/0 | 응대품질 |
| `4.0_overlap` | 말겹침 | 5 | -5/-2/0 | 응대품질 |
| `5.0_no_response` | 무응답 | 5 | -5/-3/0 | 응대품질 |
| `6.1_profanity` | 욕설/금지어 | FAIL | Fail/Pass | 응대품질 |
| `7.1_interruption` | 말끊기 | 3 | -3/0 | 응대품질 |
| `7.3_speech_ending` | 상담어미 | 3 | -3/0 | 응대품질 |
| `7.7_promptness` | 신속성 | 5 | -5/-3/0 | 응대품질 |
| `8.2_personal_info` | 개인정보 확인 | 5 | -5/0 | 응대내용 |

### 4.2 각 NLP 룰 상세 명세

---

#### RULE 1.0: 인사 (`rules/greeting.py`)

```
[item_id] 1.0_greeting
[배점] 5점
[입력] preprocessed.opening_utterances, preprocessed.closing_utterances
[사전] 없음 (하드코딩 키워드)

[첫인사 판정]
  영역: call_start 이후 0~5초 내 agent 발화
  필수 키워드 3개: "안녕", "무신사", "서포터"
  판정:
    - 3개 모두 검출 → 첫인사 PASS
    - 1~2개 검출 → 첫인사 UNCLEAR (명료하지 않음)
    - 0개 검출 → 첫인사 FAIL

[끝인사 판정]
  영역: call_end 이전 10~20초 내 agent 발화
  필수 키워드: "궁금"
  판정:
    - 검출 → 끝인사 PASS
    - 미검출 → 끝인사 FAIL

[예외 조건]
  예외1) 첫인사 발화 시작 중 고객과 말겹침(overlap >= 0.15s) 발생 → 감점 없음
  예외2) 고객 마지막 발화 후 3초 이내 콜 종료 시 → 끝인사 미발화 감점 없음
  예외3) 끝인사 발화 시도 중 고객 단선 → 감점 없음

[채점]
  (첫인사 FAIL or 끝인사 FAIL) and 예외 미해당 → -5점
  (첫인사 UNCLEAR) and 예외 미해당 → -2점
  그 외 → 0점 (만점)
```

---

#### RULE 2.0: 화답인사 (`rules/reply_greeting.py`)

```
[item_id] 2.0_reply_greeting
[배점] 5점
[입력] preprocessed.turns (첫 4~6턴 내)
[사전] config/nlp_dictionaries.yaml → reply_greeting

[트리거 탐지]
  고객 첫 발화에서 인사 키워드 탐지:
    "안녕하세요", "수고하십니다", "여보세요"

[상담원 응답 분석]
  트리거 직후 상담원 첫 턴에서 화답 키워드 매칭:
  
  정상 화답 (0점): 아래 조합 중 하나 이상 검출
    "네" & "감사"
    "네" & "고맙"
    "감사"
    "고맙"
    "네" & "반갑"
    "반갑"
    "안녕"
    "네" & "안녕"

  미미한 화답 (-3점): 정상 화답 미검출 + 아래만 검출
    "네" (단독)
    "예" (단독)
    "네 말씀하세요" (단독)

  무시 (-5점): 화답 키워드 일체 미검출, 상담원이 본인 발화 시작

[적용 채널] call, chat (게시판 제외)
```

---

#### RULE 2.1: 불편 화답 (`rules/reply_greeting.py` 내 서브룰)

```
[item_id] 2.1_discomfort_reply
[배점] 5점
[입력] preprocessed.turns (첫인사 이후 고객 첫 발화)
[사전] config/nlp_dictionaries.yaml → discomfort_reply

[트리거 탐지]
  첫인사 이후 고객 발화에서 불편 키워드 탐지:
    "힘들어요", "안돼요", "안 돼요", "힘들어", "안되요"
  (의미: 전화 연결 지연 불편)

[트리거 미발생 시] 이 항목 평가 SKIP → 만점 처리

[상담원 응답 분석]
  트리거 직후 상담원 턴:
  
  정상 공감 (0점): "불편" 또는 "죄송" 검출
  미미한 화답 (-3점): "네"/"예"/"네 말씀하세요" 단독
  무시 (-5점): 공감 키워드 없이 본인 발화 시작

[적용 채널] call, chat, board
```

---

#### RULE 4.0: 말겹침 (`rules/overlap.py`)

```
[item_id] 4.0_overlap
[배점] 5점
[입력] preprocessed.overlaps
[사전] 없음

[겹침 탐지]
  조건: overlap.duration >= 0.15초
  대상: 상담원 발화 중 고객이 끼어든 경우만 (speaker_a=agent, speaker_b=customer)

[겹침 이후 분석]
  overlap 발생 후 상담원의 다음 행동을 분석:
  
  시나리오A: 겹침 → 상담원 발화 지속 (멈추지 않음)
    → "죄송" 텍스트 미검출 → -5점
  
  시나리오B: 겹침 → 상담원 멈춤 → "죄송" 미검출 → 상담원 또는 고객 발화 재개
    → -2점
  
  시나리오C: 겹침 → 상담원 멈춤 → "죄송" 검출 → 2초 이상 무음 → 상담원 발화 재개
    → 0점 (감점 없음)
  
  시나리오D: 겹침 → 상담원 멈춤 → "죄송" 검출 → 고객 발화 시작
    → 0점 (감점 없음)

[판정 기준]
  "멈춤" 판정: overlap 종료 후 상담원 발화 end_time과 다음 상담원 발화 start_time 사이 gap 존재
  "죄송" 검출: overlap 직후 상담원 첫 발화에서 "죄송" 텍스트 포함 여부
  "발화 지속" 판정: overlap 종료 후에도 상담원 현재 발화의 end_time이 계속됨

[다중 발생 시] 가장 심한 감점 1회만 적용

[적용 채널] call (chat, board 제외)
```

---

#### RULE 5.0: 무응답 (`rules/no_response.py`)

```
[item_id] 5.0_no_response
[배점] 5점
[입력] preprocessed.gaps, preprocessed.turns
[사전] config/nlp_dictionaries.yaml → no_response_notice, customer_prompts

[무응답 탐지]
  조건: gap.duration >= 15초
  대상: 고객 발화 종료 → 상담원 발화 시작 사이 gap

[양해 멘트 검출]
  사전 양해: gap 시작 직전 상담원 턴에서 "잠시" & "기다려" 검출
  중간 양해: gap 도중 상담원 발화에서 "양해" & "부탁" 검출
  사후 양해: gap 종료 직후 상담원 턴에서 "기다려" & "감사" 검출

[고객 발화 촉구 검출]
  gap 도중 또는 직후 고객 발화에서 아래 키워드 매칭:
    "여보세요", "말씀하세요", "계세요", "저기요", "듣고 계세요",
    "확인중이세요", "뭐하는거야", "책임자 바꾸세요",
    "어떻게 하실거에요", "상담 안하세요"

[채점]
  양해 멘트 0~1개 + 고객 발화 촉구 발생 → -5점
  양해 멘트 0~1개 + 고객 발화 촉구 미발생 → -3점
  OR 사전 양해 있으나 15초 초과 지속 + 사후 양해 누락 → -3점
  양해 멘트 3개(사전+중간+사후) 전부 확인 → 0점
  무응답 구간 자체가 없음 → 0점

[적용 채널] call, chat (게시판 제외)
```

---

#### RULE 6.1: 욕설/금지어 FAIL (`rules/profanity.py`)

```
[item_id] 6.1_profanity
[배점] FAIL (전 항목 0점)
[입력] preprocessed.agent_turns
[사전] config/nlp_dictionaries.yaml → profanity_dictionary

[검출 대상] 상담원 발화에서만 검출

[금지어 카테고리 6종]
  1. 기본 욕설: 씨발, 씨팔, 씨바, 씨뻘, 좆, 좆같, 존나, 개새끼, 개같은,
     개지랄, 병신, 븅신, 멍청이, 미친새끼, 꺼져, 닥쳐, 아가리
  2. 성적/신체 비하: 보지, 씹, 자지, 썅, 염병, 빡대가리
  3. 차별/비하: 틀딱, 흑형, 돼지, 빡빡이, 꼬라지
  4. 완곡/은어 욕설: 죽어라, 뒤져라, 미친놈, 또라이, 찐따, 그따위, 지랄
  5. 축약형: ㅅㅂ, ㅈ같, ㅂㅅ
  6. 변형 탐지: 자음+모음 분리, 띄어쓰기 변형 포함

[판정]
  1개라도 검출 → is_fail = true → 전 항목 0점 처리
  미검출 → PASS

[구현]
  정규식 패턴 매칭 + 변형어 사전 (초성 분리, 띄어쓰기 무시)
```

---

#### RULE 7.1: 말끊기 (`rules/interruption.py`)

```
[item_id] 7.1_interruption
[배점] 3점
[입력] preprocessed.overlaps, preprocessed.turns
[사전] 없음

[말끊기 탐지]
  조건1: 고객 발화 중 상담원 발화 시작 (overlap 발생)
  조건2: 고객 발화가 문장 완성 없이 중단됨
         (고객 발화 텍스트 끝이 '.', '?', '!' 등으로 끝나지 않음)
  조건3: 상담원이 이어서 발화 시작 후 5초간 고객 발화 없음

  세 조건 모두 충족 → 말끊기 발생

[채점]
  1회 이상 발생 → -3점
  미발생 → 0점

[적용 채널] call (chat, board 제외 - 10/21 수정 반영)
```

---

#### RULE 7.3: 상담어미 (`rules/speech_ending.py`)

```
[item_id] 7.3_speech_ending
[배점] 3점
[입력] preprocessed.agent_turns
[사전] 없음

[검출 대상] 상담원 발화의 마지막 어절

[정상 어미] "다", "나", "까", "요" 로 끝나는 발화
  예: "~합니다", "~하겠습니다", "~할까요", "~하세요", "~드릴게요"

[비정상 어미 탐지]
  상담원 발화 텍스트의 마지막 글자가 "다/나/까/요" 중 하나가 아닌 경우 카운트
  
  예외: 고객 말겹침으로 상담원 발화가 중단된 경우 → 카운트 제외
        (해당 발화 end_time 부근에 고객 overlap이 있으면 제외)

[채점]
  비정상 어미 3회 이상 → -3점
  3회 미만 → 0점

[적용 채널] call (chat, board 제외)
```

---

#### RULE 7.7: 신속성 (`rules/promptness.py`)

```
[item_id] 7.7_promptness
[배점] 5점
[입력] preprocessed.gaps (customer→agent 간 gap)
[사전] config/nlp_dictionaries.yaml → nonverbal_words (비언어 제외용)

[응답 시간 측정]
  고객 발화 end_time → 상담원 다음 발화 start_time 까지의 gap
  비언어 발화("어", "음", "아" 등)는 응답으로 인정하지 않음

[채점]
  gap >= 3초 발생 (상담원 준비 부족/침묵으로 불필요 대기) → -5점
  gap >= 1초 ~ 3초 미만 지연 응답 발생 → -3점
  전체 상담에서 gap < 1초 이내 즉각 답변 → 0점

[다중 발생 시] 가장 심한 감점 1회만 적용

[적용 채널] call, chat (게시판 제외)
```

---

#### RULE 8.2: 개인정보 확인 (`rules/personal_info.py`)

```
[item_id] 8.2_personal_info
[배점] 5점
[입력] preprocessed.agent_turns (전체)
[사전] 없음

[필수 확인 항목] 상담원 발화 전체에서 아래 키워드 검출
  1. "성함" 또는 "이름" 또는 "구매자명" 또는 "수령자명"
  2. "연락처" 또는 "전화번호" 또는 "핸드폰"

[채점]
  0개 확인 → -5점
  1개 확인 → -5점
  2개 모두 확인 → 0점

[참고] 시점 무관, 고객 응답 무관, 상담원 발화에서만 측정

[적용 채널] call, chat, board
```

---

### 4.3 NLP 키워드 사전 구조 (`config/nlp_dictionaries.yaml`)

```yaml
# 참조 1: 인사 화답
reply_greeting:
  positive:
    - pattern: "네&감사"
      type: "and"
    - pattern: "감사"
      type: "single"
    - pattern: "네&반갑"
      type: "and"
    - pattern: "반갑"
      type: "single"
    - pattern: "네&안녕"
      type: "and"
    - pattern: "안녕"
      type: "single"
  minimal:
    - "네"
    - "예"
    - "네 말씀하세요"
    - "네 알겠습니다"

# 참조 1: 불편 화답
discomfort_reply:
  triggers:
    - "힘들어요"
    - "안돼요"
    - "안 돼요"
    - "힘들어"
    - "안되요"
  positive:
    - "불편"
    - "죄송"

# 참조 4: 고객 발화 촉구
customer_prompts:
  - "말씀하세요"
  - "어떻게 하면 되죠"
  - "여보세요"
  - "계세요"
  - "저기요"
  - "듣고 계세요"
  - "확인중이세요"
  - "지금 확인중이세요"
  - "뭐하는거야"
  - "책임자 바꾸세요"
  - "어떻게 하실거에요"
  - "상담 안하세요"

# 참조 5: 금지어 사전
profanity_dictionary:
  basic:
    - "씨발"
    - "씨팔"
    - "씨바"
    - "씨뻘"
    - "시방새"
    - "좆"
    - "좆같"
    - "좆나"
    - "존나"
    - "개새끼"
    - "개같은"
    - "개지랄"
    - "병신"
    - "븅신"
    - "멍청이"
    - "미친새끼"
    - "꺼져"
    - "닥쳐"
    - "아가리"
    - "입 닥아"
  sexual:
    - "보지"
    - "씹"
    - "자지"
    - "썅"
    - "염병"
    - "빡대가리"
  discrimination:
    - "틀딱"
    - "흑형"
    - "돼지"
    - "빡빡이"
    - "꼬라지"
  euphemism:
    - "죽어라"
    - "뒤져라"
    - "미친놈"
    - "또라이"
    - "찐따"
    - "그따위"
    - "지랄"
  abbreviated:
    - "ㅅㅂ"
    - "ㅈ같"
    - "ㅂㅅ"

# 참조 7: 비언어 발화
nonverbal_words:
  - "어"
  - "음"
  - "아"
  - "에"
  - "어어"
  - "음음"
  - "흠"
  - "흐음"
  - "으음"
  - "어우"
  - "헉"
  - "헐"
  - "와"
  - "우와"
  - "어머"
  - "세상에"
  - "아이고"
  - "에구"
  - "아휴"
  - "어휴"
  - "에이"

# 무응답 양해 멘트
no_response_notice:
  pre:
    keywords: ["잠시", "기다려"]
    type: "and"
  mid:
    keywords: ["양해", "부탁"]
    type: "and"
  post:
    keywords: ["기다려", "감사"]
    type: "and"
```

---

## 5. LLM 엔진 상세 스펙

### 5.1 전체 LLM 항목 목록 (10개 항목)

| item_id | 항목 | 배점 | 프롬프트 상태 | 출력 포맷 |
|---------|------|------|-------------|-----------|
| `3.0_empathy` | 공감 | 5 | 기존 확보 | `{score, triggers, matched_empathy, flags, reason, confidence}` |
| `7.2_customer_oriented` | 고객향 상담 | 3 | 기존 확보 | `{score, ...}` 점수: +3/0/-3 |
| `7.4_professional_speech` | 전문적 화법 | 5 | 기존 확보 | `{score, counts, ...}` 비언어 2회↑ -1, 호응 3회↑ -3 |
| `7.5_proactiveness` | 적극성(회피) | 5 | 기존 확보 | `{score, ...}` 점수: 5/0/-3 |
| `7.6_convenience` | 편리(재질의) | 3 | **신규 작성** | `{score, evidence, reason, confidence}` |
| `8.1_privacy_notice` | 개인정보 취급 안내 | 5 | **신규 작성** | `{score, detected_keywords, reason, confidence}` |
| `9.0_accuracy` | 정확도 | 5 | **신규 작성** | `{score, evidence, reason, confidence}` |
| `10.1_problem_solving` | 문제 해결 | 5 | 기존 확보 | `{score, ...}` |
| `10.2_easy_explanation` | 쉬운 설명 | 5 | 기존 확보 | `{score, counts, evidence, reason, confidence}` |
| `10.3_active_response` | 적극적 응대 | 5 | 기존 확보 | `{score, penalties, positives, correctness, combo_flags, evidence, reason, confidence}` |

### 5.2 신규 프롬프트 명세

#### 7.6 편리(재질의) 프롬프트 — `convenience.txt`

```
[판정 로직]
- 고객이 이미 발화한 사실(이름, 연락처, 인입 사유)에 대해 상담원이 재질의하는지 탐지
- 고객 발화에서 이름/연락처/상담 목적이 언급된 후, 상담원이 동일 정보를 다시 물으면 감점
- 감점: -3점 (1회 이상 발생해도 동일)
- 정상: 0점

[출력]
{"score": 0 | -3, "re_queries": [...], "reason": "...", "confidence": 0.0-1.0}
```

#### 8.1 개인정보 취급 안내 프롬프트 — `privacy_notice.txt`

```
[판정 로직]
- 상담원이 개인정보 확인 전에 취급 안내 멘트를 발화했는지 확인
- 필수 키워드 5개: "개인정보", "보호", "정보", "추가", "확인"
- 5개 전체 확인 → 0점
- 3~4개 확인 → -4점
- 0~2개 확인 → -5점

[출력]
{"score": 0 | -4 | -5, "detected_keywords": [...], "missing_keywords": [...], "reason": "...", "confidence": 0.0-1.0}
```

#### 9.0 정확도 프롬프트 — `accuracy.txt`

```
[판정 로직]
- 상담원의 안내가 FAQ/업무 매뉴얼과 일치하는지 LLM으로 판단
- 오안내 후 상담 종료 → -5점 (정확도 전체 0점)
- 오안내 후 상담 중 수정 → -3점
- 정확한 상담 → 0점
- FAQ/매뉴얼 데이터를 컨텍스트로 함께 제공해야 함

[출력]
{"score": 0 | -3 | -5, "inaccuracies": [...], "corrections": [...], "reason": "...", "confidence": 0.0-1.0}
```

### 5.3 LLM 호출 구조

```python
# llm_caller.py 핵심 구조
class LLMCaller:
    """LLM API 호출 관리"""
    
    async def evaluate_items(self, stt_text: str, items: list[str]) -> dict:
        """여러 항목을 비동기 병렬 호출"""
        tasks = []
        for item_id in items:
            prompt = self.prompt_manager.build(item_id, stt_text)
            tasks.append(self._call_llm(item_id, prompt))
        results = await asyncio.gather(*tasks)
        return {item_id: result for item_id, result in results}
    
    async def _call_llm(self, item_id: str, prompt: str) -> dict:
        """단일 LLM API 호출 + JSON 파싱 + 재시도"""
        # 최대 3회 재시도, JSON 파싱 실패 시 재요청
        ...
```

### 5.4 프롬프트 빌드 구조

```python
# prompt_manager.py 핵심 구조
class PromptManager:
    """프롬프트 템플릿 관리"""
    
    def build(self, item_id: str, stt_text: str, context: dict = None) -> str:
        """item_id에 해당하는 프롬프트에 STT 텍스트를 삽입"""
        template = self._load_template(item_id)
        # {CALL_STT} 플레이스홀더를 실제 STT 텍스트로 치환
        prompt = template.replace("{CALL_STT}", stt_text)
        if context:
            # FAQ/매뉴얼 등 추가 컨텍스트 삽입
            prompt = prompt.replace("{CONTEXT}", json.dumps(context, ensure_ascii=False))
        return prompt
```

---

## 6. 수동 평가 항목 (3개)

| item_id | 항목 | 배점 | 판정 방법 |
|---------|------|------|-----------|
| `6.2_sigh` | 한숨/단선 | FAIL | 평가자가 음성 청취 후 판단 |
| `7.8_tone` | 어조 | 3 | 명령조 어미, 톤/속도 안정감, 청유형 사용 여부 |
| `8.3_excessive_privacy` | 과도한 개인정보 확인 | FAIL | FAQ 상품문의에서 불필요한 개인정보 확인 여부 |

수동 평가 항목은 `POST /api/v1/evaluate/manual` API를 통해 입력받으며,
자동 평가 결과에 합산하여 최종 점수를 산출합니다.

---

## 7. 점수 집계 로직 (`core/aggregator.py`)

```python
class Aggregator:
    """최종 점수 집계"""
    
    def aggregate(self, nlp_results: dict, llm_results: dict,
                  manual_results: dict = None) -> EvaluationResult:
        
        # Step 1: FAIL 체크 (최우선)
        fail_flags = []
        
        # NLP FAIL: 욕설
        if nlp_results.get("6.1_profanity", {}).get("is_fail"):
            fail_flags.append(FailFlag(
                fail_type="profanity",
                evidence=nlp_results["6.1_profanity"]["evidence"],
                detected_by="nlp"
            ))
        
        # Manual FAIL: 한숨, 과도한 개인정보
        if manual_results:
            for item in manual_results.items:
                if item.is_fail:
                    fail_flags.append(FailFlag(
                        fail_type=item.item_id,
                        evidence=item.comment or "",
                        detected_by="manual"
                    ))
        
        if fail_flags:
            return self._build_fail_result(fail_flags)
        
        # Step 2: 항목별 점수 합산
        all_items = []
        
        # NLP 항목 점수 수집
        for item_id, result in nlp_results.items():
            all_items.append(self._to_item_score(item_id, result, "nlp"))
        
        # LLM 항목 점수 수집
        for item_id, result in llm_results.items():
            all_items.append(self._to_item_score(item_id, result, "llm"))
        
        # Manual 항목 점수 수집
        if manual_results:
            for item in manual_results.items:
                all_items.append(self._to_item_score(item.item_id, item, "manual"))
        
        # Step 3: 카테고리별 합산
        quality = sum(i.final_score for i in all_items if i.category == "응대품질")
        content = sum(i.final_score for i in all_items if i.category == "응대내용")
        service = sum(i.final_score for i in all_items if i.category == "서비스")
        
        total = quality + content + service
        
        return EvaluationResult(
            quality_score=quality,
            content_score=content,
            service_score=service,
            total_score=min(total, 100.0),
            item_scores=all_items,
            ...
        )
```

---

## 8. 배점 설정 (`config/scoring_config.yaml`)

```yaml
version: "2025-10-24"
total_score: 100

categories:
  응대품질:
    max_score: 60
    items:
      - id: "1.0_greeting"
        name: "인사"
        max_score: 5
        method: "nlp"
        deductions: [-5, -2, 0]
      - id: "2.0_reply_greeting"
        name: "화답인사"
        max_score: 5
        method: "nlp"
        deductions: [-5, -3, 0]
        channels: ["call", "chat"]
      - id: "2.1_discomfort_reply"
        name: "불편 화답"
        max_score: 5
        method: "nlp"
        deductions: [-5, -3, 0]
        conditional: true  # 트리거 발생 시에만 평가
      - id: "3.0_empathy"
        name: "공감"
        max_score: 5
        method: "llm"
        deductions: [-5, -3, 0]
      - id: "4.0_overlap"
        name: "말겹침"
        max_score: 5
        method: "nlp"
        deductions: [-5, -2, 0]
        channels: ["call"]
      - id: "5.0_no_response"
        name: "무응답"
        max_score: 5
        method: "nlp"
        deductions: [-5, -3, 0]
        channels: ["call", "chat"]
      - id: "6.1_profanity"
        name: "욕설/금지어"
        max_score: 0
        method: "nlp"
        is_fail_item: true
      - id: "6.2_sigh"
        name: "한숨/단선"
        max_score: 0
        method: "manual"
        is_fail_item: true
      - id: "7.1_interruption"
        name: "말끊기"
        max_score: 3
        method: "nlp"
        deductions: [-3, 0]
        channels: ["call"]
      - id: "7.2_customer_oriented"
        name: "고객향 상담"
        max_score: 3
        method: "llm"
        deductions: [-3, 0]
      - id: "7.3_speech_ending"
        name: "상담어미"
        max_score: 3
        method: "nlp"
        deductions: [-3, 0]
        channels: ["call"]
      - id: "7.4_professional_speech"
        name: "전문적 화법"
        max_score: 5
        method: "llm"
        deductions: [-3, -1, 0]
      - id: "7.5_proactiveness"
        name: "적극성(회피)"
        max_score: 5
        method: "llm"
        deductions: [-3, 0]
      - id: "7.6_convenience"
        name: "편리(재질의)"
        max_score: 3
        method: "llm"
        deductions: [-3, 0]
      - id: "7.7_promptness"
        name: "신속성"
        max_score: 5
        method: "nlp"
        deductions: [-5, -3, 0]
        channels: ["call", "chat"]
      - id: "7.8_tone"
        name: "어조"
        max_score: 3
        method: "manual"
        deductions: [-3, 0]
        channels: ["call"]

  응대내용:
    max_score: 25
    items:
      - id: "8.1_privacy_notice"
        name: "개인정보 취급 안내"
        max_score: 5
        method: "llm"
        deductions: [-5, -4, 0]
      - id: "8.2_personal_info"
        name: "개인정보 확인"
        max_score: 5
        method: "nlp"
        deductions: [-5, 0]
      - id: "8.3_excessive_privacy"
        name: "과도한 개인정보 확인"
        max_score: 0
        method: "manual"
        is_fail_item: true
      - id: "9.0_accuracy"
        name: "정확도"
        max_score: 5
        method: "llm"
        deductions: [-5, -3, 0]
      - id: "10.1_problem_solving"
        name: "문제 해결"
        max_score: 5
        method: "llm"
        deductions: [-5, -2, 0]
      - id: "10.2_easy_explanation"
        name: "쉬운 설명"
        max_score: 5
        method: "llm"
        deductions: [-5, -2, 0]
      - id: "10.3_active_response"
        name: "적극적 응대"
        max_score: 5
        method: "llm"
        deductions: [-4, -2, 0]

  서비스:
    max_score: 15
    note: "기간계 데이터 연동 필요. 1차 버전에서는 수동 입력 또는 SKIP 처리"
    items:
      - id: "11.1_cancel_fee"
        name: "취소 환불 수수료"
        max_score: 3
        method: "nlp"
        deductions: [-3, 0]
        requires_external: true
      - id: "11.2_cancel_amount"
        name: "취소 금액 안내"
        max_score: 5
        method: "llm"
        deductions: [-5, 0]
        requires_external: true
      - id: "11.3_product_info"
        name: "상품 정보"
        max_score: 2
        method: "nlp"
        deductions: [-2, 0]
        requires_external: true
      - id: "11.4_cancel_timing"
        name: "취소 가능 시점"
        max_score: 5
        method: "llm"
        deductions: [-5, 0]
        requires_external: true
```

---

## 9. 파이프라인 실행 흐름

```mermaid
sequenceDiagram
    participant Client as 프론트엔드
    participant API as FastAPI
    participant Pre as Preprocessor
    participant Fail as FailDetector
    participant NLP as NLP Engine
    participant LLM as LLM Engine
    participant Agg as Aggregator

    Client->>API: POST /api/v1/evaluate (STT JSON)
    API->>Pre: 전처리 요청
    Pre-->>API: PreprocessedData

    API->>Fail: FAIL 우선 검사 (욕설)
    alt FAIL 발생
        Fail-->>API: is_fail=true
        API-->>Client: 전 항목 0점 결과
    else PASS
        par 병렬 실행
            API->>NLP: NLP 평가 (9항목)
            API->>LLM: LLM 평가 (10항목, 비동기 병렬)
        end
        NLP-->>API: NLP 결과
        LLM-->>API: LLM 결과
        API->>Agg: 점수 집계 (수동 평가 제외)
        Agg-->>API: EvaluationResult (pending_manual 포함)
        API-->>Client: 자동 평가 결과 + 수동 대기 항목
    end

    Note over Client: 수동 평가 진행
    Client->>API: POST /api/v1/evaluate/manual
    API->>Agg: 수동 점수 합산
    Agg-->>API: 최종 EvaluationResult
    API-->>Client: 최종 평가 결과 (100점)
```

---

## 10. 기술 스택

| 구분 | 기술 | 이유 |
|------|------|------|
| 언어 | Python 3.11+ | LLM 생태계 최적, async 지원 |
| 웹 프레임워크 | FastAPI | 비동기 지원, 자동 API 문서, Pydantic 통합 |
| 스키마 검증 | Pydantic v2 | 입출력 스키마 검증 + 직렬화 |
| LLM 호출 | openai (또는 litellm) | GPT-4o 등 LLM API 호출 |
| 비동기 | asyncio + httpx | LLM 병렬 호출 |
| 설정 관리 | PyYAML | YAML 기반 설정 파일 |
| 테스트 | pytest + pytest-asyncio | 비동기 테스트 지원 |
| 환경변수 | python-dotenv | .env 파일 로딩 |

---

## 11. 구현 순서

### Phase 1: 뼈대 구축
1. 프로젝트 구조 생성 + requirements.txt
2. Pydantic 스키마 전체 작성 (입력/출력)
3. FastAPI 앱 뼈대 + API 라우트 스텁
4. config 파일 (scoring_config.yaml, nlp_dictionaries.yaml) 작성
5. 전처리 모듈 (preprocessor.py) 구현

### Phase 2: NLP 엔진
6. KeywordMatcher, TimingAnalyzer 공통 모듈
7. FailDetector (욕설 FAIL - 최우선)
8. 9개 NLP 룰 순차 구현
9. NLP 엔진 메인 (rules 통합 실행)

### Phase 3: LLM 엔진
10. 프롬프트 파일 10개 배치 (기존 7개 + 신규 3개)
11. PromptManager + LLMCaller 구현
12. ResponseParser (JSON 파싱 + 스키마 검증)
13. LLM 엔진 메인 (병렬 호출 오케스트레이션)

### Phase 4: 집계 + 통합
14. Aggregator (FAIL 체크 + 합산 + 리포트 생성)
15. API 라우트 연동 (자동 평가 + 수동 평가)
16. 테스트 케이스 작성
17. 통합 테스트

---

## 12. 배점 요약 (최종 확인)

### 자동 NLP (44점)
| 항목 | 배점 |
|------|------|
| 인사 | 5 |
| 화답인사 | 5 |
| 불편 화답 | 5 |
| 말겹침 | 5 |
| 무응답 | 5 |
| 욕설 | FAIL |
| 말끊기 | 3 |
| 상담어미 | 3 |
| 신속성 | 5 |
| 개인정보 확인 | 5 |
| **소계** | **41 + FAIL** |

### 자동 LLM (50점)
| 항목 | 배점 |
|------|------|
| 공감 | 5 |
| 고객향 상담 | 3 |
| 전문적 화법 | 5 |
| 적극성(회피) | 5 |
| 편리(재질의) | 3 |
| 개인정보 취급 안내 | 5 |
| 정확도 | 5 |
| 문제 해결 | 5 |
| 쉬운 설명 | 5 |
| 적극적 응대 | 5 |
| **소계** | **46** |

### 수동 평가 (6점 + FAIL)
| 항목 | 배점 |
|------|------|
| 한숨/단선 | FAIL |
| 어조 | 3 |
| 과도한 개인정보 | FAIL |
| **소계** | **3 + 2xFAIL** |

### 서비스 (15점) — 기간계 연동 필요
| 항목 | 배점 |
|------|------|
| 취소 환불 수수료 | 3 |
| 취소 금액 안내 | 5 |
| 상품 정보 | 2 |
| 취소 가능 시점 | 5 |
| **소계** | **15** |

> **총합: 41(NLP) + 46(LLM) + 3(수동) + 15(서비스) = 105점**
> 
> 실제 적용 시 채널별/조건별로 항목이 SKIP되므로 100점 기준으로 정규화하거나,
> 불편 화답(5점)이 조건부(트리거 미발생 시 SKIP)인 점을 감안하면 100점에 맞춰집니다.
> scoring_config.yaml에서 채널별 활성 항목을 관리합니다.

---

## 13. 프론트엔드 관리 항목 분석 (Admin Config API)

> 평가 기준안 문서의 변경 이력(10/21, 10/24 수정)과 기준 섹션("서비스 내용이 변경될 경우, QA 평가 기준 역시
> 변경된 서비스 정책에 맞추어 조정한다")을 보면, 이 시스템은 **운영 중 지속적으로 설정이 변경**됩니다.
> 코드 배포 없이 프론트에서 관리 가능해야 하는 항목을 9개 카테고리로 분류합니다.

### 13.1 카테고리 총괄

| # | 카테고리 | 변경 빈도 | 관리 주체 | 저장 형태 |
|---|----------|----------|-----------|-----------|
| 1 | 키워드 사전 관리 | 월 1~2회 | QA 관리자 | DB (CRUD) |
| 2 | 임계값/타이밍 설정 | 분기 1회 | QA 관리자 | DB → YAML 동기화 |
| 3 | 인사 스크립트 관리 | 서비스 변경 시 | 운영팀 | DB (서비스별) |
| 4 | 배점/감점 관리 | 분기 1회 | QA 관리자 | DB → YAML 동기화 |
| 5 | 채널별 활성 항목 | 서비스 변경 시 | QA 관리자 | DB |
| 6 | 서비스 프로필 관리 | 신규 서비스 추가 시 | 운영팀 | DB |
| 7 | LLM 프롬프트 관리 | 튜닝 시 수시 | 개발/QA팀 | 파일 + DB 버전관리 |
| 8 | FAQ/매뉴얼 관리 | 수시 | 운영팀 | DB/파일 스토리지 |
| 9 | 예외 규정 관리 | 수시 | QA 관리자 | DB |

---

### 13.2 카테고리 1: 키워드 사전 관리 (Dictionary Management)

평가기준안의 참조 1~11에 해당하는 키워드 목록. 신조어, 변형어, 업무 변경 등으로 **지속적 업데이트 필요**.

| 사전 ID | 사전명 | 현재 항목 수 | 변경 근거 | 관리 필요성 |
|---------|--------|------------|-----------|------------|
| `dict_reply_greeting` | 인사 화답 사전 (참조1) | 8개 패턴 | 화답 표현 추가/제거 | 중 |
| `dict_discomfort_reply` | 불편 화답 사전 (참조1) | 5개 트리거 + 2개 응답 | 불편 표현 패턴 추가 | 중 |
| `dict_minimal_response` | 미미한 발화 사전 (참조2) | 3개 | 미미한 응답 패턴 추가 | 중 |
| `dict_empathy` | 공감 표현 사전 (참조3) | 부정 5개 + 긍정 3개 + 호응 5개 | 공감 표현 패턴 확장 | 중 |
| `dict_customer_prompt` | 고객 발화촉구 사전 (참조4) | 12개 | 고객 불만 표현 추가 | 높음 |
| `dict_profanity` | 금지어 사전 (참조5) | 6카테고리 ~40개 | **신조어/변형어 지속 추가** | **매우 높음** |
| `dict_disrespect` | 무시/무관심 사전 (참조6) | 무시 30개 + 무관심 2개 | 부적절 표현 추가 | 높음 |
| `dict_nonverbal` | 비언어 발화 사전 (참조7) | 21개 | 비언어 표현 추가 | 낮음 |
| `dict_clarification` | 재질의 사전 (참조8,9) | 패턴 4개 + 예문 11개 | 재질의 표현 추가 | 중 |
| `dict_internal_jargon` | 내부용어 사전 (참조10) | 11개 | **조직/서비스 변경 시 필수 업데이트** | **매우 높음** |
| `dict_customer_request` | 고객 요청 사전 (참조11) | 4개 | 고객 요청 패턴 추가 | 중 |

#### 사전 관리 API 설계

```
GET    /api/v1/admin/dictionaries                    # 사전 목록 조회
GET    /api/v1/admin/dictionaries/{dict_id}          # 특정 사전 조회
PUT    /api/v1/admin/dictionaries/{dict_id}          # 사전 전체 업데이트
POST   /api/v1/admin/dictionaries/{dict_id}/entries  # 항목 추가
DELETE /api/v1/admin/dictionaries/{dict_id}/entries/{entry_id}  # 항목 삭제
GET    /api/v1/admin/dictionaries/{dict_id}/history   # 변경 이력
```

#### 사전 항목 스키마

```python
class DictionaryEntry(BaseModel):
    entry_id: str
    dict_id: str                      # "dict_profanity", "dict_internal_jargon" 등
    category: Optional[str] = None    # 금지어의 경우 "basic", "sexual" 등 하위 카테고리
    keyword: str                      # 키워드 텍스트
    match_type: str = "contains"      # "exact" | "contains" | "regex" | "and_combination"
    sub_keywords: Optional[List[str]] = None  # AND 조합 시 서브 키워드 ("네" & "감사")
    is_active: bool = True
    created_at: str
    updated_at: str
    created_by: str                   # 등록자 ID
```

---

### 13.3 카테고리 2: 임계값/타이밍 설정 (Threshold Management)

문서에서 명시한 시간 기준값. 특히 말겹침 시간은 **"조정할 수 있게끔 되어 있음"** 이라고 명시되어 있음.

| threshold_id | 항목 | 현재 값 | 단위 | 관련 룰 | 조정 가능 근거 |
|-------------|------|---------|------|---------|---------------|
| `th_opening_window` | 첫인사 판정 구간 | 5 | 초 | 1.0 인사 | "콜 인입 후 5초 내" |
| `th_closing_window` | 끝인사 판정 구간 | 20 | 초 | 1.0 인사 | "종료 전 10-20초" |
| `th_closing_window_min` | 끝인사 최소 구간 | 10 | 초 | 1.0 인사 | "종료 전 10-20초" |
| `th_disconnect_gap` | 고객 단선 판정 | 3 | 초 | 1.0 인사 예외 | "마지막 발화 후 3s" |
| `th_overlap_min` | 말겹침 최소 시간 | 0.15 | 초 | 4.0 말겹침 | **문서에 "조정 가능" 명시** |
| `th_overlap_pause` | 말겹침 후 무음 | 2 | 초 | 4.0 말겹침 | "무음 2s" |
| `th_no_response` | 무응답 판정 시간 | 15 | 초 | 5.0 무응답 | "대기시간 15s" |
| `th_promptness_immediate` | 즉각 응답 기준 | 1 | 초 | 7.7 신속성 | "1초 이내" |
| `th_promptness_delayed` | 지연 응답 기준 | 3 | 초 | 7.7 신속성 | "3초 이상" |
| `th_interruption_silence` | 말끊기 후 고객 무발화 | 5 | 초 | 7.1 말끊기 | "5초간 고객 발화 없음" |
| `th_speech_ending_count` | 상담어미 위반 횟수 | 3 | 회 | 7.3 상담어미 | "3회 이상 발화 시" |
| `th_nonverbal_count` | 비언어 감점 횟수 | 2 | 회 | 7.4 전문적 화법 | "2회 이상" |
| `th_formal_response_count` | 형식적 호응 감점 횟수 | 3 | 회 | 7.4 전문적 화법 | "3회 이상" |

#### 임계값 관리 API

```
GET    /api/v1/admin/thresholds                      # 전체 임계값 조회
PUT    /api/v1/admin/thresholds/{threshold_id}       # 개별 임계값 수정
PUT    /api/v1/admin/thresholds/bulk                  # 일괄 수정
GET    /api/v1/admin/thresholds/history               # 변경 이력
```

#### 임계값 스키마

```python
class ThresholdSetting(BaseModel):
    threshold_id: str
    name: str
    value: float
    unit: str                      # "seconds" | "count"
    min_value: float               # 허용 최소값
    max_value: float               # 허용 최대값
    related_rule: str              # 관련 룰 item_id
    description: str
    updated_at: str
    updated_by: str
```

---

### 13.4 카테고리 3: 인사 스크립트 관리 (Script Management)

서비스/브랜드별로 **인사 스크립트가 완전히 다름**. 현재 무신사 기준이지만, 인터파크 NOL, 기타 커머스 확장 시 필수.

| script_id | 항목 | 현재 무신사 기준 | 필수 키워드 | 변경 시나리오 |
|-----------|------|-----------------|------------|--------------|
| `script_opening` | 첫인사 | "안녕하세요. 패션을 사랑하는 무신사 서포터 OOO 입니다. 무엇을 도와드릴까요" | 안녕, 무신사, 서포터 | 브랜드 문구 변경, 서비스명 변경 |
| `script_closing` | 끝인사 | "혹시 더 궁금하신 사항은 없으실까요? 저는 패션을 사랑하는 무신사 서포터 OOO이었습니다" | 궁금 | 브랜드 문구 변경 |
| `script_privacy` | 개인정보 취급 안내 | "고객님의 소중한 개인정보 보호를 위해 몇가지 정보 추가 확인 후 안내 도와드리겠습니다" | 개인정보, 보호, 정보, 추가, 확인 | 약관 변경 시 |
| `script_personal_info` | 개인정보 확인 | "연락주신 분의 성함과 연락처 말씀 부탁드립니다" | 성함, 연락처 | 확인 항목 변경 시 |

#### 스크립트 관리 API

```
GET    /api/v1/admin/scripts                          # 전체 스크립트 조회
GET    /api/v1/admin/scripts/{service_id}             # 서비스별 스크립트
PUT    /api/v1/admin/scripts/{service_id}/{script_id} # 스크립트 수정
```

#### 스크립트 스키마

```python
class ScriptTemplate(BaseModel):
    script_id: str
    service_id: str                   # "musinsa", "interpark_nol" 등
    name: str
    full_text: str                    # 전체 스크립트 문장
    required_keywords: List[str]      # NLP 매칭에 사용할 필수 키워드
    keyword_match_type: str = "all"   # "all" (전부) | "any" (하나라도)
    is_active: bool = True
    updated_at: str
    updated_by: str
```

---

### 13.5 카테고리 4: 배점/감점 관리 (Scoring Management)

10/24 수정에서 실제로 배점 변경이 6건 발생. 분기마다 배점 조정이 이루어질 수 있음.

| 변경 유형 | 10/21 사례 | 10/24 사례 | 프론트 기능 |
|-----------|-----------|-----------|------------|
| 배점 변경 | - | 말끊기 +1, 고객향 +1, 전문적 화법 +1, 적극성 +1, 편리 +1, 어조 -5 | 항목별 배점 슬라이더/입력 |
| 항목 제거 | 취소환불수수료, 취소금액안내, 취소가능시점, 상품정보 제거 | - | 항목 활성/비활성 토글 |
| 평가방법 변경 | 말끊기 NLP→LLM, 상담어미 LLM→NLP | - | 평가방법 드롭다운 |
| FAIL 기준 변경 | 단선 기준 추가 | - | FAIL 항목 관리 |

#### 배점 관리 API

```
GET    /api/v1/admin/scoring                          # 전체 배점 설정 조회
PUT    /api/v1/admin/scoring/{item_id}                # 항목별 배점 수정
PUT    /api/v1/admin/scoring/{item_id}/deductions     # 감점 단계 수정
PATCH  /api/v1/admin/scoring/{item_id}/toggle         # 항목 활성/비활성
GET    /api/v1/admin/scoring/history                   # 변경 이력
POST   /api/v1/admin/scoring/snapshot                  # 현재 설정 스냅샷 저장
```

#### 배점 항목 스키마

```python
class ScoringItemConfig(BaseModel):
    item_id: str
    name: str
    category: str                        # "응대품질" | "응대내용" | "서비스"
    max_score: float
    deduction_levels: List[float]        # [-5, -3, 0] 등
    eval_method: str                     # "nlp" | "llm" | "manual"
    is_fail_item: bool = False
    is_active: bool = True
    is_conditional: bool = False         # 조건부 평가 여부
    active_channels: List[str] = ["call", "chat", "board"]
    requires_external: bool = False      # 외부 데이터 필요 여부
    version: str                         # 설정 버전
    updated_at: str
    updated_by: str
```

---

### 13.6 카테고리 5: 채널별 활성 항목 관리

현재 콜(21항목), 챗(17항목), 게시판(12항목)으로 채널별 적용 범위가 다름.

| 항목 | 콜 | 챗 | 게시판 |
|------|:--:|:--:|:------:|
| 인사 | O | O | O |
| 화답인사 | O | O | X |
| 불편 화답 | O | O | O |
| 공감 | O | O | O |
| 말겹침 | O | X | X |
| 무응답 | O | O | X |
| FAIL-욕설 | O | O | O |
| 말끊기 | O | O | X |
| 고객향 상담 | O | O | O |
| 상담어미 | O | O | X |
| 전문적 화법 | O | X | X |
| 적극성 | O | O | O |
| 편리 | O | X | X |
| 신속성 | O | O | X |
| 어조 | O | X | X |
| 개인정보 확인 | O | O | O |
| 정확도 | O | O | O |
| 해결력 | O | O | O |
| 쉬운 설명 | O | O | O |
| 적극적 응대 | O | O | O |

프론트에서 **채널 x 항목 매트릭스를 토글**로 관리할 수 있어야 함.

#### 채널 관리 API

```
GET    /api/v1/admin/channels                          # 채널 목록 + 활성 항목
PUT    /api/v1/admin/channels/{channel}/items           # 채널별 활성 항목 일괄 설정
```

---

### 13.7 카테고리 6: 서비스 프로필 관리 (Service Profile)

문서 기준: "적용 서비스: 現 인터파크 NOL 및 기타 커머스 O2O 서비스, 後 커머스 서비스"
→ **다중 서비스 지원이 이미 예정**되어 있음.

```python
class ServiceProfile(BaseModel):
    service_id: str                    # "musinsa", "interpark_nol"
    service_name: str                  # "무신사", "인터파크 NOL"
    is_active: bool = True
    
    # 서비스별 오버라이드 설정
    scripts: Dict[str, ScriptTemplate]           # 인사 스크립트
    scoring_overrides: Dict[str, float]          # 배점 오버라이드 (없으면 기본값)
    dictionary_overrides: Dict[str, List[str]]   # 사전 오버라이드 (내부용어 등)
    threshold_overrides: Dict[str, float]        # 임계값 오버라이드
    channel_config: Dict[str, List[str]]         # 채널별 활성 항목
    
    created_at: str
    updated_at: str
```

#### 서비스 프로필 API

```
GET    /api/v1/admin/services                          # 서비스 목록
POST   /api/v1/admin/services                          # 서비스 추가
GET    /api/v1/admin/services/{service_id}             # 서비스 상세
PUT    /api/v1/admin/services/{service_id}             # 서비스 수정
POST   /api/v1/admin/services/{service_id}/clone       # 서비스 복제 (새 서비스 빠른 생성)
```

> **STT 입력 스키마에 `service_id` 필드 추가 필요**
> ```python
> class STTInput(BaseModel):
>     call_id: str
>     service_id: str = "musinsa"      # [advice from AI] 서비스 프로필 연동
>     channel: ChannelType = ChannelType.CALL
>     ...
> ```

---

### 13.8 카테고리 7: LLM 프롬프트 관리 (Prompt Version Management)

LLM 프롬프트는 **튜닝과 개선이 반복**되므로 버전 관리가 필수.

```python
class PromptVersion(BaseModel):
    prompt_id: str                     # "empathy", "customer_oriented" 등
    version: int                       # 버전 번호 (자동 증가)
    item_id: str                       # 관련 평가 항목
    content: str                       # 프롬프트 전문
    is_active: bool = True             # 현재 활성 버전
    test_results: Optional[dict]       # A/B 테스트 결과 메타
    created_at: str
    created_by: str
    changelog: str                     # 변경 사유
```

#### 프롬프트 관리 API

```
GET    /api/v1/admin/prompts                           # 프롬프트 목록
GET    /api/v1/admin/prompts/{prompt_id}               # 현재 활성 프롬프트
GET    /api/v1/admin/prompts/{prompt_id}/versions      # 버전 이력
POST   /api/v1/admin/prompts/{prompt_id}/versions      # 새 버전 등록
PUT    /api/v1/admin/prompts/{prompt_id}/activate/{version}  # 활성 버전 전환
POST   /api/v1/admin/prompts/{prompt_id}/test          # 테스트 실행 (샘플 STT로)
```

---

### 13.9 카테고리 8: FAQ/매뉴얼 관리 (Knowledge Base)

정확도(9.0) 평가에서 "업무 매뉴얼대로 상담이 진행되었는가, FAQ 대로 상담이 진행되었는가" 판정 필요.
→ LLM에 **컨텍스트로 FAQ/매뉴얼 데이터를 제공**해야 정확도 평가가 가능.

```python
class FAQEntry(BaseModel):
    faq_id: str
    service_id: str
    category: str                      # "취소", "환불", "교환", "배송", "상품문의" 등
    question: str
    answer: str
    keywords: List[str]                # 트리거 키워드
    is_active: bool = True
    updated_at: str

class ManualEntry(BaseModel):
    manual_id: str
    service_id: str
    title: str
    content: str                       # 매뉴얼 본문 (마크다운)
    category: str
    is_active: bool = True
    updated_at: str
```

#### FAQ/매뉴얼 관리 API

```
GET    /api/v1/admin/faq                               # FAQ 목록
POST   /api/v1/admin/faq                               # FAQ 추가
PUT    /api/v1/admin/faq/{faq_id}                      # FAQ 수정
DELETE /api/v1/admin/faq/{faq_id}                      # FAQ 삭제
POST   /api/v1/admin/faq/import                        # FAQ 일괄 임포트 (CSV/Excel)
GET    /api/v1/admin/manuals                            # 매뉴얼 목록
POST   /api/v1/admin/manuals                            # 매뉴얼 추가
PUT    /api/v1/admin/manuals/{manual_id}                # 매뉴얼 수정
```

---

### 13.10 카테고리 9: 예외 규정 관리 (Exception Rules)

문서 기준5)에 명시된 예외 규정. 특정 상담 건을 평가에서 제외하는 조건.

```python
class ExceptionRule(BaseModel):
    rule_id: str
    name: str
    description: str
    condition_type: str                # "system_error" | "emergency" | "special_policy" | "custom"
    is_auto_detect: bool = False       # 자동 감지 가능 여부
    detection_keywords: Optional[List[str]] = None  # 자동 감지 시 키워드
    is_active: bool = True
    affected_items: List[str] = ["all"]  # 제외되는 항목 ("all" = 전체 제외)
```

#### 예외 규정 API

```
GET    /api/v1/admin/exceptions                        # 예외 규정 목록
POST   /api/v1/admin/exceptions                        # 예외 규정 추가
PUT    /api/v1/admin/exceptions/{rule_id}              # 예외 규정 수정
POST   /api/v1/evaluate/{call_id}/exception            # 특정 콜에 예외 적용
```

---

### 13.11 프론트엔드 Admin 페이지 구성 (참고)

위 9개 카테고리를 기반으로 프론트엔드 Admin 대시보드 구성:

```
/admin
├── /dashboard              # 총괄 현황 (활성 서비스, 최근 변경 이력)
├── /services               # 서비스 프로필 관리 (카테고리 6)
│   └── /{service_id}       # 서비스별 상세 설정
├── /dictionaries           # 키워드 사전 관리 (카테고리 1)
│   └── /{dict_id}          # 사전별 항목 CRUD
├── /thresholds             # 임계값 관리 (카테고리 2)
├── /scripts                # 인사 스크립트 관리 (카테고리 3)
├── /scoring                # 배점/감점 관리 (카테고리 4)
│   └── /channels           # 채널별 활성 항목 (카테고리 5)
├── /prompts                # LLM 프롬프트 관리 (카테고리 7)
│   └── /{prompt_id}        # 프롬프트 버전 관리
├── /knowledge              # FAQ/매뉴얼 관리 (카테고리 8)
│   ├── /faq                # FAQ CRUD
│   └── /manuals            # 매뉴얼 CRUD
└── /exceptions             # 예외 규정 관리 (카테고리 9)
```

---

### 13.12 프로젝트 구조 업데이트

Admin Config 기능 추가에 따른 파일 추가:

```
app/
├── schemas/
│   ├── admin.py              # Admin 관련 스키마 (사전, 임계값, 스크립트, 배점, 프롬프트, FAQ 등)
│   └── ...
├── api/
│   ├── routes.py             # 평가 API
│   └── admin_routes.py       # Admin Config API (신규)
├── core/
│   ├── config_loader.py      # YAML 로딩 → DB 로딩으로 확장
│   └── ...
└── storage/                  # 데이터 저장 계층 (신규)
    ├── __init__.py
    ├── base.py               # 추상 저장소 인터페이스
    ├── json_storage.py       # 1차: JSON 파일 기반 저장 (DB 없이 MVP)
    └── db_storage.py         # 2차: DB 기반 저장 (PostgreSQL 등)
```

> **MVP 전략**: 1차 개발에서는 `json_storage.py`로 JSON 파일에 저장하고,
> 프론트 연동 시 DB 마이그레이션. 인터페이스(`base.py`)를 동일하게 가져가므로
> 교체 비용 최소화.

---

### 13.13 STT 입력 스키마 수정사항

서비스 프로필 연동을 위해 STT 입력에 `service_id` 추가:

```python
class STTInput(BaseModel):
    call_id: str
    service_id: str = "musinsa"        # [advice from AI] 서비스별 설정 로드에 사용
    channel: ChannelType = ChannelType.CALL
    call_start_epoch: float
    call_end_epoch: float
    agent_name: Optional[str] = None
    utterances: List[Utterance]
    external_data: Optional[dict] = None  # [advice from AI] 기간계 데이터 (서비스 영역용)
```
