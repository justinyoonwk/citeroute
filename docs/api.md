# LLM API 확인 기록 (2026-11-29, Phase 0)

- 모든 호출은 `src/citeroute/llm.py`를 거칩니다.
- 비밀값은 `.env`에서 읽습니다. 이 파일은 gitignore 대상이며, 비밀값은 로그에 남기지 않습니다.

## Letsur gateway (기본)

| 항목 | 결과 |
|---|---|
| endpoint | `LETSUR_GATEWAY_URL` (`/v1/responses`로 끝나는 Cloudflare AI Gateway URL) |
| 인증 | `Authorization: Bearer $AI_GATEWAY_TOKEN`이 동작합니다. `cf-aig-authorization: Bearer ...`도 동작합니다(둘 다 HTTP 200 확인). client는 `Authorization`을 씁니다. `LETSUR_API_KEY`는 비어 있으며 쓰지 않습니다. |
| 요청 형식 | OpenAI Responses API: `{"model", "input", "instructions"(system), "max_output_tokens", "temperature", "reasoning": {"effort"}}` |
| 응답 형식 | `output[]` 중 `type: "message"` 항목의 `content[]`에 있는 `type: "output_text"`. reasoning 모델은 reasoning 항목도 돌려주는데, client는 이를 건너뜁니다. |
| 토큰 사용량 | `usage.input_tokens`, `usage.output_tokens`, `usage.output_tokens_details.reasoning_tokens`로 옵니다. reasoning 토큰은 `output_tokens`에 포함됩니다. 다만 claude-*-5-5 계열은 thinking을 하고도 reasoning_tokens를 0으로 보고했습니다(IMPLEMENTATION.md 3장). |
| 모델 목록 | `GET <base>/v1/models`가 145개 모델을 반환합니다(`data/letsur_models.json`, 커밋 안 함). 그중 130개에 토큰 가격이 있습니다. |
| 가격 | 모델마다 `pricing.usage[]`에 `token_input`, `token_output`의 토큰당 `amount`가 있습니다. currency 필드는 `"unit"`이며, 토큰당 USD로 가정했습니다. 스냅샷: `config/prices_letsur.json` |

### 가격 교차 확인

두 곳에 모두 있는 모델은 Letsur의 토큰당 가격이 OpenRouter 공시 가격(`https://openrouter.ai/api/v1/models`의 `pricing` 필드)과 같았습니다. 예외는 하나로, `deepseek-v4.1-flash-1017`이 Letsur 0.14/0.56, OpenRouter 0.15/0.60입니다.

표본 (100만 토큰당 USD, 입력/출력):

| 모델 | Letsur | OpenRouter |
|---|---|---|
| gpt-5-mini | 0.25 / 2.00 | 0.25 / 2.00 |
| gpt-5-nano | 0.05 / 0.40 | 0.05 / 0.40 |
| gemini-2.5-flash-lite | 0.10 / 0.40 | 0.10 / 0.40 |
| gemini-2.5-flash | 0.30 / 2.50 | 0.30 / 2.50 |
| gpt-4.1-mini | 0.40 / 1.60 | 0.40 / 1.60 |
| claude-haiku-5-5 | 0.10 / 0.50 | 없음 |
| claude-sonnet-5-5 | 2.00 / 10.00 | 없음 |

- 이 프로젝트의 비용 기준은 Letsur 가격표입니다.
- `claude-haiku-5-5`와 `claude-sonnet-5-5`는 OpenRouter에 없어 교차 확인하지 못했습니다.
- 비용 수치는 기록된 토큰 수에 이 공시 가격을 곱한 추정치이며, 청구서가 아닙니다.

### 모델별 짧은 확인 결과 (모델마다 짧은 프롬프트 1개, `scripts/probe_models.py`)

| 모델 | 지연 | 한 단어 답에 쓴 reasoning 토큰 | 비고 |
|---|---|---|---|
| gemini-2.5-flash-lite | 1.2초 | 0 | |
| claude-haiku-5-5 | 1.6초 | 0 | 짧은 답에서는 0이었지만, 긴 프롬프트에서는 숨은 thinking을 함 |
| claude-sonnet-5-5 | 1.4초 | 0 | |
| gpt-4o-mini | 1.7초 | 0 | |
| deepseek-v4.1-flash-1017 | 0.8초 | 14 | |
| gemini-3.1-flash-lite | 2.8초 | 0 | |
| glm-5.3-flash | 2.8초 | 45 | |
| qwen3.7-flash | 2.6초 | 159 | 기본값이 thinking |
| gpt-5-nano | 3.7초 | 64 | `reasoning.effort` 필요 |
| gpt-5-mini | 4.7초 | 64 | `temperature`는 빼야 함. `reasoning: minimal` 동작 |
| solar-mini-4-5-preview | 8.8초 | 0 | 느림 |
| gpt-6-luna | 11.3초 | 0 | 느림 |
| qwen3.5-flash | 7.7초 | - | thinking 내용을 답 텍스트에 그대로 출력 |

## 로컬 모델 (무료, 예산에 포함하지 않음)

- 로컬 LLM은 Docker 안의 vLLM(OpenAI chat-completions API)이며, 주소는 `http://127.0.0.1:8000/v1`입니다.
- 코드에서는 `local/<served-name>`으로 부릅니다.
- client는 토큰을 비용 0으로 기록합니다. GPU 시간은 "지연 ÷ 동시에 처리 중인 요청 수"로 근사해 남깁니다.

## OpenRouter (백업 전용)

- Letsur에 필요한 모델이 없거나, Letsur 장애가 30분 넘게 이어질 때만 쓰기로 했습니다. 이번 작업에서는 한 번도 쓰지 않았습니다.
- 모델 이름은 `openrouter/<id>`로 씁니다.
- 쓴 경우에도 비용은 같은 예산에 합산합니다.

## client 동작

- **캐시**: `cache/llm.sqlite`. 키는 (model, system, user, max_tokens, temperature, reasoning)의 sha256입니다. 캐시 적중은 비용 0, `cached: true`로 기록합니다.
- **재시도**: 429, 5xx, timeout, 연결 오류에는 지수 backoff로 재시도합니다. 400, 401, 403, 404는 바로 실패시킵니다.
- **incomplete 응답 처리**: `status: incomplete`이면서 텍스트가 비어 있으면, 비용을 낸 호출을 기록한 뒤 토큰 예산을 2.5배로 늘려 한 번 재시도합니다.
- **동시성**: semaphore `LLM_CONCURRENCY`로 제한합니다(기본 8).
- **예산 차단**: 기록된 지출이 $30의 90%인 $27에 이르면 유료 호출이 `BudgetExceeded`를 냅니다.
- **비용 보고**: `python scripts/cost_report.py [--markdown]`. 단계별(`tag`의 앞부분, 예: `p2.agent`는 p2)과 모델별로 나눠 보여줍니다.
