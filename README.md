# AI service of Nirnayo

Runs **Qwen2.5-7B-Instruct-AWQ** with vLLM on a Modal T4 GPU. Only the Nirnayo backend calls it. The repository name and
the class `DeepSeekModel` are left over from an earlier model.

`modal_app_simple.py` is the version in use. `modal_app_budget.py`, `budget_guide.md`, `cost_cal.py` and `django_sample.py`
are older and not deployed.

## Endpoints

| Endpoint | Key needed | Purpose |
|---|---|---|
| `POST /v1/generate` | Yes | Write an answer |
| `GET /health` | No | Is the web part up? Does not start the GPU |
| `GET /health/model` | Yes | Starts the GPU and reports on the model |

```bash
curl -X POST "$URL/v1/generate" -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"prompt": "What is an HS code?", "context": "", "max_tokens": 100}'
```

The answer is in `answer`. A wrong key gives 401.

## Limits

| Setting | Value |
|---|---|
| Prompt | 2000 characters |
| Context | 12000 characters |
| Answer | 1024 tokens |
| Prompt, context and answer together | 8192 tokens |
| GPU containers | 0 to 2, off after 5 minutes without use |

The backend's `LLM_MAX_PROMPT_CHARS` and `LLM_MAX_CONTEXT_CHARS` must not be higher than the first two.
The first request after a quiet period takes about a minute, while the model loads.

## Deploy

A merge to `main` deploys through GitHub Actions, which needs the repository secrets `MODAL_TOKEN_ID` and
`MODAL_TOKEN_SECRET`. A green result does not prove that the model starts, so ask one question afterwards.

By hand:

```bash
export MODAL_PROFILE=vidhiai
modal deploy modal_app_simple.py
```

The service reads `API_KEY` from the Modal secret `arthasetu-api`, and does not start without it. The backend must use the
same key. After changing the secret, stop the running containers (`modal container list`, `modal container stop ID`).

## Logs and cost

```bash
modal app logs arthasetu-brain --since 1h --timestamps
```

You pay for each second that a GPU is on, including the five minutes of waiting after the last request. Keep a spending limit
in Modal under Settings > Usage and billing. To go back to an older version, deploy its commit by hand.
