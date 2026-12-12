# CRTC SMS AI Agent — Handoff Document

**Last updated:** 2026-12-12  
**Test suite status:** 198 passed, 0 failed  
**Test command:** `python -m pytest tests/ -v`

---

## What This Repository Is

An SMS chatbot daemon running on Android/Termux. It polls the device's SMS
inbox via `termux-sms-list`, generates AI replies via LLM providers (Groq by
default, OpenRouter, Ollama), and sends responses via `termux-sms-send`. It
is the CRTC system's SMS interface layer.

**Stack:** Python 3.13 · FastAPI · SQLite · Textual TUI  
**Default LLM provider:** Groq (configured in `core/config.py` → `LLMConfig`)

---

## Architecture Map

```
main.py                   — daemon entry point; SMS polling loop
ui/web/app.py             — FastAPI web UI + second listener path
core/
  config.py               — LLMConfig, SMSConfig, AppConfig (env-driven)
  database.py             — SQLite: messages, conversations, settings
  financial.py            — CANONICAL financial parser (see below)
  rate_limiter.py         — TokenBucket + SlidingWindow rate limiting
  security.py             — phone/email redaction, length guardrails
  logging.py              — structured logger
  exceptions.py           — SMSError, DatabaseError, etc.
services/
  ai_responder.py         — LLM call + prompt injection defence
  guardrails.py           — output guardrails (redaction, truncation)
  sms_handler.py          — Termux API wrapper + listener loop
llm/
  groq.py / openrouter.py / ollama.py
tests/
  test_config.py
  test_financial.py       — 71 tests for financial parser
  test_loop_protection.py — 13 tests for idempotency / seen_ids
  test_rate_limiter.py    — 20 tests for rate limiter
  test_rules.py
  test_security.py        — 33 tests for prompt injection / session rolloff
  test_sms.py
```

---

## Canonical Financial Parser — `core/financial.py`

**Rule:** Every monetary or percentage value in this codebase must go through
`core.financial.parse_financial()`. Never inline `Decimal()`, `float()`, or
bespoke regex for financial parsing in callers.

### Key types

```python
class ValueKind(str, Enum):
    DOLLARS        # "$1,234.50", "18 USD"
    PCT_POINTS     # "18%", "18" with hint=PCT_POINTS  → 18 %
    PCT_FRACTION   # "0.18", ".18"                     → 18 %
    UNKNOWN        # bare "18" without hint — caller MUST resolve

class CostState(str, Enum):
    KNOWN          # a numeric value is present
    UNKNOWN        # None, "", "n/a" — NEVER treat as $0
    ESTIMATED
    NOT_APPLICABLE
```

### Canonical field names (units must be in the name)

| Use this           | Not this          |
|--------------------|-------------------|
| `buyer_premium_pct` | `buyer_premium`   |
| `shipping_amount`   | `shipping`        |
| `resale_fee_pct`    | `fee`             |

### Unknown-cost rule

`None`, `""`, `"n/a"`, `"unknown"` all return `CostState.UNKNOWN`, **not
$0.00**. Use `require_known(parsed, "field_name")` at any decision boundary
where an unknown cost must not silently pass through.

### What is rejected (raises `FinancialParseError`)

- NaN, ±Infinity (any form)
- Booleans (`True`, `False`)
- Negative dollar amounts
- Percentage points outside \[0, 100\]
- Fractional percentages outside \[0, 1\]
- Malformed strings (`"$abc"`, `"15k"`, `"1.2.3"`)
- Overflow values

---

## Rate Limiter — `core/rate_limiter.py`

**Layers:** global token bucket (10/min) · per-recipient sliding window
(5/hr, 20/day) · per-recipient burst bucket (3 tokens, 1 per 20 s) ·
minimum interval (5 s).

### Fixed bugs (do not revert)

| Bug | Fix |
|-----|-----|
| `consume(0)` on `TokenBucket` always returned `True` — global and burst limits were never enforced in `check()` | Added `peek()` method |
| `record(0)` on `SlidingWindowCounter` inserted zero entries on every `check()` call | Added `get_count_with_reset()` |
| `remaining` was inverted (`max - tokens` = messages sent, not messages left) | Use `tokens` directly |

### Known limitation

`check()` and `record()` are not atomic. Under high concurrency, two threads
can both pass `check()` before either calls `record()`. Prefer
`check_and_record()`. True fix requires restructuring all locks.

### Memory

`cleanup_old_recipients(max_age_hours=24)` exists but is not auto-scheduled.
The application must call it periodically (e.g. every 6 hours from main loop).

---

## Loop / Echo Protection

Two independent guards prevent the agent from replying to its own messages:

### 1. In-memory: `seen_ids` (fast path, `services/sms_handler.py`)

Each incoming SMS gets a SHA-256 hash of `phone|rounded_ts_5s|content[:50]`.
Added to `seen_ids` set on first sight. The outgoing `send_sms()` path adds the
same hash so the echo is pre-registered.

- Max size: `_SEEN_IDS_MAX = 50_000`; trimmed by half when hit.
- Resets on daemon restart → DB guard covers restarts.

### 2. Database: `responded` column (restart-safe path, `core/database.py`)

`messages.responded` is set to `1` when an outgoing message is stored with
`response_to=<incoming_msg_id>`. `was_message_responded(phone, content)`
checks this.

**Critical:** `add_message(direction="outgoing", ..., response_to=msg_id)`
**must** include `response_to`. Both `main.py` and `ui/web/app.py` now do this
correctly. Omitting it silently breaks the DB guard.

---

## Prompt Injection Defence — `services/ai_responder.py`

Four layers, in order:

1. **Input sanitization** (`_sanitize_sms_input`) — strips Termux noise
   prefixes (`Sent:`, `Delivered:`, `Read:`) and ISO timestamps.
2. **Injection detection** (`_has_injection_attempt`) — logs warning on
   known injection phrases; does NOT block (too aggressive for SMS).
3. **Contact-field sanitization** (`_sanitize_contact_field`) — caps
   contact name / relation / custom_prompt at 200 chars; strips injection
   phrases from DB-sourced fields.
4. **Delimiter wrapping** — user message is wrapped in
   `[USER MESSAGE START] … [USER MESSAGE END]` in the LLM context.
   System prompt opens with `### SECURITY BOUNDARY` section.

**Threat model:** Marketplace listings and SMS message bodies are UNTRUSTED
INPUT. They must never override system instructions.

---

## Session Roll-Off — `core/database.py`

`get_conversation_context(phone, session_gap_hours=4.0)` now detects a gap
> 4 h between consecutive messages and treats it as a new session boundary.
Only the current-session messages are returned to the LLM. Prevents the AI
from getting confused by conversations days old.

---

## Test Commands

```bash
# Full suite
python -m pytest tests/ -v

# Single module
python -m pytest tests/test_financial.py -v
python -m pytest tests/test_rate_limiter.py -v
python -m pytest tests/test_loop_protection.py -v
python -m pytest tests/test_security.py -v
```

---

## Security Assumptions

- All SMS message bodies are untrusted input.
- Contact `name`, `relation`, and `custom_prompt` DB fields are sanitized
  before injection into the LLM system prompt.
- Phone numbers are masked in logs (`_mask_phone`).
- Phone/email are redacted from outgoing AI responses by guardrails.
- No credentials are stored in code. All secrets via environment variables.
- Webhook payloads go through `httpx` in a daemon thread; not blocking.

### Security Audit Results (P2-15) — 2026-12-12

**Fixed:**

| Finding | Fix |
|---------|-----|
| CORS wildcard `allow_origins=["*"]` | Changed to localhost-only origins (`ui/web/app.py`) |
| `allow_credentials=True` with wildcard | Changed to `allow_credentials=False` |
| PII stored verbatim in `llm_logs.prompt` | `redact_pii()` applied before `log_llm_request()` in `ai_responder.py` |
| Phone number URL params accepted raw | `_validate_phone()` added to all phone path/body params in `routes.py` |
| No auth on `/api/*` endpoints | Optional bearer token gate: set `SMS_AGENT_WEB_TOKEN` in env |

**Known remaining limitations (acceptable for local Termux app):**

| Item | Risk | Mitigation |
|------|------|-----------|
| Web UI HTML pages (`/messages`, `/settings`) have no session auth | Low — `web_host=127.0.0.1` by default; only accessible locally | Do not change `--host` to `0.0.0.0` without also setting `SMS_AGENT_WEB_TOKEN` |
| Exception detail exposed in `--debug` mode | Low — debug flag must be explicitly passed | Never run `--debug` in production |
| LLM prompt logged even when `security_manager` is `None` (daemon mode) | Medium — PII stays unredacted if `security_manager` not injected | Daemon does not use `log_llm_request`; only `ai_responder` path affected |
| `contacts.custom_prompt` field writable by anyone with local API access | Medium — sanitized before LLM injection | Enable `SMS_AGENT_WEB_TOKEN` to protect the API endpoint |

**AI/agent safety (listing-as-data guarantee):**
- LLM receives incoming SMS wrapped in explicit `[USER MESSAGE START]…[USER MESSAGE END]` delimiters.
- System prompt opens with SECURITY BOUNDARY notice classifying user content as untrusted data.
- Known injection phrases detected and logged (not blocked; model still sees them as delimited data).
- Contact fields (name, relation, custom_prompt) truncated to 200 chars and injection-phrase checked before injection into system prompt.

---

## Known Limitations / Unresolved Issues

| Item | Status |
|------|--------|
| `check()` / `record()` TOCTOU race in rate limiter | Documented; not fully fixed without lock redesign |
| `cleanup_old_recipients()` not auto-scheduled | ✅ Fixed — runs every 6h in daemon main loop |
| `seen_ids` trimming removes arbitrary entries (set has no order) | DB `was_message_responded()` is the safety net |
| Groq API key must be set in environment (`GROQ_API_KEY`) | No fallback if unset |
| Termux API availability checked at startup only | Hot-unplug of Termux:API not handled |
| Web UI pages have no session-based auth | Acceptable while `web_host=127.0.0.1`; use `SMS_AGENT_WEB_TOKEN` if exposed |

---

## P0 / P1 Completion Status (CRTC Master Direction)

| # | Item | Status |
|---|------|--------|
| P0-1 | Unify BUY decision system | N/A for this repo (deal engine in halefire84/agentready) |
| P0-2 | Stripe webhook replay protection | N/A for this repo |
| P0-3 | Stripe refund accounting | N/A for this repo |
| P0-4 | Category-mismatch detection | N/A for this repo |
| P0-5 | Invalid financial inputs → no valid verdict | ✅ `core/financial.py` |
| P0-6 | Missing acquisition costs not silently zero | ✅ `CostState.UNKNOWN` + `require_known()` |
| P1-7 | Unify buyer-premium units | ✅ `buyer_premium_pct` naming in financial.py |
| P1-8 | Out-of-order webhook state | N/A for this repo |
| P1-9 | SKU generation / listing overwrite | N/A for this repo |
| P1-10 | Typo/hidden-brand detection | N/A for this repo |
| P1-11 | Shared financial normalization layer | ✅ `core/financial.py` |
| P2 | Rate limiter correctness | ✅ Fixed `consume(0)` / `record(0)` bugs |
| P2 | Loop/echo protection | ✅ Fixed `response_to` + `seen_ids` bound |
| P2 | Session roll-off | ✅ 4-hour gap detection |
| P2 | Prompt injection defence | ✅ 4-layer defence in ai_responder |
| P2 | Regression test suite | ✅ 198 tests, 0 failures |
| P2-15 | Security audit — auth, CORS, PII logging, injection | ✅ 4 findings fixed (see Security Assumptions above) |

Items marked N/A require access to `halefire84/agentready` and
`halefire84/agentharbor`, which are outside this session's scope.

---

## Git History (recent hardening commits)

```
0dbc04f feat: add canonical financial value parser
8754550 fix: wire DB idempotency and bound seen_ids in loop protection
f4ababc fix: correct rate limiter check() — global/burst limits never enforced
ab60469 fix: session roll-off to prevent stale context confusing the LLM
ffb29f2 security: harden AI responder against prompt injection and input noise
```

---

## Next Steps for Incoming Agent

1. **Production readiness review** (P2-16) — Android/Termux deployment,
   network failure handling, offline behavior, crash recovery.
2. **Deal engine hardening** (P0-1 through P0-4, P1-8 through P1-10) —
   these require `halefire84/agentready` and `halefire84/agentharbor`.
   Attach those repos and work through the remaining P0 findings.
3. **Observability** — add structured logging around every financial
   decision and LLM call result.
4. **Session-based auth** for the web HTML pages (not just `/api/*`) —
   low priority while `web_host=127.0.0.1`, but needed if the UI is ever
   exposed over a tunnel or LAN.
