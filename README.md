# Gemini-FastAPI

[![Python 3.14](https://img.shields.io/badge/python-3.14+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-green.svg)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Web-based Gemini models wrapped into OpenAI-compatible and Gemini-native APIs. Powered by [HanaokaYuzu/Gemini-API](https://github.com/HanaokaYuzu/Gemini-API), using the [luuquangvu/Gemini-API](https://github.com/luuquangvu/Gemini-API) fork for the live web transport, BotGuard sidecar, and media tools.

**Call Gemini's web-based models via API without an API Key, completely free!**

## Features

- **No Google API Key Required**: Use web cookies to freely access Gemini's models via API.
- **Google Search Included**: Get up-to-date answers using web-based Gemini's search capabilities.
- **Conversation Persistence**: LMDB-based storage supporting multi-turn conversations.
- **Multi-modal Support**: Support for text, images, audio, and file uploads; generated images, videos, and audio are stored and returned as links.
- **Multi-account Load Balancing**: Distribute requests across multiple accounts with per-account proxy settings.

## Quick Start

**For Docker deployment, see the [Docker Deployment](#docker-deployment) section below.**

### Gemini Credentials (Cookie Header)

> [!WARNING]
> Keep these credentials secure and never commit them to version control. These cookies provide access to your Google account.

<!-- Keeps the credential warnings as separate blockquotes (markdownlint MD028). -->

> [!WARNING]
> **Session Stability**: If cookies expire frequently, use Firefox to extract cookies. Recent versions of Chromium-based browsers use "Device Bound Session Credentials", which improves security but causes cookies to remain valid for only a few hours and prevents them from being renewed.

To use Gemini-FastAPI, copy the **entire `Cookie` request header value** of a signed-in request:

1. Open [Gemini](https://gemini.google.com/) in a private/incognito browser window and sign in
2. Open Developer Tools (F12)
3. Open **Network** and reload; select any request to `gemini.google.com`
4. Under **Request Headers**, copy the **complete value of the `Cookie` header** — the whole
   `name=value; name2=value2; ...` string, including every cookie from that request.
5. **Close the browser window (and the private/incognito session) immediately after copying.**
   If you leave that signed-in browser open, Google can rotate cookies such as
   `__Secure-1PSIDTS` in the background, making the copied `Cookie` header stale and causing
   authentication errors. Use a separate private/incognito session for extraction and close it
   right away.

> [!IMPORTANT]
> Do **not** copy only the values of individual cookie keys, and do **not** copy only the cookie
> names shown in the configuration examples. The `cookies` setting takes the **entire raw `Cookie`
> header value**, including all cookies from the signed-in request. It must include
> `__Secure-1PSID`; the live `processSession` transport also needs `__Secure-1PSIDTS`,
> `SAPISID` / `__Secure-1PAPISID` and the rest of the signed-in Google cookie set for request
> signing and BotGuard.

A client without valid cookies runs as a guest: no history, no uploads and no model choice. A
client whose cookies Google rejects falls back to guest after a warning. Refreshed cookies are
stored in `GEMINI_COOKIE_PATH` (default under the temporary directory; `/app/cache` in the Docker
image), so make sure that directory is writable and persisted across restarts.

> [!IMPORTANT]
> **Enable [Gemini Apps activity](https://myactivity.google.com/product/gemini)** to ensure stable conversation persistence.
>
> While active chat turns may work temporarily without it, any transient error, TLS session restart, or server reboot can cause Google to expire the conversation metadata. If this setting is disabled, the model will **completely lose the context of your multi-turn conversation**, making old threads unreachable even if they are stored in your local LMDB.

### Prerequisites

- Python >= 3.14
- Node.js >= 20 and `playwright-core` (the Gemini Web `processSession` transport uses a BotGuard Node sidecar)
- Google Chrome or Chromium installed (or set `GEMINI_BOTGUARD_CHROME` to its executable path)
- Google account with Gemini access on web (Enable **[Gemini Apps activity](https://myactivity.google.com/product/gemini)** for best conversation persistence)
- The **entire `Cookie` request header value** copied from a signed-in Gemini web session; see [Gemini Credentials](#gemini-credentials-cookie-header)

### Installation

> [!NOTE]
> This repository is a fork of [Nativu5/Gemini-FastAPI](https://github.com/Nativu5/Gemini-FastAPI)
> maintained with the latest features, including experimental features that are not (or not yet)
> available upstream. Clone this fork when installing from source, or use its own image at
> `ghcr.io/luuquangvu/gemini-fastapi:latest` instead of the upstream image to get these changes.

The Python dependency and the Node.js BotGuard sidecar dependency need to be installed once.

#### Using uv (Recommended)

```bash
git clone https://github.com/luuquangvu/Gemini-FastAPI.git
cd Gemini-FastAPI
uv sync
npm ci --omit=dev
```

#### Using pip

```bash
git clone https://github.com/luuquangvu/Gemini-FastAPI.git
cd Gemini-FastAPI
pip install -e .
npm ci --omit=dev
```

`npm ci --omit=dev` installs `playwright-core`. Point the sidecar at the local `node_modules`
directory if it is not on Node's default resolution path (the helper also accepts the project root
containing `node_modules`):

```bash
export GEMINI_BOTGUARD_NODE_PATH="$PWD/node_modules"
# Optional when Chrome/Chromium is not in a standard location:
# export GEMINI_BOTGUARD_CHROME=/usr/bin/chromium
```

If Chrome/Chromium is not installed system-wide, install the Playwright browser build with
`npx playwright-core install chromium` (on Linux you may also need
`npx playwright-core install-deps chromium`). By default, `GEMINI_BOTGUARD_HEADLESS=auto` tries
headless Chrome first and falls back to headful Chrome when a display is available. Set
`GEMINI_BOTGUARD_HEADLESS=false` together with `xvfb-run -a` to force headful mode if headless
BotGuard is rejected.

### Basic Configuration

Edit `config/config.yaml` and provide at least one credential pair:

```yaml
gemini:
  clients:
    - id: "client-a"
      # IMPORTANT: paste the ENTIRE `Cookie` header value from the signed-in browser request:
      #   "name=value; name2=value2; ..." (all cookies, not only individual values and not
      #   only the example keys listed in the docs, e.g. include SAPISID and __Secure-1PAPISID).
      cookies: "<PASTE THE COMPLETE COOKIE HEADER VALUE FROM DEVTOOLS HERE>"
      proxy: null # Optional proxy URL (null/empty keeps direct connection)
      impersonate: null # Optional browser impersonation target (null uses library default)
      authuser: null # Optional Google account index (null uses library default)
```

> [!NOTE]
> For details, refer to the [Configuration](#configuration) section below.

### Running the Server

```bash
# Using uv
uv run python run.py

# Using Python directly
python run.py
```

The server will start on `http://localhost:8000` by default.

## API Endpoints

The server provides OpenAI-compatible and Gemini-native endpoints.

Google's Gen AI SDKs default to the stable `v1` API, so the Gemini-native surface is served at
`/v1`: `GET /v1/models` returns the native model list when the request authenticates with
`x-goog-api-key` or `key=`, while Bearer-token requests keep the OpenAI model list.

If `server.api_key` is set, send it as `Authorization: Bearer <key>`. The Gemini-native endpoints
also accept the `x-goog-api-key` header and the `key` query parameter. Without an API key, the API
and media links are open to anyone who can reach the server.

### OpenAI-Compatible Endpoints

These endpoints use OpenAI-compatible wire formats while translating requests to Gemini Web.
Compatibility is intentionally broader than the controls exposed by the Gemini Web client. Valid
but unforwardable options are accepted for client compatibility, ignored, and recorded at debug
level so they do not prevent an otherwise representable request from running.

- **`GET /v1/models`**: Lists all supported Gemini models.
- **`POST /v1/chat/completions`**: Unified chat interface.
  - **Streaming**: Set `stream: true` to receive real-time delta chunks.
  - **Multi-modal**: Supports text, images, audio, and file uploads. Generated images and media
    are saved and appended to the reply as `/media/...` links (markdown on chat endpoints).
  - **Tool Calling**: Supports function calling via the `tools` parameter.
  - **Structured Output**: Supports every `response_format` mode. `json_schema` is validated
    server-side against the supplied schema; `json_object` (JSON mode) only requires that the
    reply parses as JSON; `text` is the default and imposes nothing.
- **`POST /v1/images/generations`**: Image generation interface compatible with OpenAI clients.
  - **Model**: Omit `model` to use each Gemini account's own default model; naming a model unavailable on any client returns `400` instead of silently switching.
  - **Prompt & Aspect Ratio**: Uses the live Gemini image-generation tool flag with native aspect-ratio options (`1:1`, `16:9`, `9:16`, `4:3`, `3:4`, or standard OpenAI sizes mapped to them).
  - **Output Formats**: Returns generated images as `b64_json` (default) or token-authenticated `url`.
  - **Options**: Supports `n` (1-10) and `style` (`vivid` or `natural`) as prompt guidance.
  - **Quality**: Accepts `1k`, `2k`, `4k`, `auto`, `standard`, and `hd`; only `1k`, `2k`, and `4k`
    add resolution guidance to the prompt.

### Advanced Endpoints

- **`POST /v1/responses`**: Supports current `text.format` structured output (`text`,
  `json_object` and `json_schema`), external/inline file inputs, generated images (including the
  `image_generation` tool and `image_generation_call` output items), and tool calls. Files API
  `file_id` references are rejected because this wrapper does not expose an OpenAI Files API.
  Earlier turns referenced by `previous_response_id` or `conversation` are also rejected with
  `400`; send those turns, including each response's output items, in `input` instead.

For web search, send `tools: [{"type":"web_search"}]` to `/v1/responses`. This requires
a signed-in account. `tool_choice: "none"` disables the tool. To select between search and
image generation when both are declared, set `tool_choice` to `{"type":"web_search"}` or
`{"type":"image_generation"}`. Search filters, location and other search options are
unsupported and rejected. Gemini does not expose the query trace. The wrapper reports a
`web_search_call` only when search was selected and Gemini supplied a valid web source.
A forced search without sources fails, including when Gemini replies without citations.

Both OpenAI endpoints preserve `[cite: N]` markers in text and attach `url_citation`
annotations pointing to those markers. Structured JSON output skips annotations.
Quota and rate limits return HTTP `429` with `Retry-After` when a future reset is known.
Upstream authentication failures return `503` and timeouts return `504`. Once streaming
has started, generation failures are reported in the event stream.

Schema enforcement follows OpenAI's own guarantee. With `strict: true`, a reply that does not
match the schema is an error. With `strict: false` or JSON mode, only a best effort is promised,
so a non-conforming reply is returned as text instead of failing the request. A turn that returns
a tool call is never judged against the schema, which constrains the final answer only.

`strict` defaults to `false` on both OpenAI surfaces, matching OpenAI itself, so one schema
behaves the same whichever endpoint it is sent to. The flag matters more here than upstream,
because Gemini Web has no constrained decoding — the schema is asked for in the prompt, so a
strict requirement the model narrowly misses costs the caller the whole reply. The Gemini-native
`generationConfig.responseSchema` / `responseJsonSchema` is always best-effort for the same
reason: it has no `strict` flag to turn off.

Only the model's own failures are enforced. A schema this wrapper cannot evaluate — one that is
not valid JSON Schema, or whose `$ref`s do not resolve — is still shown to the model but is not
used to judge the reply, and a schema whose regex keywords exhaust
`server.schema_validation_budget_seconds` leaves the reply unverified. None of these fail the
request, even under `strict`: they are gaps on this side, not violations by the model.

Because a JSON document can only be validated once it is complete, a streamed response carrying
a structured requirement is delivered as a single chunk after validation rather than
incrementally. This applies to Gemini-native `responseMimeType: application/json` as well.

Generation controls that Gemini Web does not expose—such as `temperature`, `top_p`, maximum
output-token limits, `parallel_tool_calls`, most Gemini `generationConfig` fields, and safety
settings—are accepted but cannot affect upstream generation. They are ignored with a debug log.
Only malformed input, or content this wrapper cannot resolve at all (an unresolved Files API ID, a
`cachedContent` handle), is rejected—dropping those silently would change what the model is
answering. `generationConfig.thinkingConfig.thinkingLevel` (`LOW`, `MEDIUM`, or `HIGH`) and
`gemini.thinking_level` (`auto` by default, or `low`, `medium`, `high`) are forwarded to the live
thinking-level control. `auto` (`null`) sends no `thinking_level` option and leaves the choice to
Gemini. On the OpenAI endpoints, `reasoning_effort` (Chat Completions) and
`reasoning.effort` (Responses) override `gemini.thinking_level` for one request.
Use `low`, `medium`, or `high`; omitted or null values inherit the server setting.

On the Gemini surface, `generationConfig.responseSchema` is the OpenAPI 3.0 subset (uppercase
type names, `nullable`) and is translated to JSON Schema before use; `responseJsonSchema` is
already JSON Schema and is validated as such. `toolConfig.functionCallingConfig.allowedFunctionNames`
narrows the tool list only in the `ANY` and `VALIDATED` modes that act on it.

### Gemini-Native Endpoints

- **`GET /v1/models`**: Lists available models in Gemini API format when authenticated with
  `x-goog-api-key` or `key=`.
- **`GET /v1/models/{model}`**: Returns information for one model.
- **`POST /v1/models/{model}:generateContent`**: Non-streaming Gemini generation.
- **`POST /v1/models/{model}:streamGenerateContent`**: Streaming Gemini generation (SSE).

These endpoints use the stable Gemini API `v1` paths used by Google's Gen AI SDKs, along with
Gemini's request/response wire format and error envelope. Images generated on this surface are
returned as `inlineData` parts, while generated videos and audio are returned as links in the
reply text.

### Utility Endpoints

- **`GET /health`**: Readiness endpoint. Conversation storage failures always return HTTP 503.
  Client failures follow the configured `gemini.guest_mode` health policy; the default
  `adaptive` policy returns 503 only when every Gemini client is unhealthy.
- **`GET /media/{filename}`**: Internal endpoint to serve generated media. When `server.api_key` is set, requires the token automatically included in media URLs returned by the API; without an API key the route is open.

## Docker Deployment

### Build the Image Locally

Container assets live in [`docker/`](docker/). Build from the repository root so the application sources, `package.json` and `package-lock.json` remain in the build context:

```bash
docker build -f docker/Dockerfile -t gemini-fastapi .
```

The image installs Node.js, Google Chrome (with shared libraries), `playwright-core`, Xvfb/xauth
and the Python dependencies. It configures `GEMINI_BOTGUARD_NODE_PATH=/app/node_modules`,
`GEMINI_BOTGUARD_CHROME=/usr/bin/google-chrome-stable` and `GEMINI_COOKIE_PATH=/app/cache` by
default. The entrypoint automatically wraps the container command with `xvfb-run` when no
`DISPLAY` is set and headless-only mode is not forced, so the default
`GEMINI_BOTGUARD_HEADLESS=auto` tries headless Chrome first and falls back to headful Chrome under
Xvfb if BotGuard rejects headless mode.

- Set `GEMINI_BOTGUARD_HEADLESS=true` to force headless-only mode (no Xvfb started).
- Set `GEMINI_BOTGUARD_HEADLESS=false` to run headful-only mode under the automatic Xvfb display.
- An existing `DISPLAY` is left untouched and the automatic `xvfb-run` wrapper is skipped.

### Run with Options

```bash
docker run -p 8000:8000 \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/cache:/app/cache \
  -e CONFIG_SERVER__API_KEY="your-api-key-here" \
  -e CONFIG_GEMINI__CLIENTS__0__ID="client-a" \
  -e CONFIG_GEMINI__CLIENTS__0__COOKIES="<PASTE THE COMPLETE COOKIE HEADER VALUE HERE>" \
  -e GEMINI_COOKIE_PATH="/app/cache" \
  ghcr.io/luuquangvu/gemini-fastapi:latest
```

> [!TIP]
> Add `CONFIG_GEMINI__CLIENTS__N__PROXY` only if you need a proxy; omit the variable to keep direct connections.
>
> `GEMINI_COOKIE_PATH` points to the directory inside the container where refreshed cookies are stored. Bind-mounting it (e.g. `-v $(pwd)/cache:/app/cache`) preserves those cookies across container rebuilds/recreations so you rarely need to re-authenticate. The image already includes Node.js, Google Chrome and `playwright-core` for BotGuard; keep `GEMINI_BOTGUARD_NODE_PATH` and `GEMINI_BOTGUARD_CHROME` only if you override the bundled paths.

### Run with Docker Compose

Create a `docker-compose.yml` file:

```yaml
services:
  gemini-fastapi:
    container_name: gemini-fastapi
    image: ghcr.io/luuquangvu/gemini-fastapi:latest
    ports:
      - 8000:8000
    volumes:
      # - ./config:/app/config      # Uncomment to use a custom config file
      # - ./certs:/app/certs        # Uncomment to enable HTTPS with your certs
      - ./data:/app/data
      - ./cache:/app/cache
    environment:
      - CONFIG_SERVER__HOST=0.0.0.0
      - CONFIG_SERVER__PORT=8000
      - CONFIG_SERVER__API_KEY=${API_KEY}
      - CONFIG_GEMINI__CLIENTS__0__ID=client-a
      # COOKIES must be the ENTIRE Cookie header value ("name=value; name2=value2; ..."),
      # copied from a signed-in request — not only individual cookie values.
      - CONFIG_GEMINI__CLIENTS__0__COOKIES=${COOKIES}
      - GEMINI_COOKIE_PATH=/app/cache # must match the cache volume mount above
    restart: unless-stopped
    pull_policy: always
```

Then run:

```bash
docker compose up -d
```

> [!IMPORTANT]
> Make sure to mount the `/app/data` volume to persist conversation data between container restarts.
> Also mount `/app/cache` so refreshed cookies (including rotated 1PSIDTS values) survive container rebuilds/recreates without re-auth.

### Storage and Permissions

The container runs the application as the unprivileged `10000:10000` user. On startup, the
entrypoint resolves the configured storage locations from the `CONFIG_*` environment overrides or
`config/config.yaml`, then creates the `storage.path`, `storage.media_path`, and
`GEMINI_COOKIE_PATH` directories and assigns them to that user.

If you start the container with an explicit `--user`, those bind mounts must already be writable by
that user. Otherwise the server starts in degraded mode and `/health` reports storage as
unavailable until the permissions are fixed.

## Configuration

The server reads a YAML configuration file located at `config/config.yaml`.

For details on each configuration option, refer to the comments in the [`config/config.yaml`](config/config.yaml) file.

### Environment Variable Overrides

> [!TIP]
> This feature is particularly useful for Docker deployments and production environments where you want to keep sensitive credentials separate from configuration files.

You can override any configuration option using environment variables with the `CONFIG_` prefix. Use double underscores (`__`) to represent nested keys, for example:

```bash
# Override server settings
export CONFIG_SERVER__API_KEY="your-secure-api-key"

# Override Gemini credentials for client 0
export CONFIG_GEMINI__CLIENTS__0__ID="client-a"
# Paste the ENTIRE Cookie header value ("name=value; name2=value2; ...") from the browser,
# including all cookies (not only individual cookie values or the keys shown in examples).
export CONFIG_GEMINI__CLIENTS__0__COOKIES="<PASTE THE COMPLETE COOKIE HEADER VALUE HERE>"

# Override optional proxy settings for client 0
export CONFIG_GEMINI__CLIENTS__0__PROXY="socks5://127.0.0.1:1080"

# Override browser impersonation for client 0
export CONFIG_GEMINI__CLIENTS__0__IMPERSONATE="chrome"

# Override Google account index for client 0 (optional, 0 is the first account)
export CONFIG_GEMINI__CLIENTS__0__AUTHUSER=0


# Override conversation storage size limit and local retention
export CONFIG_STORAGE__MAX_SIZE=268435456  # 256 MB
export CONFIG_STORAGE__RETENTION_DAYS=14   # 0 keeps local conversations forever

# Override chat mode and auto-delete TTL
export CONFIG_GEMINI__CHAT_MODE="normal"       # "normal", "temporary", or "auto_delete"
export CONFIG_GEMINI__AUTO_DELETE_TTL=86400    # seconds, only for "auto_delete"

# Allow server-side fetches of private/loopback URLs (SSRF risk; false blocks them)
export CONFIG_GEMINI__ALLOW_PRIVATE_URL_FETCH=false
export CONFIG_GEMINI__URL_FETCH_TIMEOUT=15

# Override the local HTTP-body resource guard (0 disables it)
export CONFIG_SERVER__MAX_REQUEST_BODY_BYTES=268435456

# Override the JSON Schema regex evaluation budget, in seconds
export CONFIG_SERVER__SCHEMA_VALIDATION_BUDGET_SECONDS=1.0
```

`max_request_body_bytes` is only a wrapper-side memory/resource safety ceiling. It is not an
OpenAI or Gemini API compatibility limit and does not claim to describe Gemini Web capacity.
Gemini Web remains authoritative for whether a request that passes this local guard is accepted.

### Client IDs and Conversation Reuse

Conversations are stored with the ID of the client that generated them.
Keep these identifiers stable in your configuration so that sessions remain valid
when you update the cookie list.

### Proxy Settings

Each client entry can be configured with a different proxy to work around rate limits. Omit the `proxy` field or set it to `null` or an empty string to keep a direct connection.

### Browser Impersonation

Each client can optionally set an `impersonate` value to control the TLS/HTTP fingerprint used by `curl_cffi`.

- Set to `null` (default) to use the library's default.
- Set to any value supported by [`curl_cffi`'s `BrowserTypeLiteral`](https://github.com/lexiforest/curl_cffi).
- The value is validated at startup; an invalid value will prevent the server from starting.

```yaml
gemini:
  clients:
    - id: "client-a"
      impersonate: "chrome" # Use Chrome fingerprint
    - id: "client-b"
      impersonate: null # Use library default
```

### Google Account Selection

When a signed-in browser session has multiple Google accounts, each client can optionally set
`authuser` to choose which account (in sign-in order) Gemini Web should use. `0` selects the first
account, `1` the second, and so on.

- Set to `null` (default) to omit the option and let the upstream library use its default (`0`).
- Set to any non-negative integer (`0`, `1`, `2`, ...). Negative values are rejected at startup.

```yaml
gemini:
  clients:
    - id: "client-a"
      authuser: 1 # Use the second signed-in Google account
    - id: "client-b"
      authuser: null # Use library default (first account)
```

### Chat Session Mode

`gemini.chat_mode` controls what happens to the chats the server opens in your Google account:

| Mode               | Kept in the Google account  | Context across turns |
| ------------------ | --------------------------- | -------------------- |
| `normal` (default) | Yes, until you delete it    | Reliable             |
| `temporary`        | Never saved                 | Best effort          |
| `auto_delete`      | Yes, then deleted once idle | Reliable             |

```yaml
gemini:
  chat_mode: "normal" # "normal", "temporary", or "auto_delete"
  auto_delete_ttl: 86400 # Idle seconds before an "auto_delete" chat is deleted (minimum 60)
  guest_mode: "adaptive" # "strict", "adaptive", or "permissive"
  max_chars_per_request: 1000000
```

With `auto_delete`, the server uses normal chats for reliable context, then deletes them from both
the Google account and local LMDB after `auto_delete_ttl` seconds without a request. Only
conversations created in this mode are deleted from Google; generated media expires on the same
TTL while this mode is active. Standard (`normal`) conversations are kept locally according to
`storage.retention_days` (default 14 days, `0` disables cleanup) and are never deleted from Google.

With `temporary`, conversations are not saved to the Google account. A temporary chat is still
continuable for as long as Google keeps the window open, so session reuse and conversation
storage work exactly as they do in normal mode.

When a stored chat can no longer be continued - after changing `chat_mode`, or once Google has
closed a temporary window - the server falls back to replaying the full conversation history
into a fresh chat, so the context is rebuilt rather than lost.

Google keeps at most one temporary window open per account and closes the previous one as soon
as a new conversation is created, so only the most recently opened temporary chat is still
continuable. The server tracks that chat per client and reuses **only** it; any older temporary
conversation is replayed in full into a fresh chat instead. There is no timeout to tune - the
rule follows Google's actual behaviour rather than guessing at an expiry.

That tracking is deliberately in-memory, so it is also cleared whenever the client session
restarts - an `auto_close` after inactivity, a server restart, or a redeploy. After any of
those, no window can be vouched for and every stored temporary conversation is replayed rather
than reused.

The same rule applies to a client running as a guest, regardless of `chat_mode`. When every
cookie group fails, or an authenticated session is rejected mid-flight because its cookies
expired, the client keeps serving text prompts without an account - and a guest chat is never
written to any history, so it behaves exactly like a temporary one. Each stored conversation
records the session window it belongs to, so chats opened while authenticated are never replayed
into a guest session and chats opened as a guest are never replayed once cookies are restored;
either crossing falls back to a full history replay in a fresh chat.

A guest session keeps the service up rather than taking it down, and requests degrade instead of
failing:

- The pool prefers authenticated clients, so a downgraded one only receives traffic when no
  authenticated client is left.
- Requests that need a file upload - attachments, or input long enough to be sent as
  `message.txt` - are routed to an authenticated client, including when a stored session would
  otherwise pin them to a guest one. If none exists, the request fails with an explicit message
  instead of Google's `Permission denied`.
- Google gives a guest no model choice, so the requested model is replaced by the default one it
  is allowed to use, logged as a warning. `/v1/models` advertises only models a client can
  actually serve.

`/health` reports a guest client as unhealthy - refresh its cookies to restore full capability.
The `guest_mode` setting controls how those unhealthy clients affect the readiness response:

- `strict`: return HTTP 503 when any client is unhealthy.
- `adaptive` (default): return HTTP 503 only when all clients are unhealthy; otherwise log a
  warning and remain ready.
- `permissive`: log a warning but do not change readiness, even when all clients are unhealthy.

All three modes log unhealthy clients. Conversation storage failures still return HTTP 503
regardless of `guest_mode`.

A normal chat opened by an authenticated client is kept by Google until you delete it, so its
metadata stays reusable indefinitely and across restarts. In `auto_delete` mode, chats are normal
chats until they expire, at which point they are deleted from both Google and local storage. The
in-memory window tracking and full-history replay fallback apply to `temporary` chats and guest
sessions.

> [!WARNING]
> Google can close a temporary chat window at any time, without notice and mid-conversation.
> When that happens the reply may come back without the earlier context instead of raising an
> error, so the loss can be silent. The server replays the full history into a fresh chat when
> it can detect the chat is gone, but detection is not guaranteed. Prefer `normal` or
> `auto_delete` for long or context-sensitive conversations, and treat `temporary` as best-effort
> continuity.

Because temporary chats accept a smaller payload, the server applies an additional 10% reduction
on top of the standard safety margin, so the effective input limit becomes 81% of
`max_chars_per_request` instead of 90%. Input exceeding the effective limit is still sent as a
`message.txt` attachment in every chat mode.

Environment variable equivalent:

```bash
export CONFIG_GEMINI__CHAT_MODE="temporary"
export CONFIG_GEMINI__GUEST_MODE="adaptive"
```

### Models

Models are discovered from Google at startup - there is nothing to configure. Each client reads
the models its own account may use and builds the request headers for them at runtime, so a newly
launched model is served as soon as Google offers it. `GET /v1/models` lists what the running
clients can actually serve.

Requests may name a model by the canonical name returned by `GET /v1/models`, by an alias or
display name, or by its internal id; all forms resolve to the same conversation history. Model
names come from Google and change as new models are released, so use `GET /v1/models` for the list
your own accounts actually see rather than hardcoding names. Only discovered models are served: a
name no client offers is rejected with `400` rather than quietly answered by a different model.

> [!NOTE]
> The `models` and `model_strategy` settings are gone, as is any use of the library's removed
> static `Model` name lookups. They existed to hand-write model headers while the library lagged behind
> new releases, which dynamic discovery has made unnecessary - and hardcoded headers now risk
> pinning requests to a stale model. Both keys are simply ignored if left in a config file or
> environment.

## Acknowledgments

- [Nativu5/Gemini-FastAPI](https://github.com/Nativu5/Gemini-FastAPI) - The upstream project this repository is forked from. This fork is maintained with the latest features, including experimental features that are not (or not yet) available upstream.
- [HanaokaYuzu/Gemini-API](https://github.com/HanaokaYuzu/Gemini-API) - The original underlying Gemini web API client.
- [luuquangvu/Gemini-API](https://github.com/luuquangvu/Gemini-API) - Fork of the Gemini web API client pinned by this project for the live `processSession` transport, BotGuard sidecar, and media tools.
- [zhiyu1998/Gemi2Api-Server](https://github.com/zhiyu1998/Gemi2Api-Server) - Original project from which the upstream originated. After extensive refactoring and engineering improvements, it evolved into an independent project featuring multi-turn conversation reuse among other enhancements. Thanks for the inspiration and foundational work.

## Disclaimer

This project is not affiliated with Google or OpenAI and is intended solely for educational and research purposes. It uses reverse-engineered APIs and may not comply with Google's Terms of Service. Use at your own risk.
