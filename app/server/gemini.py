"""Native Gemini REST API endpoints exposed under the official `/v1` paths.

- GET  /v1/models                                — list models (dispatched with OpenAI's list)
- GET  /v1/models/{model}                        — get one model
- POST /v1/models/{model}:generateContent        — non-streaming generation
- POST /v1/models/{model}:streamGenerateContent  — streaming (SSE)

Requests are translated into the same internal AppMessage/FunctionTool pipeline the
OpenAI-shaped routes use, so this module owns only the Gemini wire format: it converts
`contents` in, converts candidates back out, and renders errors in Google's envelope.

Two Gemini features have no local equivalent and are refused rather than dropped, because
silently ignoring them would change what the model is answering: `fileData` (a Files API URI
this process cannot fetch) and `cachedContent`. Generation controls Gemini Web does not expose
are accepted and logged instead - see `_log_ignored_gemini_options`.
"""

from __future__ import annotations

import io
import reprlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import msgspec
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from gemini_webapi import ModelOutput
from loguru import logger

from app.models import (
    AppContentItem,
    AppMessage,
    AppToolCall,
    AppToolCallFunction,
    FunctionTool,
    StructuredOutputRequirement,
    ToolChoiceFunction,
)
from app.models.gemini_models import (
    GeminiCandidate,
    GeminiContent,
    GeminiErrorDetail,
    GeminiErrorResponse,
    GeminiFunctionCall,
    GeminiGenerateContentRequest,
    GeminiGenerateContentResponse,
    GeminiGenerationConfig,
    GeminiInlineData,
    GeminiModelInfo,
    GeminiModelListResponse,
    GeminiPart,
    GeminiUsageMetadata,
)

# Shared request/response pipeline helpers; this module owns only the Gemini wire format.
from app.server.chat import (
    StreamingOutputFilter,
    _build_structured_requirement,
    _find_reusable_session,
    _get_available_models,
    _image_to_base64,
    _persist_conversation,
    _prepare_messages_for_model,
    _requires_upload,
    _resolve_model_name,
    _send_with_internal_fallback,
    _tool_choice_failure,
    _use_temporary_chat_mode,
)
from app.server.middleware import (
    get_media_store_dir,
    get_temp_dir,
    verify_gemini_api_key,
)
from app.services import GeminiClientPool, GeminiClientWrapper, LMDBConversationStore
from app.utils.config import ThinkingLevel
from app.utils.helper import (
    StructuredOutputValidationError,
    ToolCallValidationError,
    calculate_usage,
    dump_model,
    guess_extension_for_mime,
    normalize_llm_text,
    normalize_openapi_schema,
    process_llm_output,
    validate_json_schema,
)

router = APIRouter()


def _inline_data_item(inline: GeminiInlineData) -> AppContentItem:
    """An `inlineData` part as a file attached to a message."""
    return AppContentItem(
        type="file",
        file_data=inline.data,
        filename=f"inline{guess_extension_for_mime(inline.mimeType)}",
    )


def _stored_reply(text: str, images: list[GeminiInlineData]) -> str | list[AppContentItem]:
    """A reply as it is stored, images included.

    This is what `_gemini_contents_to_messages` makes of it when a client sends it back, so
    that the history still matches this chat.
    """
    if not images:
        return text
    text_items = [AppContentItem(type="text", text=text)] if text else []
    return [*text_items, *(_inline_data_item(image) for image in images)]


def _join_streamed_chunks(contents: list[GeminiContent]) -> list[GeminiContent]:
    """Join each run of consecutive `model` contents into one content.

    Google's SDKs record a streamed reply as one content per chunk and send them all back. The
    reply was stored as a single message, so it only matches the stored chat when read as one.
    """
    joined: list[GeminiContent] = []
    for content in contents:
        if not (joined and joined[-1].role == content.role == "model"):
            joined.append(content)
            continue
        parts = list(joined[-1].parts)
        for part in content.parts:
            if part.thought:  # or it would stand between two pieces of the same text
                continue
            if (
                parts
                and part.text is not None
                and parts[-1].text is not None
                and not parts[-1].thought
            ):
                parts[-1] = GeminiPart(text=parts[-1].text + part.text)
            else:
                parts.append(part)
        joined[-1] = GeminiContent(role="model", parts=parts)
    return joined


def _gemini_contents_to_messages(
    contents: list[GeminiContent],
    system_instruction: Any | None = None,
) -> list[AppMessage]:
    """Convert Gemini contents + systemInstruction into internal AppMessage list.

    Handles:
    - role="model" + functionCall → assistant message + tool_calls
    - role="user"/"function" + functionResponse → tool messages
    - multiple functionResponse parts → multiple tool messages
    - multi-modal parts keep original order (text/image interleaved)
    """
    messages: list[AppMessage] = []

    if system_instruction:
        sys_parts = (
            system_instruction.parts
            if hasattr(system_instruction, "parts")
            else (system_instruction.get("parts") or [])
        )
        if sys_texts := [p.text for p in sys_parts if p.text and not p.thought]:
            messages.append(AppMessage(role="system", content="\n".join(sys_texts)))

    for content in _join_streamed_chunks(contents):
        role = content.role or "user"
        parts = content.parts or []

        internal_role = cast(Literal["system", "user", "assistant", "tool"], role)
        if role == "model":
            internal_role = "assistant"
        elif role == "function":
            internal_role = "tool"

        text_fragments: list[str] = []
        content_items: list[AppContentItem] = []
        tool_calls: list[AppToolCall] = []
        function_responses: list[tuple[str | None, str]] = []  # (name, content_json)

        for part in parts:
            if part.thought:
                # A thought this server returned, replayed by the client: not part of the answer.
                continue

            # The empty part that ends a streamed reply, and the blank lines that are all the text
            # of a reply with a generated image, are not in the reply as it is stored.
            if part.text and part.text.strip():
                text_fragments.append(part.text)

            if part.inlineData:
                content_items.append(_inline_data_item(part.inlineData))

            if part.fileData:
                # Unreachable via the routes, which reject fileData up front; kept so a direct
                # caller of this converter degrades instead of silently mis-building a prompt.
                logger.warning(
                    "[Gemini API] Skipping fileData part "
                    f"(unsupported): {reprlib.repr(part.fileData.fileUri)}"
                )

            if part.functionCall:
                tool_calls.append(
                    AppToolCall(
                        # The native API pairs a call and its response by function name. An id
                        # invented here must not vary between requests, or the same history
                        # would stop matching the chat stored for it.
                        id=f"call_{len(tool_calls)}",
                        type="function",
                        function=AppToolCallFunction(
                            name=part.functionCall.name,
                            arguments=(
                                msgspec.json.encode(part.functionCall.args).decode("utf-8")
                                if part.functionCall.args
                                else "{}"
                            ),
                        ),
                    )
                )

            if part.functionResponse:
                resp_content = msgspec.json.encode(part.functionResponse.response).decode("utf-8")
                function_responses.append((part.functionResponse.name, resp_content))

        if function_responses:
            # functionResponse → tool messages regardless of original role
            for fn_name, fn_content in function_responses:
                messages.append(AppMessage(role="tool", content=fn_content, name=fn_name))
            if text_fragments and internal_role != "tool":
                messages.append(AppMessage(role=internal_role, content="\n".join(text_fragments)))
        elif tool_calls:
            msg_content = "\n".join(text_fragments) if text_fragments else None
            messages.append(
                AppMessage(role="assistant", content=msg_content, tool_calls=tool_calls)
            )
        elif content_items or text_fragments:
            if content_items:
                # keep original interleaved text/image order
                ordered_items: list[AppContentItem] = []
                text_idx, media_idx = 0, 0
                for part in parts:
                    if part.thought:
                        continue
                    if part.text and part.text.strip() and text_idx < len(text_fragments):
                        ordered_items.append(
                            AppContentItem(type="text", text=text_fragments[text_idx])
                        )
                        text_idx += 1
                    elif (part.inlineData or part.fileData) and media_idx < len(content_items):
                        ordered_items.append(content_items[media_idx])
                        media_idx += 1
                messages.append(AppMessage(role=internal_role, content=ordered_items))
            else:
                messages.append(AppMessage(role=internal_role, content="\n".join(text_fragments)))
        else:
            # empty parts: still create a message to keep conversation structure
            messages.append(AppMessage(role=internal_role, content=""))

    return messages


def _gemini_tools_to_internal(
    tools: list[Any] | None,
    tool_config: Any | None = None,
) -> tuple[
    list[FunctionTool] | None,
    Literal["none", "auto", "required"] | ToolChoiceFunction | None,
]:
    """Convert Gemini tools + toolConfig into internal FunctionTool list and tool_choice."""
    if not tools:
        return None, None

    # The modes in which Google "ensures function schema adherence".
    strict = bool(
        tool_config
        and tool_config.functionCallingConfig
        and tool_config.functionCallingConfig.mode.upper() in {"ANY", "VALIDATED"}
    )
    internal_tools: list[FunctionTool] = []
    for tool in tools:
        internal_tools.extend(
            FunctionTool(
                type="function",
                name=decl.name,
                description=decl.description,
                parameters=decl.parametersJsonSchema or normalize_openapi_schema(decl.parameters),
                strict=strict,
            )
            for decl in tool.functionDeclarations or []
        )
    tool_choice: Literal["none", "auto", "required"] | ToolChoiceFunction | None = None
    if tool_config and tool_config.functionCallingConfig:
        call_config = tool_config.functionCallingConfig
        mode = call_config.mode.upper()

        # Google: "This should only be set when the Mode is ANY or VALIDATED." Acting on it
        # under AUTO or NONE would hide tools the upstream would still have offered.
        allowed_names = (
            set(call_config.allowedFunctionNames or [])
            if mode in {"ANY", "VALIDATED"}
            else set[str]()
        )
        if allowed_names:
            internal_tools = [tool for tool in internal_tools if tool.name in allowed_names]

        if mode == "NONE":
            tool_choice = cast(Literal["none", "auto", "required"], "none")
        elif mode == "ANY":
            tool_choice = (
                ToolChoiceFunction(type="function", name=next(iter(allowed_names)))
                if len(allowed_names) == 1
                else cast(Literal["none", "auto", "required"], "required")
            )
        else:
            # AUTO, and VALIDATED - which also permits a natural-language answer.
            tool_choice = "auto"

    return internal_tools or None, tool_choice


def _to_gemini_response(
    visible_text: str | None,
    tool_calls: list[Any],
    thoughts: str | None,
    usage_tuple: tuple[int, int, int, int],
    model_name: str,
    image_parts: list[GeminiPart] | None = None,
) -> GeminiGenerateContentResponse:
    """Convert the internal processing result into a Gemini API response."""
    parts: list[GeminiPart] = []

    if thoughts:
        parts.append(GeminiPart(text=thoughts, thought=True))

    if visible_text:
        parts.append(GeminiPart(text=visible_text))

    if image_parts:
        parts.extend(image_parts)

    for tc in tool_calls:
        fn = tc.function if hasattr(tc, "function") else tc.get("function", {})
        fn_name = fn.name if hasattr(fn, "name") else fn.get("name", "")
        fn_args_raw = fn.arguments if hasattr(fn, "arguments") else fn.get("arguments", "{}")
        try:
            fn_args = (
                msgspec.json.decode(fn_args_raw) if isinstance(fn_args_raw, str) else fn_args_raw
            )
        except msgspec.DecodeError:
            fn_args = {}
        parts.append(GeminiPart(functionCall=GeminiFunctionCall(name=fn_name, args=fn_args)))

    finish_reason = "STOP"
    p_tok, c_tok, t_tok, r_tok = usage_tuple

    candidate = GeminiCandidate(
        content=GeminiContent(role="model", parts=parts),
        finishReason=finish_reason,
        index=0,
    )

    usage_meta = GeminiUsageMetadata(
        promptTokenCount=p_tok,
        candidatesTokenCount=c_tok - r_tok,
        totalTokenCount=t_tok,
        thoughtsTokenCount=r_tok if r_tok > 0 else None,
    )

    return GeminiGenerateContentResponse(
        candidates=[candidate],
        usageMetadata=usage_meta,
        modelVersion=model_name,
    )


def _to_gemini_error(status_code: int, message: str, grpc_status: str) -> GeminiErrorResponse:
    """Build a Google API standard error response."""
    return GeminiErrorResponse(
        error=GeminiErrorDetail(
            code=status_code,
            message=message,
            status=grpc_status,
        )
    )


def _gemini_thinking_level(request: GeminiGenerateContentRequest) -> str | None:
    """The thinking level requested by a Gemini request, normalized for the live client."""
    if not request.generationConfig or not request.generationConfig.thinkingConfig:
        return None
    raw = request.generationConfig.thinkingConfig.thinkingLevel
    if raw is None:
        return None
    normalized = raw.strip().lower()
    if normalized.startswith("thinking_level_"):
        normalized = normalized.removeprefix("thinking_level_")
    return None if normalized in ("", "auto") else normalized


def _log_ignored_gemini_options(
    request: GeminiGenerateContentRequest, response_schema: dict[str, Any] | None
) -> None:
    """Debug-log valid Gemini options that the Gemini Web client cannot forward.

    `response_schema` is the already-translated result of `_gemini_response_schema`, passed in
    rather than recomputed.
    """
    ignored: set[str] = set()
    if "safetySettings" in request.model_fields_set:
        ignored.add("safetySettings")

    if gen_cfg := request.generationConfig:
        supported_fields: set[str] = set()
        if gen_cfg.responseMimeType == "application/json":
            supported_fields.add("responseMimeType")
        # An empty schema still counts; `None` means none was sent, or JSON was not asked for.
        if response_schema is not None:
            supported_fields.update(("responseSchema", "responseJsonSchema"))
        if gen_cfg.thinkingConfig is not None and gen_cfg.thinkingConfig.thinkingLevel is not None:
            supported_fields.add("thinkingConfig")
            ignored.update(
                f"thinkingConfig.{name}"
                for name in gen_cfg.thinkingConfig.model_fields_set
                if name != "thinkingLevel"
            )
        ignored.update(name for name in gen_cfg.model_fields_set if name not in supported_fields)

    if request.toolConfig and (call_config := request.toolConfig.functionCallingConfig):
        mode = call_config.mode.upper()
        if call_config.allowedFunctionNames and mode not in {"ANY", "VALIDATED"}:
            ignored.add("toolConfig.functionCallingConfig.allowedFunctionNames")

    if ignored:
        logger.debug(
            "[Gemini API] Ignoring option(s) unsupported by the Gemini Web upstream: "
            f"{', '.join(sorted(ignored))}"
        )


def _validate_gemini_request(request: GeminiGenerateContentRequest) -> str | None:
    """Reject malformed or unrepresentable inputs, not optional generation controls."""
    if not request.contents:
        return "contents is required and cannot be empty."

    for content in request.contents:
        if not content.parts:
            return "Each content entry must contain at least one part."
        if any(part.fileData is not None for part in content.parts):
            return "fileData is not supported; provide the data using inlineData instead."
    if request.systemInstruction and any(
        part.fileData is not None for part in request.systemInstruction.parts
    ):
        return "fileData is not supported; provide the data using inlineData instead."

    if request.cachedContent is not None:
        return "cachedContent is not supported by the Gemini Web upstream."

    if request.toolConfig and request.toolConfig.functionCallingConfig:
        call_config = request.toolConfig.functionCallingConfig
        # Only meaningful in the modes that act on it; elsewhere it is ignored, not invalid.
        if call_config.mode.upper() in {"ANY", "VALIDATED"}:
            declared_names = {
                declaration.name
                for tool in request.tools or []
                for declaration in tool.functionDeclarations
            }
            allowed_names = set(call_config.allowedFunctionNames or [])
            if unknown_names := allowed_names - declared_names:
                return (
                    f"allowedFunctionNames contains undeclared functions: {sorted(unknown_names)}"
                )

    if request.generationConfig:
        gen_cfg = request.generationConfig
        if gen_cfg.thinkingConfig and gen_cfg.thinkingConfig.thinkingLevel is not None:
            raw_level = (
                gen_cfg.thinkingConfig.thinkingLevel.strip().lower().removeprefix("thinking_level_")
            )
            allowed_levels = {choice.value for choice in ThinkingLevel}
            if raw_level not in ("", "auto") and raw_level not in allowed_levels:
                return "generationConfig.thinkingConfig.thinkingLevel must be one of: " + ", ".join(
                    choice.value for choice in ThinkingLevel
                )
        # Only `responseJsonSchema` is JSON Schema, so only it can be judged as such.
        # `responseSchema` is the OpenAPI subset, translated at use time; a gap in that
        # translation must not turn a valid Gemini request into a 400.
        if (
            gen_cfg.responseMimeType == "application/json"
            and gen_cfg.responseJsonSchema is not None
        ):
            try:
                validate_json_schema(gen_cfg.responseJsonSchema)
            except ValueError as exc:
                return str(exc)
    return None


def _gemini_response_schema(gen_cfg: GeminiGenerationConfig) -> dict[str, Any] | None:
    """The requested response schema as JSON Schema, or None if none was sent.

    A `responseSchema` whose translation is not valid JSON Schema is returned all the same:
    `_build_structured_requirement` shows it to the model without enforcing it.
    """
    if gen_cfg.responseMimeType != "application/json":
        return None

    if gen_cfg.responseJsonSchema is not None:
        return gen_cfg.responseJsonSchema

    if gen_cfg.responseSchema is None:
        return None

    return normalize_openapi_schema(gen_cfg.responseSchema)


def _gemini_structured_requirement(
    request: GeminiGenerateContentRequest,
) -> tuple[dict[str, Any] | None, StructuredOutputRequirement | None]:
    """Translate the requested response schema once, returning it with its requirement.

    The requirement is deliberately non-strict. Google's own API guarantees conformance through
    constrained decoding; Gemini Web offers no such control, so the schema can only be asked for
    in the prompt. Failing the request on a near-miss would throw away an answer the caller can
    still use, so a violation degrades to the raw text and is logged instead.
    """
    if not request.generationConfig:
        return None, None

    gen_cfg = request.generationConfig
    if gen_cfg.responseMimeType != "application/json":
        return None, None

    schema = _gemini_response_schema(gen_cfg)
    response_format = (
        {"type": "json_object"}
        if schema is None
        else {"type": "json_schema", "json_schema": {"schema": schema, "strict": False}}
    )
    requirement = _build_structured_requirement(response_format)
    return schema, requirement


def _strip_model_prefix(model: str) -> str:
    """Strip a leading 'models/' prefix if present."""
    return model[len("models/") :] if model.startswith("models/") else model


def _model_data_to_gemini_info(model_data: Any) -> GeminiModelInfo:
    """Convert internal ModelData into GeminiModelInfo."""
    return GeminiModelInfo(
        name=f"models/{model_data.id}",
        displayName=model_data.id,
        description=f"Gemini model: {model_data.id}",
        supportedGenerationMethods=["generateContent", "streamGenerateContent"],
    )


async def list_available_models_native() -> GeminiModelListResponse:
    """Return available models in Gemini API format."""
    models = await _get_available_models(GeminiClientPool())

    logger.info(f"[Gemini API] Retrieved {len(models)} models")
    if not models:
        logger.warning("[Gemini API] Model list is empty")

    gemini_models = [_model_data_to_gemini_info(m) for m in models]
    return GeminiModelListResponse(models=gemini_models)


@router.get("/v1/models/{model:path}")
async def gemini_get_model(model: str, api_key: str = Depends(verify_gemini_api_key)):
    """Get one model's info (Gemini API format)."""
    model_name = _strip_model_prefix(model)
    try:
        _resolve_model_name(GeminiClientPool(), model_name)
    except ValueError as exc:
        err = _to_gemini_error(404, str(exc), "NOT_FOUND")
        return JSONResponse(status_code=404, content=err.model_dump(mode="json"))

    all_models = await _get_available_models(GeminiClientPool())
    for m in all_models:
        if m.id == model_name:
            return _model_data_to_gemini_info(m)

    # Model exists but not listed (e.g. resolved directly from gemini-webapi constants)
    return GeminiModelInfo(
        name=f"models/{model_name}",
        displayName=model_name,
        description=f"Gemini model: {model_name}",
        supportedGenerationMethods=["generateContent", "streamGenerateContent"],
    )


@router.post("/v1/models/{model:path}:generateContent")
async def gemini_generate_content(
    model: str,
    request: GeminiGenerateContentRequest,
    raw_request: Request,
    api_key: str = Depends(verify_gemini_api_key),
    tmp_dir: Path = Depends(get_temp_dir),
):
    """Non-streaming content generation (Gemini API format)."""
    model_name = _strip_model_prefix(model)

    try:
        model_obj = _resolve_model_name(GeminiClientPool(), model_name)
    except ValueError as exc:
        err = _to_gemini_error(400, str(exc), "INVALID_ARGUMENT")
        return JSONResponse(status_code=400, content=err.model_dump(mode="json"))

    if validation_error := _validate_gemini_request(request):
        err = _to_gemini_error(400, validation_error, "INVALID_ARGUMENT")
        return JSONResponse(status_code=400, content=err.model_dump(mode="json"))
    response_schema, structured_requirement = _gemini_structured_requirement(request)
    _log_ignored_gemini_options(request, response_schema)

    messages = _gemini_contents_to_messages(request.contents, request.systemInstruction)

    internal_tools, tool_choice = _gemini_tools_to_internal(request.tools, request.toolConfig)

    extra_instr = [structured_requirement.instruction] if structured_requirement else None

    msgs = _prepare_messages_for_model(messages, internal_tools, tool_choice, extra_instr)

    pool, db = GeminiClientPool(), LMDBConversationStore()
    use_temporary = _use_temporary_chat_mode()
    needs_upload = _requires_upload(msgs, use_temporary)
    session, client, remain, stored_conv = await _find_reusable_session(
        db,
        pool,
        model_obj,
        msgs,
        temporary=use_temporary,
        require_account=needs_upload,
    )

    sent_prepared = msgs
    if session:
        if not remain:
            err = _to_gemini_error(400, "No new messages to send.", "INVALID_ARGUMENT")
            return JSONResponse(status_code=400, content=err.model_dump(mode="json"))

        input_msgs = _prepare_messages_for_model(
            remain, internal_tools, tool_choice, extra_instr, False
        )
        sent_prepared = input_msgs
        to_send = input_msgs
        logger.debug(
            f"[Gemini API] Reusing session {reprlib.repr(session.metadata)}"
            f" - sending {len(input_msgs)} message(s)."
        )
    else:
        try:
            client = await pool.acquire(require_account=needs_upload)
            session = client.start_chat(model=client.usable_model(model_obj))
        except Exception as e:
            logger.exception("[Gemini API] Failed to prepare session")
            err = _to_gemini_error(503, str(e), "UNAVAILABLE")
            return JSONResponse(status_code=503, content=err.model_dump(mode="json"))
        to_send = msgs

    try:
        m_input, files = await GeminiClientWrapper.process_conversation(to_send, tmp_dir)
    except ValueError as exc:
        err = _to_gemini_error(400, str(exc), "INVALID_ARGUMENT")
        return JSONResponse(status_code=400, content=err.model_dump(mode="json"))
    except Exception as exc:
        logger.exception("[Gemini API] Failed to prepare conversation")
        err = _to_gemini_error(503, str(exc), "UNAVAILABLE")
        return JSONResponse(status_code=503, content=err.model_dump(mode="json"))

    try:
        assert session is not None
        assert client is not None
        logger.debug(
            f"[Gemini API] Client: {client.id}, input len: {len(m_input)}, files: {len(files)}"
        )
        resp, session, client, prepared_used = await _send_with_internal_fallback(
            pool=pool,
            db=db,
            resolved_model=model_obj,
            session=session,
            client=client,
            current_input=m_input,
            files=cast("list[Path | str | io.BytesIO]", files),
            full_prepared_messages=msgs,
            prepared_messages=sent_prepared,
            stored_conversation=stored_conv,
            tmp_dir=tmp_dir,
            stream=False,
            temporary=use_temporary,
            thinking_level=_gemini_thinking_level(request),
        )
    except Exception as e:
        logger.exception("[Gemini API] Gemini call failed")
        err = _to_gemini_error(502, str(e), "INTERNAL")
        return JSONResponse(status_code=502, content=err.model_dump(mode="json"))

    try:
        assert isinstance(resp, ModelOutput)
        thoughts = normalize_llm_text(resp.thoughts or "")
        raw_clean = normalize_llm_text(resp.text or "")
    except Exception:
        logger.exception("[Gemini API] Output parsing failed")
        err = _to_gemini_error(502, "Malformed response.", "INTERNAL")
        return JSONResponse(status_code=502, content=err.model_dump(mode="json"))

    try:
        thoughts, visible_output, storage_output, tool_calls = process_llm_output(
            thoughts, raw_clean, structured_requirement, internal_tools or (), tool_choice
        )
    except StructuredOutputValidationError as exc:
        err = _to_gemini_error(502, str(exc), "INTERNAL")
        return JSONResponse(status_code=502, content=err.model_dump(mode="json"))
    except ToolCallValidationError as exc:
        err = _to_gemini_error(502, str(exc), "INTERNAL")
        return JSONResponse(status_code=502, content=err.model_dump(mode="json"))
    if choice_error := _tool_choice_failure(tool_choice, tool_calls):
        err = _to_gemini_error(502, choice_error, "INTERNAL")
        return JSONResponse(status_code=502, content=err.model_dump(mode="json"))

    # Images: collect Gemini images → inlineData parts + file items for LMDB persistence
    images: list[GeminiInlineData] = []
    image_parts: list[GeminiPart] = []
    seen_hashes: set[str] = set()
    image_store = get_media_store_dir()
    for image in resp.images or []:
        try:
            b64_str, _w, _h, fname, file_hash = await _image_to_base64(image, image_store)
            if file_hash in seen_hashes:
                (image_store / fname).unlink(missing_ok=True)
                continue
            seen_hashes.add(file_hash)
            suffix = Path(fname).suffix.lower()
            mime_map = {
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".webp": "image/webp",
                ".gif": "image/gif",
            }
            mime_type = mime_map.get(suffix, "image/png")
            inline = GeminiInlineData(mimeType=mime_type, data=b64_str)
            images.append(inline)
            image_parts.append(GeminiPart(inlineData=inline))
        except Exception as exc:
            logger.warning(f"[Gemini API] Failed to process image: {exc}")

    usage_tuple = calculate_usage(prepared_used, visible_output, tool_calls, thoughts)

    _persist_conversation(
        db,
        model_obj,
        client,
        session.metadata,
        msgs,
        _stored_reply(storage_output, images),
        tool_calls,
    )

    # Unset fields are left out, as Google does and as the streaming route already did.
    return dump_model(
        _to_gemini_response(
            visible_output, tool_calls, thoughts, usage_tuple, model_name, image_parts
        )
    )


@router.post("/v1/models/{model:path}:streamGenerateContent")
async def gemini_stream_generate_content(
    model: str,
    request: GeminiGenerateContentRequest,
    raw_request: Request,
    api_key: str = Depends(verify_gemini_api_key),
    tmp_dir: Path = Depends(get_temp_dir),
):
    """Streaming content generation (Gemini API format, SSE)."""
    model_name = _strip_model_prefix(model)

    try:
        model_obj = _resolve_model_name(GeminiClientPool(), model_name)
    except ValueError as exc:
        err = _to_gemini_error(400, str(exc), "INVALID_ARGUMENT")
        return JSONResponse(status_code=400, content=err.model_dump(mode="json"))

    if validation_error := _validate_gemini_request(request):
        err = _to_gemini_error(400, validation_error, "INVALID_ARGUMENT")
        return JSONResponse(status_code=400, content=err.model_dump(mode="json"))
    response_schema, structured_requirement = _gemini_structured_requirement(request)
    _log_ignored_gemini_options(request, response_schema)

    messages = _gemini_contents_to_messages(request.contents, request.systemInstruction)
    internal_tools, tool_choice = _gemini_tools_to_internal(request.tools, request.toolConfig)

    extra_instr = [structured_requirement.instruction] if structured_requirement else None
    msgs = _prepare_messages_for_model(messages, internal_tools, tool_choice, extra_instr)

    pool, db = GeminiClientPool(), LMDBConversationStore()
    use_temporary = _use_temporary_chat_mode()
    needs_upload = _requires_upload(msgs, use_temporary)
    session, client, remain, stored_conv = await _find_reusable_session(
        db,
        pool,
        model_obj,
        msgs,
        temporary=use_temporary,
        require_account=needs_upload,
    )

    sent_prepared = msgs
    if session:
        if not remain:
            err = _to_gemini_error(400, "No new messages to send.", "INVALID_ARGUMENT")
            return JSONResponse(status_code=400, content=err.model_dump(mode="json"))

        input_msgs = _prepare_messages_for_model(
            remain, internal_tools, tool_choice, extra_instr, False
        )
        sent_prepared = input_msgs
        to_send = input_msgs
    else:
        try:
            client = await pool.acquire(require_account=needs_upload)
            session = client.start_chat(model=client.usable_model(model_obj))
        except Exception as e:
            logger.exception("[Gemini API] Failed to prepare streaming session")
            err = _to_gemini_error(503, str(e), "UNAVAILABLE")
            return JSONResponse(status_code=503, content=err.model_dump(mode="json"))
        to_send = msgs

    try:
        m_input, files = await GeminiClientWrapper.process_conversation(to_send, tmp_dir)
    except ValueError as exc:
        err = _to_gemini_error(400, str(exc), "INVALID_ARGUMENT")
        return JSONResponse(status_code=400, content=err.model_dump(mode="json"))
    except Exception as exc:
        logger.exception("[Gemini API] Failed to prepare conversation")
        err = _to_gemini_error(503, str(exc), "UNAVAILABLE")
        return JSONResponse(status_code=503, content=err.model_dump(mode="json"))

    try:
        assert session is not None
        assert client is not None
        generator, session, client, prepared_used = await _send_with_internal_fallback(
            pool=pool,
            db=db,
            resolved_model=model_obj,
            session=session,
            client=client,
            current_input=m_input,
            files=cast("list[Path | str | io.BytesIO]", files),
            full_prepared_messages=msgs,
            prepared_messages=sent_prepared,
            stored_conversation=stored_conv,
            tmp_dir=tmp_dir,
            stream=True,
            temporary=use_temporary,
            thinking_level=_gemini_thinking_level(request),
        )
    except Exception as e:
        logger.exception("[Gemini API] Gemini streaming call failed")
        err = _to_gemini_error(502, str(e), "INTERNAL")
        return JSONResponse(status_code=502, content=err.model_dump(mode="json"))

    return _create_gemini_streaming_response(
        generator=generator,
        model_name=model_name,
        messages=msgs,
        original_messages=messages,
        db=db,
        resolved_model=model_obj,
        client_wrapper=client,
        session=session,
        tool_choice=tool_choice,
        tools=internal_tools or (),
        structured_requirement=structured_requirement,
        base_url=str(raw_request.base_url).rstrip("/"),
        prepared=prepared_used,
    )


def _create_gemini_streaming_response(
    generator,
    model_name: str,
    messages: list[AppMessage],
    original_messages: list[AppMessage],
    db: LMDBConversationStore,
    resolved_model: str,
    client_wrapper: GeminiClientWrapper,
    session,
    tool_choice: Literal["none", "auto", "required"] | ToolChoiceFunction | None,
    structured_requirement=None,
    base_url: str = "",
    tools: Sequence[Any] | None = None,
    prepared: list[AppMessage] | None = None,
) -> StreamingResponse:
    """Create a Gemini-format SSE streaming response."""

    async def generate_stream():
        full_thoughts, full_text = "", ""
        last_chunk: ModelOutput | None = None
        all_images: list[Any] = []  # images from all chunks (url-deduped)
        seen_image_urls: set[str] = set()
        suppressor = StreamingOutputFilter()

        try:
            async for chunk in generator:
                last_chunk = chunk

                if chunk.images:
                    for img in chunk.images:
                        if img.url not in seen_image_urls:
                            all_images.append(img)
                            seen_image_urls.add(img.url)

                if t_delta := chunk.thoughts_delta:
                    full_thoughts += t_delta
                    think_resp = GeminiGenerateContentResponse(
                        candidates=[
                            GeminiCandidate(
                                content=GeminiContent(
                                    role="model",
                                    parts=[GeminiPart(text=t_delta, thought=True)],
                                ),
                                index=0,
                            )
                        ],
                    )
                    payload = think_resp.model_dump(mode="json", exclude_none=True)
                    yield f"data: {msgspec.json.encode(payload).decode('utf-8')}\n\n"

                if text_delta := chunk.text_delta:
                    full_text += text_delta
                    if not structured_requirement and (
                        visible_delta := suppressor.process(text_delta)
                    ):
                        chunk_resp = GeminiGenerateContentResponse(
                            candidates=[
                                GeminiCandidate(
                                    content=GeminiContent(
                                        role="model",
                                        parts=[GeminiPart(text=visible_delta)],
                                    ),
                                    index=0,
                                )
                            ],
                        )
                        payload = chunk_resp.model_dump(mode="json", exclude_none=True)
                        yield f"data: {msgspec.json.encode(payload).decode('utf-8')}\n\n"

        except Exception as e:
            logger.exception(f"[Gemini API] Streaming error: {e}")
            err_resp = _to_gemini_error(500, "Streaming error occurred.", "INTERNAL")
            err_payload = msgspec.json.encode(err_resp.model_dump(mode="json")).decode("utf-8")
            yield f"data: {err_payload}\n\n"
            return

        # Use the final chunk's full text if available
        if last_chunk is not None:
            if last_chunk.text:
                full_text = last_chunk.text
            if last_chunk.thoughts:
                full_thoughts = last_chunk.thoughts

        if not structured_requirement and (remaining_text := suppressor.flush()):
            chunk_resp = GeminiGenerateContentResponse(
                candidates=[
                    GeminiCandidate(
                        content=GeminiContent(
                            role="model",
                            parts=[GeminiPart(text=remaining_text)],
                        ),
                        index=0,
                    )
                ],
            )
            payload = chunk_resp.model_dump(mode="json", exclude_none=True)
            yield f"data: {msgspec.json.encode(payload).decode('utf-8')}\n\n"

        # --- post-processing: protective layer so the SSE tail survives errors ---
        # The two expected failures are reported with their own message and status, matching the
        # non-streaming route; only genuinely unexpected errors fall through to the catch-all,
        # which cannot say anything more useful than that something broke.
        try:
            _thoughts, visible_output, storage_output, tool_calls = process_llm_output(
                full_thoughts, full_text, structured_requirement, tools, tool_choice
            )
        except StructuredOutputValidationError as exc:
            logger.warning(f"[Gemini API] Structured output rejected mid-stream: {exc}")
            err_resp = _to_gemini_error(502, str(exc), "INTERNAL")
            err_payload = msgspec.json.encode(err_resp.model_dump(mode="json")).decode("utf-8")
            yield f"data: {err_payload}\n\n"
            return
        except ToolCallValidationError as exc:
            logger.warning(f"[Gemini API] Tool call rejected mid-stream: {exc}")
            err_resp = _to_gemini_error(502, str(exc), "INTERNAL")
            err_payload = msgspec.json.encode(err_resp.model_dump(mode="json")).decode("utf-8")
            yield f"data: {err_payload}\n\n"
            return

        if choice_error := _tool_choice_failure(tool_choice, tool_calls):
            logger.warning(f"[Gemini API] Forced tool choice unmet mid-stream: {choice_error}")
            err_resp = _to_gemini_error(502, choice_error, "INTERNAL")
            err_payload = msgspec.json.encode(err_resp.model_dump(mode="json")).decode("utf-8")
            yield f"data: {err_payload}\n\n"
            return

        try:
            if structured_requirement and visible_output:
                structured_chunk = GeminiGenerateContentResponse(
                    candidates=[
                        GeminiCandidate(
                            content=GeminiContent(
                                role="model",
                                parts=[GeminiPart(text=visible_output)],
                            ),
                            index=0,
                        )
                    ],
                )
                payload = structured_chunk.model_dump(mode="json", exclude_none=True)
                yield f"data: {msgspec.json.encode(payload).decode('utf-8')}\n\n"

            image_store = get_media_store_dir()
            seen_hashes: set[str] = set()
            images: list[GeminiInlineData] = []
            for image in all_images:
                try:
                    b64_str, _w, _h, fname, file_hash = await _image_to_base64(image, image_store)
                    if file_hash in seen_hashes:
                        (image_store / fname).unlink(missing_ok=True)
                        continue
                    seen_hashes.add(file_hash)
                    suffix = Path(fname).suffix.lower()
                    mime_map = {
                        ".png": "image/png",
                        ".jpg": "image/jpeg",
                        ".jpeg": "image/jpeg",
                        ".webp": "image/webp",
                        ".gif": "image/gif",
                    }
                    mime_type = mime_map.get(suffix, "image/png")
                    inline = GeminiInlineData(mimeType=mime_type, data=b64_str)
                    img_chunk = GeminiGenerateContentResponse(
                        candidates=[
                            GeminiCandidate(
                                content=GeminiContent(
                                    role="model",
                                    parts=[GeminiPart(inlineData=inline)],
                                ),
                                index=0,
                            )
                        ],
                    )
                    payload = img_chunk.model_dump(mode="json", exclude_none=True)
                    yield f"data: {msgspec.json.encode(payload).decode('utf-8')}\n\n"
                    images.append(inline)
                except Exception as exc:
                    logger.warning(f"[Gemini API] Failed to process streaming image: {exc}")
            # Final chunk (finishReason + usageMetadata)
            usage_tuple = calculate_usage(
                prepared if prepared is not None else original_messages,
                visible_output,
                tool_calls,
                _thoughts,
            )
            p_tok, c_tok, t_tok, r_tok = usage_tuple

            final_parts: list[GeminiPart] = []
            if tool_calls:
                for tc in tool_calls:
                    tc_any: Any = tc
                    fn = (
                        tc_any.function
                        if hasattr(tc_any, "function")
                        else tc_any.get("function", {})
                    )
                    fn_name = fn.name if hasattr(fn, "name") else fn.get("name", "")
                    fn_args_raw = (
                        fn.arguments if hasattr(fn, "arguments") else fn.get("arguments", "{}")
                    )
                    try:
                        fn_args = (
                            msgspec.json.decode(fn_args_raw)
                            if isinstance(fn_args_raw, str)
                            else fn_args_raw
                        )
                    except msgspec.DecodeError:
                        fn_args = {}
                    final_parts.append(
                        GeminiPart(functionCall=GeminiFunctionCall(name=fn_name, args=fn_args))
                    )

            final_resp = GeminiGenerateContentResponse(
                candidates=[
                    GeminiCandidate(
                        # Google's SDKs drop a whole turn from the chat history when any chunk
                        # of it comes without content.
                        content=GeminiContent(
                            role="model", parts=final_parts or [GeminiPart(text="")]
                        ),
                        finishReason="STOP",
                        index=0,
                    )
                ],
                usageMetadata=GeminiUsageMetadata(
                    promptTokenCount=p_tok,
                    candidatesTokenCount=c_tok - r_tok,
                    totalTokenCount=t_tok,
                    thoughtsTokenCount=r_tok if r_tok > 0 else None,
                ),
                modelVersion=model_name,
            )
            payload = final_resp.model_dump(mode="json", exclude_none=True)
            yield f"data: {msgspec.json.encode(payload).decode('utf-8')}\n\n"

            _persist_conversation(
                db,
                resolved_model,
                client_wrapper,
                session.metadata,
                messages,
                _stored_reply(storage_output, images),
                tool_calls,
            )
        except Exception as exc:
            logger.exception(f"[Gemini API] Post-processing error: {exc}")
            err_resp = _to_gemini_error(500, "Post-processing error.", "INTERNAL")
            err_payload = msgspec.json.encode(err_resp.model_dump(mode="json")).decode("utf-8")
            yield f"data: {err_payload}\n\n"

    return StreamingResponse(
        generate_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
