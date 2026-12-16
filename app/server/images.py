"""OpenAI-compatible Image Generation router (/v1/images/generations)."""

import base64
import time
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.server.chat import _resolve_model_name, _send_options
from app.server.middleware import (
    get_media_store_dir,
    get_media_token,
    get_temp_dir,
    verify_api_key,
)
from app.services import GeminiClientPool
from app.utils.helper import resolve_image_aspect_ratio

router = APIRouter()

# Aspect ratios offered by Gemini's live image creation tool.
VALID_ASPECT_RATIOS = ("1:1", "9:16", "3:4", "4:3", "16:9")


class CreateImageRequest(BaseModel):
    """Request payload for image generation."""

    prompt: str = Field(..., max_length=32000, description="Prompt text for image generation")
    model: str | None = Field(
        default=None,
        description=(
            "Model identifier. Omit it to use each Gemini account's own default model, "
            "which is always available on that account's tier."
        ),
    )
    n: int | None = Field(default=1, ge=1, le=10, description="Number of images to generate")
    size: str | None = Field(
        default="1:1",
        description=(
            "Aspect ratio or resolution: 1:1, 16:9, 9:16, 4:3, 3:4, or standard OpenAI sizes"
        ),
    )
    response_format: Literal["url", "b64_json"] | None = Field(
        default="b64_json",
        description="The format in which the generated images are returned",
    )
    quality: Literal["standard", "hd", "1k", "2k", "4k", "auto"] | None = Field(
        default="auto",
        description="Image resolution/quality preference",
    )
    style: Literal["vivid", "natural"] | None = Field(default=None)
    user: str | None = Field(default=None)


class ImageData(BaseModel):
    """Generated image object in OpenAI-compatible response format."""

    b64_json: str | None = None
    url: str | None = None
    revised_prompt: str | None = None


class ImagesResponse(BaseModel):
    """OpenAI-compatible Images response."""

    created: int = Field(default_factory=lambda: int(time.time()))
    data: list[ImageData] = Field(default_factory=list)


def _resolve_aspect_ratio(size: str | None) -> str | None:
    """Map user-provided size or OpenAI resolution string to a live tool aspect ratio."""
    return resolve_image_aspect_ratio(size)


@router.post(
    "/v1/images/generations",
    response_model=ImagesResponse,
    response_model_exclude_none=True,
    tags=["Images"],
)
async def create_image(
    request: CreateImageRequest,
    raw_request: Request,
    api_key: str = Depends(verify_api_key),
    tmp_dir: Path = Depends(get_temp_dir),
):
    """Handle OpenAI-compatible Image Generation API requests."""
    pool = GeminiClientPool()
    # Only resolve a model the client explicitly asked for; an unresolvable name is a client
    # error, never a reason to silently switch models. When no model is given, leave it
    # unspecified and let each account answer with its own default, which its tier can serve.
    resolved_model: str | None = None
    if request.model:
        try:
            resolved_model = _resolve_model_name(pool, request.model)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    try:
        wrapper = await pool.acquire(require_account=True)
        session = wrapper.start_chat(model=wrapper.usable_model(resolved_model))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Failed to acquire Gemini client: {e}",
        ) from e

    prompt_clean = request.prompt.strip()
    prompt_lower = prompt_clean.lower()

    # This endpoint always generates an image (OpenAI semantics: the prompt is the image
    # description), so the live image tool flag turns the request into an image generation.
    generation_prompt = prompt_clean

    # Optional resolution preference (1k, 2k, 4k) without polluting artistic style
    if request.quality in ("1k", "2k", "4k") and request.quality not in prompt_lower:
        generation_prompt = f"{generation_prompt} in {request.quality} resolution"

    # OpenAI standard style param (only if explicitly requested by client)
    if request.style == "vivid" and "vivid" not in prompt_lower:
        generation_prompt = f"{generation_prompt}, vivid style"
    elif request.style == "natural" and "natural" not in prompt_lower:
        generation_prompt = f"{generation_prompt}, natural style"

    ar = _resolve_aspect_ratio(request.size)
    image_options = {"aspect_ratio": ar} if ar else None
    send_options = _send_options(tool="image", image_options=image_options)

    try:
        resp = await session.send_message(generation_prompt, **send_options)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Gemini API error during generation: {e}",
        ) from e

    images = resp.images or []
    if not images:
        fallback_text = (resp.text.strip()[:200]) if resp.text else ""
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"The model did not return a generated image. Response text: {fallback_text}",
        )

    base_url = str(raw_request.base_url)
    media_store = get_media_store_dir()
    image_data_list: list[ImageData] = []

    # Internal curl_cffi session for downloading image bytes
    http_session = getattr(wrapper, "client", None)

    for img in images[: (request.n or 1)]:
        try:
            saved_path = await img.save(path=str(media_store), client=http_session)
            if not saved_path:
                continue

            saved_file = Path(saved_path)
            fname = saved_file.name
            raw_bytes = saved_file.read_bytes()

            if request.response_format == "url":
                token = get_media_token(fname)
                img_url = f"{base_url}media/{fname}?token={token}"
                image_data_list.append(ImageData(url=img_url, revised_prompt=generation_prompt))
            else:
                b64_str = base64.b64encode(raw_bytes).decode("utf-8")
                image_data_list.append(
                    ImageData(b64_json=b64_str, revised_prompt=generation_prompt)
                )
        except Exception:
            if getattr(img, "url", None):
                image_data_list.append(ImageData(url=img.url, revised_prompt=generation_prompt))

    if not image_data_list:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to persist or retrieve generated image data",
        )

    return ImagesResponse(created=int(time.time()), data=image_data_list)
