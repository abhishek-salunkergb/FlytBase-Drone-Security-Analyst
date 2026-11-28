"""Vision-Language Model (VLM) client with explicit timeouts and failure handling."""

from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import cv2
import numpy as np


@dataclass(slots=True)
class VLMResult:
    """Structured outcome from describing a single video frame."""

    status: str  # "ok", "unavailable", "error"
    description: str | None = None
    objects: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    provider: str = "none"
    model: str = ""


class VLMClient(Protocol):
    """Protocol for pluggable VLM frame describers."""

    def describe_frame(self, frame: np.ndarray, context: str = "") -> VLMResult: ...


_VLM_PROMPT = (
    "You are analyzing a drone security camera frame. Describe only what is visibly "
    "present in concise security terms. Return valid JSON with keys: "
    '"description" (1-2 sentences) and "objects" (list of {"class_name", "descriptor", "confidence"}). '
    "Do not invent objects not clearly visible."
)


def _encode_jpeg_bytes(frame: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Failed to JPEG-encode frame for VLM analysis")
    return encoded.tobytes()


def _extract_vlm_payload(payload: Any, fallback_text: str) -> tuple[str, list[dict[str, Any]]] | None:
    if not isinstance(payload, dict):
        return None
    desc = str(payload.get("description", "")).strip() or fallback_text
    objs = payload.get("objects", [])
    valid_objs = [o for o in objs if isinstance(o, dict)] if isinstance(objs, list) else []
    return desc, valid_objs


def _parse_vlm_json(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse plain JSON, fenced JSON (including after prose), or inline JSON objects."""
    cleaned = text.strip()
    candidates: list[str] = [cleaned]
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if fence_match:
        candidates.insert(0, fence_match.group(1).strip())

    for candidate in candidates:
        try:
            parsed = _extract_vlm_payload(json.loads(candidate), cleaned)
            if parsed is not None:
                return parsed
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(cleaned, idx)
            parsed = _extract_vlm_payload(payload, cleaned)
            if parsed is not None:
                return parsed
        except json.JSONDecodeError:
            continue

    return cleaned, []


class UnavailableVLMClient:
    """Explicit offline/unconfigured VLM stub that reports unavailability honestly."""

    def __init__(self, reason: str = "No VLM provider configured") -> None:
        self.reason = reason

    def describe_frame(self, frame: np.ndarray, context: str = "") -> VLMResult:
        return VLMResult(status="unavailable", error=self.reason, provider="none")


class GeminiVLMClient:
    """Google Gemini multimodal frame describer via `google-genai`."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        timeout_seconds: float = 20.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds

    def describe_frame(self, frame: np.ndarray, context: str = "") -> VLMResult:
        try:
            from google import genai
            from google.genai import types

            jpeg_bytes = _encode_jpeg_bytes(frame)
            client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=int(self.timeout_seconds * 1000)),
            )
            prompt = f"{_VLM_PROMPT}\nContext: {context}" if context else _VLM_PROMPT
            resp = client.models.generate_content(
                model=self.model,
                contents=[
                    types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                    prompt,
                ],
            )
            text = getattr(resp, "text", "") or ""
            if not text.strip():
                return VLMResult(
                    status="error",
                    error="Gemini returned an empty response",
                    provider="gemini",
                    model=self.model,
                )
            desc, objs = _parse_vlm_json(text)
            return VLMResult(
                status="ok",
                description=desc,
                objects=objs,
                provider="gemini",
                model=self.model,
            )
        except Exception as exc:
            return VLMResult(
                status="unavailable",
                error=f"Gemini VLM failed: {exc}",
                provider="gemini",
                model=self.model,
            )


class OpenAIVLMClient:
    """OpenAI-compatible multimodal frame describer."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
        timeout_seconds: float = 20.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds

    def describe_frame(self, frame: np.ndarray, context: str = "") -> VLMResult:
        try:
            from openai import OpenAI

            b64 = base64.b64encode(_encode_jpeg_bytes(frame)).decode("ascii")
            client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url or None,
                timeout=self.timeout_seconds,
            )
            prompt = f"{_VLM_PROMPT}\nContext: {context}" if context else _VLM_PROMPT
            resp = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                            },
                        ],
                    }
                ],
                max_tokens=300,
            )
            text = (resp.choices[0].message.content or "").strip()
            if not text:
                return VLMResult(
                    status="error",
                    error="OpenAI VLM returned empty content",
                    provider="openai",
                    model=self.model,
                )
            desc, objs = _parse_vlm_json(text)
            return VLMResult(
                status="ok",
                description=desc,
                objects=objs,
                provider="openai",
                model=self.model,
            )
        except Exception as exc:
            return VLMResult(
                status="unavailable",
                error=f"OpenAI VLM failed: {exc}",
                provider="openai",
                model=self.model,
            )


def get_vlm_provider_status(provider: str | None = None) -> tuple[str, bool, str]:
    """Return `(normalized_provider, is_configured, status_reason)` without exposing secrets."""
    chosen = (provider if provider is not None else os.getenv("VLM_PROVIDER", "none")).strip().lower()
    if chosen in {"", "none", "off", "disabled"}:
        return "none", False, "VLM provider is set to 'none' (offline/CV-only mode)"
    if chosen == "gemini":
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        if not key.strip():
            return "gemini", False, "GEMINI_API_KEY / GOOGLE_API_KEY is not set"
        return "gemini", True, "Gemini VLM configured"
    if chosen == "openai":
        key = os.getenv("OPENAI_API_KEY") or ""
        if not key.strip():
            return "openai", False, "OPENAI_API_KEY is not set"
        return "openai", True, "OpenAI VLM configured"
    return chosen, False, f"Unsupported VLM_PROVIDER '{chosen}'"


def build_vlm_client(provider: str | None = None, model: str | None = None) -> VLMClient:
    """Create a VLM client from arguments or environment variables."""
    chosen, configured, reason = get_vlm_provider_status(provider)
    if not configured:
        return UnavailableVLMClient(reason)

    if chosen == "gemini":
        key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        return GeminiVLMClient(
            api_key=key,
            model=model or os.getenv("VLM_MODEL", "gemini-2.5-flash"),
        )

    if chosen == "openai":
        key = (os.getenv("OPENAI_API_KEY") or "").strip()
        return OpenAIVLMClient(
            api_key=key,
            model=model or os.getenv("VLM_MODEL", "gpt-4o-mini"),
            base_url=os.getenv("OPENAI_BASE_URL") or None,
        )

    return UnavailableVLMClient(reason)
