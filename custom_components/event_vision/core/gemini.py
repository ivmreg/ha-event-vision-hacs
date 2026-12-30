"""Direct Gemini REST API adapter for event_vision.

Features:
- Pure Python (zero Home Assistant dependencies)
- Direct Gemini REST generateContent (v1beta) using x-goog-api-key header
- Host validation (strictly generativelanguage.googleapis.com)
- API key secrecy (never logged, never in URL, never in exceptions)
- Structured JSON schema enforcement with bounded types and lengths
- Retryable status classification (429, 5xx, timeouts) vs permanent (400, 401, 403, schema errors)
- Generic prompt describing media only; zero source payload or private context
"""

from __future__ import annotations

import base64
import email.utils
import json
import logging
import math
import re
import time
import urllib.parse
from datetime import UTC
from typing import Any

import aiohttp

from ..const import (
    DEFAULT_FUSION_MAX_OUTPUT_TOKENS,
    DEFAULT_FUSION_PROMPT,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MEDIA_RESOLUTION,
    DEFAULT_MODEL,
    DEFAULT_TEMPERATURE,
    GENERIC_MEDIA_PROMPT,
    MAX_FUSION_PROMPT_INSTRUCTIONS_LEN,
    MAX_OBJECT_LEN,
    MAX_OBJECTS,
    MAX_PROMPT_INSTRUCTIONS_LEN,
    MAX_RETRY_AFTER_SECONDS,
    MAX_SUMMARY_LEN,
)
from .activity_details import (
    ACTIVITY_DETAILS_PROMPT,
    activity_details_schema,
    parse_activity_details,
)
from .models import (
    AnalysisError,
    AnalysisResult,
    ExtractedFrame,
    FusionResult,
    FusionViewInput,
    GeminiKeyError,
    GeminiSchemaError,
    utc_now,
)

_LOGGER = logging.getLogger(__name__)


def parse_retry_after(
    header_val: str | None, max_delay: float = MAX_RETRY_AFTER_SECONDS
) -> float | None:
    """Parse HTTP Retry-After header (seconds or HTTP-date) into bounded numeric delay in seconds.

    Validates max_delay is a finite non-negative number capped by MAX_RETRY_AFTER_SECONDS.
    Returns None if header is absent, empty, or unparseable.
    Never logs headers or response bodies.
    Guarantees result is finite, non-negative, and <= effective max_delay.
    """
    if isinstance(max_delay, bool) or not isinstance(max_delay, (int, float)):
        raise ValueError("max_delay must be a finite non-negative number")
    max_cap = float(max_delay)
    if math.isnan(max_cap) or not math.isfinite(max_cap) or max_cap < 0.0:
        raise ValueError("max_delay must be a finite non-negative number")
    effective_max = min(max_cap, float(MAX_RETRY_AFTER_SECONDS))

    if header_val is None or not isinstance(header_val, str):
        return None
    val = header_val.strip().strip('"')
    if not val:
        return None

    # 1. Try integer/float seconds
    try:
        delay = float(val)
        if math.isnan(delay) or not math.isfinite(delay):
            return None
        if delay < 0.0:
            return 0.0
        parsed = min(delay, effective_max)
        _LOGGER.debug("Parsed numeric Retry-After delay: %.2fs (capped to %.2fs)", delay, parsed)
        return parsed
    except (ValueError, OverflowError):
        pass

    # 2. Try HTTP-date format (RFC 7231 / RFC 9110)
    try:
        dt = email.utils.parsedate_to_datetime(val)
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            now = utc_now()
            diff = (dt - now).total_seconds()
            if not math.isfinite(diff) or math.isnan(diff):
                return None
            if diff < 0.0:
                return 0.0
            parsed = min(diff, effective_max)
            _LOGGER.debug(
                "Parsed HTTP-date Retry-After delay: %.2fs (capped to %.2fs)", diff, parsed
            )
            return parsed
    except Exception:
        pass

    return None


GEMINI_HOST = "generativelanguage.googleapis.com"


def _supports_thinking_budget_zero(model_name: str) -> bool:
    """Return True for Gemini models known to accept thinkingConfig.thinkingBudget=0.

    Explicitly avoids older 2.0/1.5 generations that reject thinkingConfig with 400.
    """
    m = (model_name or "").strip().lower()
    if m.startswith("models/"):
        m = m[len("models/") :]
    if m.startswith("gemini-2.5-flash"):
        return True
    if m.startswith("gemini-3") and "flash" in m:
        # Gemini 3 / 3.1 / 3.5 Flash and Flash-Lite checkpoints accept
        # thinkingBudget=0 (verified live on gemini-3.5-flash-lite:
        # thoughtsTokenCount stays 0). Pinned names must be listed here,
        # not just the rolling -latest aliases, or pinning the model
        # would silently lose thinking suppression.
        return True
    return m in (
        "gemini-flash-lite-latest",
        "gemini-flash-latest",
    )


class GeminiUsageStats:
    """Cumulative session telemetry for Gemini API calls (privacy-safe aggregates only)."""

    def __init__(self) -> None:
        self.calls_total = 0
        self.calls_succeeded = 0
        self.calls_failed = 0
        self.calls_retried_without_thinking = 0
        self.calls_retried_without_media_resolution = 0
        self.prompt_tokens = 0
        self.candidates_tokens = 0
        self.thoughts_tokens = 0
        self.cached_tokens = 0
        self.total_tokens = 0
        self.total_latency_seconds = 0.0
        self.bytes_uploaded = 0

    def record_success(
        self,
        *,
        latency_seconds: float,
        bytes_uploaded: int,
        usage: dict[str, Any] | None,
    ) -> None:
        self.calls_total += 1
        self.calls_succeeded += 1
        self.total_latency_seconds += max(0.0, float(latency_seconds))
        self.bytes_uploaded += max(0, int(bytes_uploaded))
        if isinstance(usage, dict):
            self.prompt_tokens += int(usage.get("promptTokenCount") or 0)
            self.candidates_tokens += int(usage.get("candidatesTokenCount") or 0)
            self.thoughts_tokens += int(usage.get("thoughtsTokenCount") or 0)
            self.cached_tokens += int(usage.get("cachedContentTokenCount") or 0)
            self.total_tokens += int(usage.get("totalTokenCount") or 0)

    def record_failure(self, *, latency_seconds: float, bytes_uploaded: int) -> None:
        self.calls_total += 1
        self.calls_failed += 1
        self.total_latency_seconds += max(0.0, float(latency_seconds))
        self.bytes_uploaded += max(0, int(bytes_uploaded))

    def snapshot(self) -> dict[str, Any]:
        avg_latency = (
            round(self.total_latency_seconds / self.calls_total, 2) if self.calls_total else 0.0
        )
        avg_prompt = (
            round(self.prompt_tokens / self.calls_succeeded, 1) if self.calls_succeeded else 0.0
        )
        avg_total = (
            round(self.total_tokens / self.calls_succeeded, 1) if self.calls_succeeded else 0.0
        )
        avg_upload_kb = (
            round((self.bytes_uploaded / self.calls_total) / 1024.0, 1) if self.calls_total else 0.0
        )
        return {
            "calls_total": self.calls_total,
            "calls_succeeded": self.calls_succeeded,
            "calls_failed": self.calls_failed,
            "calls_retried_without_thinking": self.calls_retried_without_thinking,
            "calls_retried_without_media_resolution": self.calls_retried_without_media_resolution,
            "prompt_tokens": self.prompt_tokens,
            "candidates_tokens": self.candidates_tokens,
            "thoughts_tokens": self.thoughts_tokens,
            "cached_tokens": self.cached_tokens,
            "total_tokens": self.total_tokens,
            "avg_prompt_tokens": avg_prompt,
            "avg_total_tokens": avg_total,
            "avg_latency_seconds": avg_latency,
            "bytes_uploaded": self.bytes_uploaded,
            "avg_upload_kb": avg_upload_kb,
        }

# Regex patterns to detect disallowed private data in provider requests
_PRIVATE_URL_PATTERN = re.compile(r"https?://|ftp://", re.IGNORECASE)
_PRIVATE_PATH_PATTERN = re.compile(
    r"(?:[a-zA-Z]:[\\/]|/(?:config|var|tmp|home|etc|media)/)", re.IGNORECASE
)
_PRIVATE_ENTITY_PATTERN = re.compile(
    r"\b(?:camera|event_recording|event_vision|sensor|switch|binary_sensor)\.[a-z0-9_]+\b",
    re.IGNORECASE,
)


def verify_privacy_clean(text: str) -> None:
    """Verify that no private URLs, local file paths, or HA entity IDs leak into provider requests."""
    if _PRIVATE_URL_PATTERN.search(text):
        raise AnalysisError(
            "PRIVACY_LEAK_PREVENTED", "Disallowed URL found in provider request", retryable=False
        )
    if _PRIVATE_PATH_PATTERN.search(text):
        raise AnalysisError(
            "PRIVACY_LEAK_PREVENTED",
            "Disallowed local file path found in provider request",
            retryable=False,
        )
    if _PRIVATE_ENTITY_PATTERN.search(text):
        raise AnalysisError(
            "PRIVACY_LEAK_PREVENTED",
            "Disallowed HA entity identifier found in provider request",
            retryable=False,
        )


class GeminiClient:
    """Direct Google Gemini REST v1beta generateContent client."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        session: aiohttp.ClientSession | None = None,
        *,
        disable_thinking: bool = True,
    ) -> None:
        if not api_key or not api_key.strip():
            raise GeminiKeyError("INVALID_KEY", "Gemini API key is required and cannot be empty.")
        self._api_key = api_key.strip()
        self._model = model.strip() or DEFAULT_MODEL
        self._session = session
        self._own_session = session is None
        self._disable_thinking = bool(disable_thinking)
        self._no_thinking_config_models: set[str] = set()
        self._no_media_resolution_models: set[str] = set()
        self._usage_stats = GeminiUsageStats()

    def get_usage_stats(self) -> dict[str, Any]:
        """Return aggregated token, latency, and upload telemetry for this client."""
        return self._usage_stats.snapshot()

    @property
    def api_key(self) -> str:
        """Return configured API key."""
        return self._api_key

    @property
    def model(self) -> str:
        """Return configured model identifier."""
        return self._model

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
            self._own_session = True
        return self._session

    async def close(self) -> None:
        """Close client session only if owned."""
        if self._own_session and self._session and not self._session.closed:
            await self._session.close()

    def _build_url(self, model: str | None = None) -> str:
        """Construct sanitized endpoint URL strictly on generativelanguage.googleapis.com."""
        target_model = model.strip() if model and model.strip() else self._model
        encoded_model = urllib.parse.quote(target_model, safe="")
        url = f"https://{GEMINI_HOST}/v1beta/models/{encoded_model}:generateContent"
        parsed = urllib.parse.urlparse(url)
        if parsed.netloc != GEMINI_HOST:
            raise AnalysisError(
                "SECURITY_ERROR", "Invalid host in Gemini URL construction.", retryable=False
            )
        return url

    async def generate_analysis(
        self,
        frames: list[ExtractedFrame],
        prompt_instructions: str | None = None,
        timeout_seconds: float = 60.0,
        model: str | None = None,
        base_prompt: str | None = None,
        activity_details_version: int = 0,
    ) -> AnalysisResult:
        """Call Gemini REST generateContent with media frames and structured JSON output."""
        if not frames:
            raise AnalysisError("NO_FRAMES", "No frames provided for analysis.", retryable=False)

        # Build prompt: generic media description or overridden base prompt, optionally augmented with user instructions
        effective_base = (base_prompt or GENERIC_MEDIA_PROMPT).strip()
        if prompt_instructions and prompt_instructions.strip():
            clean_instructions = prompt_instructions.strip()[:MAX_PROMPT_INSTRUCTIONS_LEN]
            prompt_text = f"{effective_base}\nAdditional Instructions: {clean_instructions}"
        else:
            prompt_text = effective_base

        enriched = type(activity_details_version) is int and activity_details_version == 1
        if enriched:
            prompt_text = f"{prompt_text}\n{ACTIVITY_DETAILS_PROMPT}"
        parts: list[dict[str, Any]] = [{"text": prompt_text}]
        media_groups: dict[str | None, int] = {}
        for index, frame in enumerate(frames):
            if enriched:
                group = media_groups.setdefault(frame.media_id, len(media_groups) + 1)
                parts.append({"text": f"F{index + 1} (G{group})"})
            b64_data = base64.b64encode(frame.data).decode("ascii")
            parts.append(
                {
                    "inline_data": {
                        "mime_type": frame.mime_type,
                        "data": b64_data,
                    }
                }
            )

        target_model = model.strip() if model and model.strip() else self._model
        gen_config: dict[str, Any] = {
            "temperature": DEFAULT_TEMPERATURE,
            "maxOutputTokens": DEFAULT_MAX_OUTPUT_TOKENS,
            "mediaResolution": DEFAULT_MEDIA_RESOLUTION,
            "response_mime_type": "application/json",
            "response_schema": {
                "type": "OBJECT",
                "properties": {
                    "summary": {"type": "STRING"},
                    "activity": {"type": "BOOLEAN"},
                    "objects": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"},
                    },
                },
                "required": ["summary", "activity"],
            },
        }
        if (
            self._disable_thinking
            and _supports_thinking_budget_zero(target_model)
            and target_model not in self._no_thinking_config_models
        ):
            gen_config["thinkingConfig"] = {"thinkingBudget": 0}

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_config,
        }

        if enriched:
            payload["generationConfig"]["response_schema"]["properties"]["activity_details"] = (
                activity_details_schema()
            )
        raw_json = await self._request(payload, timeout_seconds, model)
        return self._parse_and_validate_response(
            raw_json, valid_frame_refs={f"F{i + 1}" for i in range(len(frames))} if enriched else None
        )

    async def _request(
        self, payload: dict[str, Any], timeout_seconds: float, model: str | None
    ) -> dict[str, Any]:
        """Shared authenticated transport, error classification, and usage logging."""
        target_model = model.strip() if model and model.strip() else self._model
        url = self._build_url(model=target_model)
        session = await self._get_session()
        headers = {"Content-Type": "application/json", "x-goog-api-key": self._api_key}
        _LOGGER.debug(
            "Dispatching Gemini generateContent request: model=%s, timeout=%.1fs",
            target_model,
            timeout_seconds,
        )
        payload_bytes = len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        start_time = time.monotonic()
        try:
            async with session.post(
                url,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=timeout_seconds),
            ) as resp:
                latency = time.monotonic() - start_time
                status = resp.status
                if status == 200:
                    raw_json = await resp.json()
                    usage = raw_json.get("usageMetadata", {}) if isinstance(raw_json, dict) else {}
                    self._usage_stats.record_success(
                        latency_seconds=latency,
                        bytes_uploaded=payload_bytes,
                        usage=usage,
                    )
                    _LOGGER.debug(
                        "Gemini response 200 in %.2fs: prompt_tokens=%s, candidates_tokens=%s, thoughts_tokens=%s, cached_tokens=%s, total_tokens=%s",
                        latency,
                        usage.get("promptTokenCount"),
                        usage.get("candidatesTokenCount"),
                        usage.get("thoughtsTokenCount"),
                        usage.get("cachedContentTokenCount"),
                        usage.get("totalTokenCount"),
                    )
                    return raw_json

                # Fail-safe fallbacks on HTTP 400, most specific first.
                # mediaResolution is checked BEFORE thinkingConfig: without
                # this ordering, a mediaResolution rejection would be masked
                # as a thinking failure and mediaResolution (the cost
                # control) would stay in place failing every call, since
                # 400 is otherwise classified non-retryable below.
                gen_cfg = payload.get("generationConfig")
                error_text = ""
                if status == 400:
                    try:
                        error_text = (await resp.text()).lower()
                    except Exception:
                        error_text = ""
                    if error_text:
                        # Diagnostic: Google's 400 bodies name the offending
                        # field; without this the fallback choice is a guess.
                        _LOGGER.warning(
                            "Gemini 400 for model %s: %s",
                            target_model,
                            error_text[:300].replace("\n", " "),
                        )
                # A 400 body usually names the offending field. If it names
                # thinking, strip thinking (branch below) and keep
                # mediaResolution; if it names media, or names neither,
                # strip media first. Stripping is payload-driven, not
                # session-driven: if the first strip guessed wrong, the
                # recursive retry still has the other fallback available.
                if (
                    status == 400
                    and isinstance(gen_cfg, dict)
                    and "mediaResolution" in gen_cfg
                    and ("media" in error_text or "thinking" not in error_text)
                ):
                    self._no_media_resolution_models.add(target_model)
                    self._usage_stats.calls_retried_without_media_resolution += 1
                    fallback_payload = {
                        **payload,
                        "generationConfig": {
                            k: v for k, v in gen_cfg.items() if k != "mediaResolution"
                        },
                    }
                    _LOGGER.debug(
                        "Model %s rejected mediaResolution (HTTP 400); retrying without it",
                        target_model,
                    )
                    return await self._request(fallback_payload, timeout_seconds, target_model)

                # If a model rejects thinkingConfig with HTTP 400, remember
                # for this session and retry once without thinkingConfig.
                if status == 400 and isinstance(gen_cfg, dict) and "thinkingConfig" in gen_cfg:
                    self._no_thinking_config_models.add(target_model)
                    self._usage_stats.calls_retried_without_thinking += 1
                    fallback_payload = {
                        **payload,
                        "generationConfig": {
                            k: v for k, v in gen_cfg.items() if k != "thinkingConfig"
                        },
                    }
                    _LOGGER.debug(
                        "Model %s rejected thinkingConfig (HTTP 400); retrying without it",
                        target_model,
                    )
                    return await self._request(fallback_payload, timeout_seconds, target_model)

                self._usage_stats.record_failure(
                    latency_seconds=latency,
                    bytes_uploaded=payload_bytes,
                )
                retry_after_raw = resp.headers.get("Retry-After")
                retry_delay = parse_retry_after(retry_after_raw)
                _LOGGER.debug(
                    "Gemini error response status=%d in %.2fs (retry_delay=%s)",
                    status,
                    latency,
                    retry_delay,
                )

                if status == 429:
                    raise AnalysisError(
                        "RATE_LIMIT",
                        "Gemini 429 rate limit exceeded",
                        retryable=True,
                        retry_delay=retry_delay,
                    )

                if status in (500, 502, 503, 504):
                    raise AnalysisError(
                        f"HTTP_{status}",
                        f"Gemini server error {status}",
                        retryable=True,
                        retry_delay=retry_delay,
                    )

                if status in (400, 401, 403):
                    raise AnalysisError(
                        f"HTTP_{status}",
                        f"Gemini client authentication error {status}",
                        retryable=False,
                    )

                raise AnalysisError(
                    f"HTTP_{status}",
                    f"Unexpected status from Gemini: {status}",
                    retryable=False,
                )

        except TimeoutError as err:
            self._usage_stats.record_failure(
                latency_seconds=time.monotonic() - start_time,
                bytes_uploaded=payload_bytes,
            )
            raise AnalysisError(
                "TIMEOUT", "Gemini request timed out", retryable=True, timeout_source="provider"
            ) from err
        except aiohttp.ClientError as err:
            self._usage_stats.record_failure(
                latency_seconds=time.monotonic() - start_time,
                bytes_uploaded=payload_bytes,
            )
            raise AnalysisError(
                "NETWORK_ERROR", "Network error connecting to Gemini", retryable=True
            ) from err

    def _parse_and_validate_response(
        self, raw_resp: dict[str, Any], *, valid_frame_refs: set[str] | None = None
    ) -> AnalysisResult:
        """Validate structure and fields of the Gemini JSON response."""
        try:
            model_version = raw_resp.get("modelVersion")
            candidates = raw_resp.get("candidates", [])
            if not candidates:
                raise GeminiSchemaError(
                    "EMPTY_RESPONSE", "No candidates in Gemini response", retryable=False
                )

            content = candidates[0].get("content", {})
            parts = content.get("parts", [])
            if not parts:
                raise GeminiSchemaError(
                    "EMPTY_RESPONSE", "No parts in candidate content", retryable=False
                )

            text_str = parts[0].get("text", "")
            if not text_str or not text_str.strip():
                raise GeminiSchemaError(
                    "EMPTY_RESPONSE", "Empty text in candidate parts", retryable=False
                )

            data = json.loads(text_str)
            if not isinstance(data, dict):
                raise GeminiSchemaError(
                    "MALFORMED_RESPONSE", "Model response is not a JSON object", retryable=False
                )

            summary = data.get("summary")
            activity = data.get("activity")
            raw_objects = data.get("objects", [])

            if not isinstance(summary, str) or not (1 <= len(summary.strip()) <= MAX_SUMMARY_LEN):
                raise GeminiSchemaError(
                    "MALFORMED_RESPONSE",
                    f"Summary must be string 1..{MAX_SUMMARY_LEN} chars",
                    retryable=False,
                )

            if not isinstance(activity, bool):
                raise GeminiSchemaError(
                    "MALFORMED_RESPONSE", "activity must be a boolean", retryable=False
                )

            objects: list[str] = []
            if isinstance(raw_objects, list):
                for obj in raw_objects[:MAX_OBJECTS]:
                    if isinstance(obj, str) and obj.strip():
                        objects.append(obj.strip()[:MAX_OBJECT_LEN])

            return AnalysisResult(
                summary=summary.strip(),
                activity=activity,
                objects=objects,
                model_version=str(model_version).strip() if model_version else None,
                activity_details=(
                    parse_activity_details(data.get("activity_details"), valid_frame_refs)
                    if activity and valid_frame_refs is not None
                    else None
                ),
            )
        except json.JSONDecodeError as err:
            raise GeminiSchemaError(
                "MALFORMED_RESPONSE", f"Malformed JSON from model: {err}", retryable=False
            ) from err
        except GeminiSchemaError:
            raise
        except Exception as err:
            raise GeminiSchemaError(
                "SCHEMA_ERROR", f"Error validating schema: {err}", retryable=False
            ) from err

    async def generate_fusion_analysis(
        self,
        views: list[FusionViewInput],
        prompt_instructions: str | None = None,
        timeout_seconds: float = 120.0,
        model: str | None = None,
        fusion_prompt: str | None = None,
    ) -> FusionResult:
        """Call Gemini REST generateContent with multi-camera frames and return structured FusionResult."""
        if not views or len(views) < 2:
            raise AnalysisError(
                "INSUFFICIENT_VIEWS",
                "At least two distinct camera views are required for visual fusion.",
                retryable=False,
            )

        valid_refs: set[str] = set()
        total_frames = 0
        for view in views:
            if not view.frames:
                raise AnalysisError(
                    "NO_FRAMES_IN_VIEW",
                    f"View '{view.view_label}' has no extracted frames.",
                    retryable=False,
                )
            valid_refs.add(view.view_label)
            for frame in view.frames:
                valid_refs.add(frame.frame_ref)
                total_frames += 1

        if total_frames == 0:
            raise AnalysisError(
                "NO_FRAMES",
                "No frames provided across views for fusion analysis.",
                retryable=False,
            )

        effective_base = (fusion_prompt or DEFAULT_FUSION_PROMPT).strip()
        verify_privacy_clean(effective_base)

        prompt_lines = [effective_base]
        if prompt_instructions and prompt_instructions.strip():
            clean_instructions = prompt_instructions.strip()[:MAX_FUSION_PROMPT_INSTRUCTIONS_LEN]
            verify_privacy_clean(clean_instructions)
            prompt_lines.append(f"Additional Instructions: {clean_instructions}")

        prompt_lines.append("\nCamera Views Included:")
        for view in views:
            t_qual = view.time_quality or "unknown"
            obs_str = ""
            if view.observations and view.observations.strip():
                clean_obs = view.observations.strip()
                verify_privacy_clean(clean_obs)
                obs_str = f" | Prior observations: {clean_obs}"
            prompt_lines.append(f"- {view.view_label} (Time quality: {t_qual}){obs_str}")

        prompt_text = "\n".join(prompt_lines)
        parts: list[dict[str, Any]] = [{"text": prompt_text}]

        for view in views:
            parts.append({"text": f"=== Start frames for {view.view_label} ==="})
            for frame in view.frames:
                parts.append(
                    {
                        "text": (
                            f"Frame Reference: {frame.frame_ref} "
                            f"(offset: {frame.offset_seconds:.1f}s, quality: {frame.time_quality})"
                        )
                    }
                )
                b64_data = base64.b64encode(frame.data).decode("ascii")
                parts.append(
                    {
                        "inline_data": {
                            "mime_type": frame.mime_type,
                            "data": b64_data,
                        }
                    }
                )
            parts.append({"text": f"=== End frames for {view.view_label} ==="})

        target_model = model.strip() if model and model.strip() else self._model
        fusion_gen_config: dict[str, Any] = {
            "temperature": DEFAULT_TEMPERATURE,
            "maxOutputTokens": DEFAULT_FUSION_MAX_OUTPUT_TOKENS,
            "mediaResolution": DEFAULT_MEDIA_RESOLUTION,
            "response_mime_type": "application/json",
            "response_schema": {
                "type": "OBJECT",
                "properties": {
                    "narrative": {"type": "STRING"},
                    "activity": {"type": "BOOLEAN"},
                    "possible_cross_view_matches": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "description": {"type": "STRING"},
                                "evidence_refs": {
                                    "type": "ARRAY",
                                    "items": {"type": "STRING"},
                                },
                                "uncertainty": {"type": "STRING"},
                                "same_subject_confidence": {"type": "STRING"},
                            },
                            "required": [
                                "description",
                                "evidence_refs",
                                "uncertainty",
                                "same_subject_confidence",
                            ],
                        },
                    },
                },
                "required": ["narrative", "activity", "possible_cross_view_matches"],
            },
        }
        if (
            self._disable_thinking
            and _supports_thinking_budget_zero(target_model)
            and target_model not in self._no_thinking_config_models
        ):
            fusion_gen_config["thinkingConfig"] = {"thinkingBudget": 0}

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": fusion_gen_config,
        }

        raw_json = await self._request(payload, timeout_seconds, model)
        return self._parse_and_validate_fusion_response(raw_json, valid_refs=valid_refs)

    def _parse_and_validate_fusion_response(
        self,
        raw_resp: dict[str, Any],
        valid_refs: set[str],
    ) -> FusionResult:
        """Validate structure and fields of the Gemini multi-camera fusion JSON response."""
        try:
            model_version = raw_resp.get("modelVersion") or self._model
            candidates = raw_resp.get("candidates", [])
            if not candidates:
                raise GeminiSchemaError(
                    "EMPTY_RESPONSE", "No candidates in Gemini response", retryable=False
                )

            content = candidates[0].get("content", {})
            parts = content.get("parts", [])
            if not parts:
                raise GeminiSchemaError(
                    "EMPTY_RESPONSE", "No parts in candidate content", retryable=False
                )

            text_str = parts[0].get("text", "")
            if not text_str or not text_str.strip():
                raise GeminiSchemaError(
                    "EMPTY_RESPONSE", "Empty text in candidate parts", retryable=False
                )

            data = json.loads(text_str)
            if not isinstance(data, dict):
                raise GeminiSchemaError(
                    "MALFORMED_RESPONSE", "Model response is not a JSON object", retryable=False
                )

            narrative = data.get("narrative")
            activity = data.get("activity")
            raw_matches = data.get("possible_cross_view_matches", [])

            if not isinstance(narrative, str) or not (
                1 <= len(narrative.strip()) <= MAX_SUMMARY_LEN * 2
            ):
                raise GeminiSchemaError(
                    "MALFORMED_RESPONSE",
                    f"Narrative must be string 1..{MAX_SUMMARY_LEN * 2} chars",
                    retryable=False,
                )

            if not isinstance(activity, bool):
                raise GeminiSchemaError(
                    "MALFORMED_RESPONSE", "activity must be a boolean", retryable=False
                )

            matches: list[dict[str, Any]] = []
            if isinstance(raw_matches, list):
                for match in raw_matches[:20]:
                    if not isinstance(match, dict):
                        continue
                    desc = str(match.get("description", "")).strip()[:500]
                    if not desc:
                        continue
                    raw_refs = match.get("evidence_refs", [])
                    if not isinstance(raw_refs, list):
                        raw_refs = []

                    evidence_refs: list[str] = []
                    for r in raw_refs:
                        ref_str = str(r).strip()
                        if not ref_str:
                            continue
                        if ref_str not in valid_refs:
                            raise GeminiSchemaError(
                                "INVALID_FUSION_REFERENCES",
                                f"Model returned reference '{ref_str}' which was not provided in request frames/views",
                                retryable=False,
                            )
                        evidence_refs.append(ref_str)

                    uncertainty = str(match.get("uncertainty", "medium")).lower().strip()
                    if uncertainty not in ("low", "medium", "high"):
                        uncertainty = "medium"

                    confidence = (
                        str(match.get("same_subject_confidence", "uncertain")).lower().strip()
                    )
                    if confidence not in ("unlikely", "possible", "uncertain"):
                        confidence = "uncertain"

                    matches.append(
                        {
                            "description": desc,
                            "evidence_refs": evidence_refs,
                            "uncertainty": uncertainty,
                            "same_subject_confidence": confidence,
                        }
                    )

            return FusionResult(
                narrative=narrative.strip(),
                activity=activity,
                possible_cross_view_matches=matches,
                model_version=str(model_version).strip(),
            )
        except json.JSONDecodeError as err:
            raise GeminiSchemaError(
                "MALFORMED_RESPONSE", f"Malformed JSON from model: {err}", retryable=False
            ) from err
        except (GeminiSchemaError, AnalysisError):
            raise
        except Exception as err:
            raise GeminiSchemaError(
                "SCHEMA_ERROR", f"Error validating fusion schema: {err}", retryable=False
            ) from err
