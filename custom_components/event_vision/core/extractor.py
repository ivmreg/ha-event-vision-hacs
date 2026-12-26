"""Generic media frame extractor supporting validated images and video frame sampling.

Features:
- Pure Python (zero Home Assistant dependencies)
- Image input: Validates JPEG (SOI, SOF frame dimensions, EOI) and PNG (IHDR dimensions, IEND)
- Bounds enforcement: max 10MB source bytes, max 4096px width/height
- Video input: Samples up to 16 chronological frames using ffmpeg subprocess
- Robust subprocess reaping on timeout or cancellation (zero zombie processes, re-raises CancelledError)
- Generic: No assumptions about physical source, camera type, or event kind
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import shutil
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

from ..const import (
    DEFAULT_EXTRACTION_TIMEOUT,
    DEFAULT_FRAME_DEDUP_MAE_THRESHOLD,
    DEFAULT_JPEG_QSCALE,
    DEFAULT_MAX_FRAME_DIMENSION,
    DEFAULT_MAX_FRAMES,
    DEFAULT_STILL_JPEG_QUALITY,
    MAX_FRAMES_BUDGET,
    MAX_IMAGE_DIMENSION,
    MAX_IMAGE_SOURCE_BYTES,
)
from .cache import FrameCache, compute_source_fingerprint
from .models import ExtractedFrame, FrameExtractionError

_LOGGER = logging.getLogger(__name__)

JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
PNG_IEND = b"IEND"


def validate_image_bytes(data: bytes) -> str:
    """Validate image bytes, parse dimensions, enforce bounds, and return mime type.

    Raises FrameExtractionError if bytes do not conform to valid bounded JPEG or PNG.
    """
    if len(data) > MAX_IMAGE_SOURCE_BYTES:
        raise FrameExtractionError(
            "IMAGE_TOO_LARGE",
            f"Image payload size ({len(data)} bytes) exceeds maximum bound of {MAX_IMAGE_SOURCE_BYTES} bytes",
        )

    if len(data) < 16:
        raise FrameExtractionError("INVALID_IMAGE", "Image payload too small to be valid")

    try:
        import io

        from PIL import Image

        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
            if not (0 < width <= MAX_IMAGE_DIMENSION and 0 < height <= MAX_IMAGE_DIMENSION):
                raise FrameExtractionError("IMAGE_TOO_LARGE", "Image dimensions exceed bounds")
            fmt = image.format
            if fmt not in ("JPEG", "PNG"):
                raise FrameExtractionError("INVALID_IMAGE", "Expected JPEG or PNG")
            image.verify()
        # verify checks containers; load also checks the actual compressed pixels.
        with Image.open(io.BytesIO(data)) as image:
            image.load()
        return "image/jpeg" if fmt == "JPEG" else "image/png"
    except FrameExtractionError:
        raise
    except Exception as err:
        raise FrameExtractionError("INVALID_IMAGE", "Image decoding failed") from err


def downscale_image_bytes(
    data: bytes,
    max_dimension: int = DEFAULT_MAX_FRAME_DIMENSION,
    jpeg_quality: int = DEFAULT_STILL_JPEG_QUALITY,
) -> tuple[bytes, str]:
    """Downscale oversized still images to fit within max_dimension (single Gemini tile).

    Images already within max_dimension are returned byte-for-byte unchanged so
    small fixtures and low-res streams avoid lossy re-encoding.
    """
    import io

    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        width, height = image.size
        fmt = image.format
        mime = "image/jpeg" if fmt == "JPEG" else "image/png"
        if max(width, height) <= max_dimension:
            return data, mime
        rgb = image.convert("RGB") if image.mode != "RGB" else image.copy()

    rgb.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    return buf.getvalue(), "image/jpeg"


def _frame_luma_signature(data: bytes) -> bytes | None:
    """Compute a 16x16 grayscale thumbnail signature for fast near-duplicate detection."""
    try:
        import io

        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            thumb = img.convert("L").resize((16, 16), Image.Resampling.BILINEAR)
            return thumb.tobytes()
    except Exception:
        return None


def deduplicate_similar_frames(
    frames: list[ExtractedFrame],
    mae_threshold: float = DEFAULT_FRAME_DEDUP_MAE_THRESHOLD,
) -> list[ExtractedFrame]:
    """Drop near-identical consecutive middle frames from the same clip before calling AI.

    Safety invariants:
    - Never drops frames when len(frames) <= 2.
    - Always keeps the first and last frame in the sequence.
    - Always keeps at least one frame for every distinct media_id (preserves multi-clip
      coverage and negative-visibility provenance).
    - Fails open (keeps frame) if an image cannot be decoded by Pillow.
    """
    if len(frames) <= 2 or mae_threshold <= 0.0:
        return list(frames)

    kept: list[ExtractedFrame] = []
    seen_media_ids: set[str | None] = set()
    last_kept_media_id: str | None = None
    last_kept_sig: bytes | None = None
    last_idx = len(frames) - 1

    for idx, frame in enumerate(frames):
        sig = _frame_luma_signature(frame.data)
        must_keep = (
            idx == 0
            or idx == last_idx
            or frame.media_id not in seen_media_ids
            or sig is None
            or last_kept_sig is None
            or frame.media_id != last_kept_media_id
        )
        if not must_keep:
            assert sig is not None and last_kept_sig is not None
            mae = sum(abs(a - b) for a, b in zip(sig, last_kept_sig, strict=True)) / (256 * 255)
            if mae < mae_threshold:
                continue

        kept.append(frame)
        seen_media_ids.add(frame.media_id)
        last_kept_media_id = frame.media_id
        last_kept_sig = sig

    return kept


class FrameExtractor:
    """Extracts anchored frames from verified media paths."""

    _DURATION_CACHE_TTL_SECONDS = 300.0
    _DURATION_CACHE_MAX_ENTRIES = 256

    def __init__(
        self,
        ffmpeg_bin: str | None = None,
        cache: FrameCache | None = None,
        *,
        batch_video: bool = True,
        max_frame_dimension: int = DEFAULT_MAX_FRAME_DIMENSION,
        jpeg_qscale: int = DEFAULT_JPEG_QSCALE,
    ) -> None:
        self._ffmpeg_bin = ffmpeg_bin
        self._cache = cache
        self._batch_video = batch_video
        self._max_frame_dimension = max(128, min(int(max_frame_dimension), MAX_IMAGE_DIMENSION))
        self._jpeg_qscale = max(2, min(int(jpeg_qscale), 31))
        self._clip_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._duration_cache: OrderedDict[tuple[str, int, int], tuple[float, float]] = (
            OrderedDict()
        )

    @property
    def cache(self) -> FrameCache | None:
        """Return attached FrameCache instance if configured."""
        return self._cache

    def _resolve_ffmpeg(self) -> str | None:
        """Resolve valid ffmpeg executable path."""
        if self._ffmpeg_bin:
            return shutil.which(self._ffmpeg_bin)
        return shutil.which("ffmpeg")

    @staticmethod
    def _duration_cache_key(media_path: Path, stat_res: Any) -> tuple[str, int, int]:
        """Build a delimiter-free cache key from path and file identity."""
        return (
            str(media_path),
            int(getattr(stat_res, "st_mtime_ns", 0)),
            int(getattr(stat_res, "st_size", 0)),
        )

    async def video_duration(self, media_path: Path, timeout_seconds: float) -> float | None:
        """Read the video track duration, including for older journal entries.

        Results are cached by file path, mtime_ns, and size with a TTL and LRU
        eviction to avoid repeated ffprobe subprocess calls for the same file.
        Transient probe failures are not cached and never overwrite a valid entry.

        A container can outlast its video track, for example when audio has a
        later timestamp. Only use a track duration when its timeline starts at
        the container origin; otherwise the planner cannot safely represent it.
        """
        try:
            stat_res = await asyncio.to_thread(media_path.stat)
        except OSError:
            return None

        cache_key = self._duration_cache_key(media_path, stat_res)
        cached = self._duration_cache.get(cache_key)
        if cached is not None:
            cached_at, cached_duration = cached
            if time.monotonic() - cached_at < self._DURATION_CACHE_TTL_SECONDS:
                self._duration_cache.move_to_end(cache_key)
                return cached_duration
            self._duration_cache.pop(cache_key, None)

        binary = await asyncio.to_thread(shutil.which, "ffprobe")
        if not binary:
            return None
        proc = None
        result: float | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                binary, "-v", "error", "-select_streams", "v:0", "-show_entries",
                "stream=duration,start_time:format=start_time", "-of", "json", str(media_path),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=min(timeout_seconds, 3.0))
            if proc.returncode:
                return None
            data = json.loads(stdout)
            stream = data["streams"][0]
            duration = float(stream["duration"])
            start = float(stream["start_time"])
            origin = float(data["format"]["start_time"])
            if not all(math.isfinite(x) for x in (duration, start, origin)):
                return None
            if duration <= 0 or abs(start - origin) > 0.1:
                return None
            result = duration
            return result
        except (OSError, ValueError, TypeError, KeyError, IndexError, TimeoutError):
            return None
        finally:
            if proc is not None and proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()
            if result is not None:
                if cache_key in self._duration_cache:
                    self._duration_cache.move_to_end(cache_key)
                elif len(self._duration_cache) >= self._DURATION_CACHE_MAX_ENTRIES:
                    self._duration_cache.popitem(last=False)
                self._duration_cache[cache_key] = (time.monotonic(), result)

    async def extract_from_path(
        self,
        media_path: Path,
        kind: str | None = None,
        mime_type: str | None = None,
        duration: float | None = None,
        max_frames: int = DEFAULT_MAX_FRAMES,
        timestamps: list[float] | None = None,
        timeout_seconds: float = DEFAULT_EXTRACTION_TIMEOUT,
        media_id: str | None = None,
        timestamp_quality: str = "unknown",
        offset_quality: str = "exact",
        media_revision: int = 1,
        source_fingerprint: str | None = None,
        reuse_compatible: bool = False,
    ) -> list[ExtractedFrame]:
        """Extract validated frames from an existing media file path.

        Bounded to max_frames <= 16.
        """
        if not await asyncio.to_thread(media_path.is_file):
            raise FrameExtractionError(
                "MEDIA_UNAVAILABLE", f"Media file not found: {media_path.name}"
            )

        max_frames = max(1, min(max_frames, MAX_FRAMES_BUDGET))

        stat_res = await asyncio.to_thread(media_path.stat)
        computed_fp = compute_source_fingerprint(media_path, stat_res)
        if source_fingerprint is not None and source_fingerprint != computed_fp:
            _LOGGER.debug("Caller source_fingerprint mismatch, using validated on-disk fingerprint")
        source_fingerprint = computed_fp

        # Determine if media is an image
        is_image = False
        if kind == "image":
            is_image = True
        elif mime_type in ("image/jpeg", "image/png", "image/jpg"):
            is_image = True
        elif media_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            is_image = True

        _LOGGER.debug(
            "Starting frame extraction for %s: is_image=%s, max_frames=%d, duration=%s, timeout=%.1fs",
            media_path.name,
            is_image,
            max_frames,
            duration,
            timeout_seconds,
        )

        if is_image:
            if stat_res.st_size > MAX_IMAGE_SOURCE_BYTES:
                raise FrameExtractionError("IMAGE_TOO_LARGE", "Image source exceeds byte limit")
            return await self._extract_image(
                media_path,
                media_id=media_id,
                timestamp_quality=timestamp_quality,
                offset_quality=offset_quality,
                media_revision=media_revision,
                source_fingerprint=source_fingerprint,
            )

        if reuse_compatible and self._cache and self._cache.enabled:
            cached = await self._cache.get_cached_anchors(source_fingerprint, media_revision)
            requested = (
                timestamps[:max_frames]
                if timestamps
                else self._calculate_anchors(duration, max_frames)
            )
            by_seek = {round(offset, 2): (offset, data, mime) for offset, data, mime in cached}
            exact = [by_seek.get(round(offset, 2)) for offset in requested]
            selected = (
                exact
                if all(item is not None for item in exact)
                else (
                    self._cache.select_compatible_subset(cached, len(requested))
                    if len(cached) >= len(requested)
                    else []
                )
            )
            if selected:
                return [
                    ExtractedFrame(
                        data=data,
                        mime_type=mime,
                        media_id=media_id,
                        offset_seconds=offset,
                        timestamp_quality=timestamp_quality,
                        offset_quality=offset_quality,
                    )
                    for offset, data, mime in selected
                ]

        # Video frame extraction
        return await self._extract_video_frames(
            media_path,
            duration=duration,
            max_frames=max_frames,
            timestamps=timestamps,
            timeout_seconds=timeout_seconds,
            media_id=media_id,
            timestamp_quality=timestamp_quality,
            offset_quality=offset_quality,
            media_revision=media_revision,
            source_fingerprint=source_fingerprint,
        )

    async def _extract_image(
        self,
        media_path: Path,
        media_id: str | None = None,
        timestamp_quality: str = "unknown",
        offset_quality: str = "exact",
        media_revision: int = 1,
        source_fingerprint: str | None = None,
    ) -> list[ExtractedFrame]:
        """Read and validate image file bytes with optional cache reuse."""
        cache_key = None
        if self._cache and source_fingerprint:
            cache_key = self._cache.make_key(source_fingerprint, media_revision, 0.0)
            cached = await self._cache.get(cache_key)
            if cached is not None:
                return [
                    ExtractedFrame(
                        data=cached.data,
                        mime_type=cached.mime_type,
                        media_id=media_id,
                        offset_seconds=0.0,
                        timestamp_quality=timestamp_quality,
                        offset_quality=offset_quality,
                    )
                ]

        try:
            raw_bytes = await asyncio.to_thread(media_path.read_bytes)
        except OSError as err:
            raise FrameExtractionError(
                "MEDIA_UNAVAILABLE", f"Cannot read media file: {err}"
            ) from err

        await asyncio.to_thread(validate_image_bytes, raw_bytes)
        scaled_bytes, final_mime = await asyncio.to_thread(
            downscale_image_bytes, raw_bytes, self._max_frame_dimension
        )

        if self._cache and cache_key:
            await self._cache.put(
                key=cache_key,
                frame_data=scaled_bytes,
                mime_type=final_mime,
                canonical_seek=0.0,
                source_fingerprint=source_fingerprint,
                media_revision=media_revision,
            )

        return [
            ExtractedFrame(
                data=scaled_bytes,
                mime_type=final_mime,
                media_id=media_id,
                offset_seconds=0.0,
                timestamp_quality=timestamp_quality,
                offset_quality=offset_quality,
            )
        ]

    async def _extract_video_frames(
        self,
        media_path: Path,
        duration: float | None = None,
        max_frames: int = DEFAULT_MAX_FRAMES,
        timestamps: list[float] | None = None,
        timeout_seconds: float = DEFAULT_EXTRACTION_TIMEOUT,
        media_id: str | None = None,
        timestamp_quality: str = "unknown",
        offset_quality: str = "exact",
        media_revision: int = 1,
        source_fingerprint: str | None = None,
    ) -> list[ExtractedFrame]:
        """Extract chronological frames from a video file using ffmpeg with cache and stampede guard."""
        ffmpeg_exec = await asyncio.to_thread(self._resolve_ffmpeg)
        if not ffmpeg_exec:
            raise FrameExtractionError(
                "FFMPEG_NOT_FOUND", "ffmpeg binary not found; failing closed"
            )

        if timestamps is not None:
            ts_list = timestamps[:max_frames]
        else:
            ts_list = self._calculate_anchors(duration=duration, max_frames=max_frames)

        frames: list[ExtractedFrame] = []

        if (
            self._batch_video
            and duration
            and duration <= 60
            and len(ts_list) >= max(2, math.ceil(duration / 5))
        ):
            return await self._extract_batch(
                ffmpeg_exec,
                media_path,
                ts_list,
                timeout_seconds,
                media_id,
                timestamp_quality,
                offset_quality,
                media_revision,
                source_fingerprint,
            )

        for ts in ts_list:
            if self._cache and source_fingerprint:
                cache_key = self._cache.make_key(source_fingerprint, media_revision, ts)

                async def _extract_fn(t_seek: float = ts) -> bytes | None:
                    assert ffmpeg_exec is not None
                    return await self._run_ffmpeg_extract_frame(
                        ffmpeg_exec, media_path, t_seek, timeout_seconds=timeout_seconds
                    )

                frame_data = await self._cache.get_or_extract(
                    key=cache_key,
                    extract_fn=_extract_fn,
                    mime_type="image/jpeg",
                    canonical_seek=ts,
                    source_fingerprint=source_fingerprint,
                    media_revision=media_revision,
                )
            else:
                frame_data = await self._run_ffmpeg_extract_frame(
                    ffmpeg_exec, media_path, ts, timeout_seconds=timeout_seconds
                )

            if frame_data:
                frames.append(
                    ExtractedFrame(
                        data=frame_data,
                        mime_type="image/jpeg",
                        media_id=media_id,
                        offset_seconds=ts,
                        timestamp_quality=timestamp_quality,
                        offset_quality=offset_quality,
                    )
                )

        if not frames:
            raise FrameExtractionError(
                "FRAME_EXTRACTION_FAILED", "Failed to extract any valid frames from video"
            )

        return frames

    async def _extract_batch(
        self,
        binary: str,
        path: Path,
        timestamps: list[float],
        timeout: float,
        media_id: str | None,
        timestamp_quality: str,
        offset_quality: str,
        revision: int,
        fingerprint: str | None,
    ) -> list[ExtractedFrame]:
        """Decode short clips once, sharing exact cached anchors across callers."""
        key = fingerprint or str(path)
        lock = self._clip_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._clip_locks[key] = lock
        async with lock:
            samples: dict[float, tuple[bytes, float]] = {}
            missing = []
            epoch = self._cache.epoch if self._cache else None
            for seek in sorted(set(timestamps)):
                cached = (
                    await self._cache.get(self._cache.make_key(key, revision, seek))
                    if self._cache
                    else None
                )
                if cached:
                    samples[seek] = (cached.data, cached.canonical_seek)
                else:
                    missing.append(seek)
            if missing:
                extracted = await self._run_ffmpeg_extract_batch(binary, path, missing, timeout)
                for seek, (data, actual_offset) in extracted.items():
                    samples[seek] = (data, actual_offset)
                    if self._cache:
                        await self._cache.put(
                            self._cache.make_key(key, revision, seek),
                            data,
                            "image/jpeg",
                            actual_offset,
                            source_fingerprint=fingerprint,
                            media_revision=revision,
                            epoch=epoch,
                        )
            if not samples:
                raise FrameExtractionError(
                    "FRAME_EXTRACTION_FAILED", "No selected frames were decoded"
                )
            return [
                ExtractedFrame(
                    data=data,
                    mime_type="image/jpeg",
                    media_id=media_id,
                    offset_seconds=offset,
                    timestamp_quality=timestamp_quality,
                    offset_quality=offset_quality,
                )
                for _seek, (data, offset) in sorted(samples.items())
            ]

    async def _run_ffmpeg_extract_batch(
        self,
        binary: str,
        path: Path,
        timestamps: list[float],
        timeout: float,
    ) -> dict[float, tuple[bytes, float]]:
        # prev_selected_t ensures each threshold selects one frame. showinfo records
        # actual source offsets; gaps/rounding never become invented exact timestamps.
        select = "+".join(
            f"gte(t,{seek:.6f})*if(isnan(prev_selected_t),1,lt(prev_selected_t,{seek:.6f}))"
            for seek in timestamps
        )
        command = [
            binary,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "info",
            "-i",
            str(path),
            "-an",
            "-sn",
            "-vf",
            f"select='{select}',showinfo,scale={self._max_frame_dimension}:{self._max_frame_dimension}:force_original_aspect_ratio=decrease",
            "-frames:v",
            str(len(timestamps)),
            "-fps_mode",
            "vfr",
            "-threads",
            "1",
            "-q:v",
            str(self._jpeg_qscale),
            "-f",
            "image2pipe",
            "pipe:1",
        ]
        proc = await asyncio.create_subprocess_exec(
            *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            if proc.returncode:
                return {}
            offsets = [float(value) for value in re.findall(rb"\bpts_time:([-+\d.eE]+)", stderr)]
            frames = []
            start = 0
            while len(frames) < len(timestamps):
                begin = stdout.find(JPEG_SOI, start)
                end = stdout.find(JPEG_EOI, begin + 2) if begin >= 0 else -1
                if end < 0:
                    break
                data = stdout[begin : end + 2]
                await asyncio.to_thread(validate_image_bytes, data)
                frames.append(data)
                start = end + 2
            decoded = list(zip(offsets, frames))
            selected = {}
            for seek in timestamps:
                for offset, data in decoded:
                    if offset + 1e-6 >= seek:
                        selected[seek] = (data, offset)
                        break
            return selected
        except TimeoutError:
            return {}
        finally:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()

    def _calculate_anchors(self, duration: float | None, max_frames: int) -> list[float]:
        """Calculate chronological timestamps bounded <= 16 frames."""
        dur = duration if duration and duration > 0 else 1.0
        max_frames = min(max_frames, MAX_FRAMES_BUDGET)

        if max_frames == 1:
            return [min(0.5, dur * 0.1)]

        step = dur / (max_frames + 1)
        return [round((i + 1) * step, 2) for i in range(max_frames)]

    async def _run_ffmpeg_extract_frame(
        self,
        ffmpeg_exec: str,
        media_path: Path,
        timestamp: float,
        timeout_seconds: float = DEFAULT_EXTRACTION_TIMEOUT,
    ) -> bytes | None:
        """Run ffmpeg subprocess to extract one frame, strictly reaping on timeout/cancel."""
        cmd = [
            ffmpeg_exec,
            "-y",
            "-ss",
            f"{timestamp:.2f}",
            "-i",
            str(media_path),
            "-vf",
            f"scale={self._max_frame_dimension}:{self._max_frame_dimension}:force_original_aspect_ratio=decrease",
            "-frames:v",
            "1",
            "-f",
            "image2",
            "-q:v",
            str(self._jpeg_qscale),
            "pipe:1",
        ]
        proc = None
        loop = asyncio.get_running_loop()
        start_t = loop.time()
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_seconds)
            elapsed = loop.time() - start_t
            if proc.returncode == 0 and stdout and stdout.startswith(JPEG_SOI):
                _LOGGER.debug(
                    "FFmpeg frame extraction succeeded at %.2fs (elapsed=%.2fs, bytes=%d)",
                    timestamp,
                    elapsed,
                    len(stdout),
                )
                return stdout
            _LOGGER.debug(
                "FFmpeg frame extraction returned non-zero code %s at %.2fs (elapsed=%.2fs)",
                proc.returncode,
                timestamp,
                elapsed,
            )
        except asyncio.CancelledError:
            # Re-raise CancelledError; child process is reaped in finally
            raise
        except TimeoutError:
            _LOGGER.warning("FFmpeg frame extraction timed out at %ss", timestamp)
        except Exception as err:
            _LOGGER.warning("FFmpeg frame extraction process error: %s", err)
        finally:
            if proc and proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    await proc.wait()
                except Exception:
                    pass
        return None
