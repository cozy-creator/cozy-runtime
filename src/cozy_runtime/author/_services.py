"""The typed services. A signature that names one IS the declaration of that capability.

`describe` derives the AuthorCapabilitySet from these parameter types (§1.3), so there is
no capability list to drift from the code: a handler without `Outputs` cannot explicitly
save or publish, one without `Secrets` cannot read a secret. Final image values are saved
by the runtime after the handler returns. The set names powers
granted to AUTHOR code — the runtime still journals, fetches, stages and emits telemetry
under its own policy, and none of that appears in an author-facing schema.

Every service is ATTEMPT-BOUND: it stops working the moment its attempt closes, which is
what makes "escaped handle" a typed failure instead of a review rule.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import stat
import threading
import warnings
from collections.abc import Buffer, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import accumulate
from pathlib import Path
from typing import (
    Literal,
    Protocol,
    TypedDict,
    TypeVar,
    cast,
    overload,
    runtime_checkable,
)

from tensorfs.executor import Answer, Publish, PublishPart

import cozy_runtime.author._codec as _codec
import cozy_runtime.author._phases as _phases
import cozy_runtime.author._splice as _splice
import cozy_runtime.author._stalls as _stalls
from cozy_runtime.author._activity import settle, waited, work_clock
from cozy_runtime.author._context import Context
from cozy_runtime.author._decode import (
    DecodedAudioChunk,
    DecodedAudioFormat,
    DecodedMediaEvent,
    DecodedMediaHeader,
    DecodedVideoFrame,
    MediaReads,
)
from cozy_runtime.author._errors import AuthorError, CapabilityError, OutputError
from cozy_runtime.author._files import (
    AudioFile,
    File,
    ImageFile,
    Tree,
    VideoFile,
    digest_bytes,
)
from cozy_runtime.author._media import AudioMedia, ImageMedia, VideoMedia, normalize, slot_kind
from cozy_runtime.author._observations import (
    DEVICE,
    Attribution,
    EventRing,
    Kind,
    Observation,
    Scalar,
)
from cozy_runtime.canonical_json import JsonValue

T = TypeVar("T")
S = TypeVar("S")
A = TypeVar("A", bound="File")

RowKind = Literal["adjusted", "clamp", "warn", "ignored"]

#: Default per-attempt output ceiling. The deployment lowers it; nothing raises it in code.
MAX_OUTPUT_BYTES = 256 * 1024 * 1024

#: A saved file's handle by its media type's family.
_SAVED: dict[str, type[File]] = {"image": ImageFile, "video": VideoFile, "audio": AudioFile}
#: The `ctx.progress` step in progress: its stage and the steps of it already finished. The
#: dev-only attention capture records it on each call (a model may declare one layout per phase).
STEP_NOW: ContextVar[tuple[str, int] | None] = ContextVar("cozy_step_now", default=None)


def _saved(media_type: str) -> type[File]:
    return _SAVED.get(slot_kind(_SAVED, normalize(media_type)) or "", File)


@dataclass(frozen=True, slots=True)
class AdjustmentRow:
    """One caller-visible divergence between requested and served (§1.2)."""

    kind: RowKind
    field: str
    requested: object
    applied: object
    reason: str
    source: str = "handler"
    """`handler`, or the runtime-owned origin (`checkpoint:…`, `adapter:…`, `policy`, `runtime`)."""

    @classmethod
    def ignored(cls, field: str, requested: str, kind: str) -> AdjustmentRow:
        """An input of a modality the function has no use for, left out instead of refused."""
        reason = f"this function takes no {_NONE_OF[kind]} here"
        return cls("ignored", field, requested, None, reason, "runtime")


#: What an `ignored` row says a function takes none of.
_NONE_OF = {"image": "images", "video": "videos", "audio": "audio"}


@dataclass(frozen=True, slots=True)
class ProgressFrame:
    """One bounded frame on the LOSSY live lane; never durable lifecycle state."""

    stage: str
    stage_fraction: float | None
    advance: int
    position: int | None = None
    total: int | None = None
    step_ms: float = 0.0
    call_request: str | None = None
    call_attempt: int | None = None
    #: What `position` counts: empty for steps (or a phase's count: kernels compiled, graphs
    #: captured), `tokens` for a decode's, whose `total` is only its cap, `bytes` for a load's.
    unit: str = ""


class _VideoFormat(TypedDict):
    """A streamed MP4's video track, as `StreamingMP4Encoder` takes it."""

    width: int
    height: int
    frame_rate: Fraction
    pixel_aspect_ratio: Fraction
    color_primaries: int
    color_transfer: int
    color_matrix: int
    color_range: int


class _LoopState(TypedDict):
    said: bool
    calls: int
    shown: float
    #: the first model call's clocks since the last progress, and the stage it ran in
    began: tuple[float, object, float, str] | None


@dataclass(frozen=True, slots=True)
class _ProgressScope:
    telemetry: Telemetry
    name: str


_progress_scope: ContextVar[_ProgressScope | None] = ContextVar("cozy_progress_scope", default=None)
#: The `Telemetry.stage` running on this thread, and its name.
_stage: ContextVar[tuple[Telemetry, str] | None] = ContextVar("cozy_stage", default=None)
#: What `ctx.progress` counts while it is set: `tokens` while a decode tells its progress (`lm`).
counting: ContextVar[str] = ContextVar("cozy_progress_unit", default="")
#: The running attempt's telemetry, where its Runtime phases are told (`_phases`).
TELLING: ContextVar[Telemetry | None] = ContextVar("cozy_telling", default=None)
#: What a relayed child frame may count, and the most of it: a byte count is past any step count.
_RELAYED_UNITS = {"": 1_000_000_000, "tokens": 1_000_000_000, "bytes": 1 << 62}


def stage_tokens() -> Callable[[int, int], None] | None:
    """The running stage's `tokens(count, most)`, for a decode inside it that is told no progress
    of its own: a stage of minutes with none reads as stalled."""
    current = _stage.get()
    if current is None:
        return None
    telemetry, name = current
    return lambda count, most: telemetry._tokens(count, most, stage=name)


@dataclass(frozen=True, slots=True)
class HostFrame:
    """One output a save REGISTERED and nobody has encoded yet (cr-079).

    The raw host snapshot sits in the attempt spool beside the facts its codec needs; the
    handler returned without a codec running, so the device phase ends at the reply. The
    worker's post thread encodes it, bounds the ENCODED bytes and writes them under the
    grant. `charge` is what the registration counted against the attempt's aggregate
    output ceiling: the raw bytes for a lossless codec (never smaller than its output),
    nothing for a lossy one, whose only pre-encode bound is the snapshot ceiling.
    """

    handle: str
    codec: str
    raw: Path
    raw_bytes: int
    charge: int
    facts: dict[str, JsonValue]

    @property
    def media_type(self) -> str:
        return _codec.FRAME_MEDIA_TYPES[self.codec]

    def row(self) -> dict[str, JsonValue]:
        """The seam row: a spool FILE NAME and facts, never an absolute path."""
        return {
            "handle": self.handle,
            "codec": self.codec,
            "media_type": self.media_type,
            "raw": self.raw.name,
            "raw_bytes": self.raw_bytes,
            "facts": dict(self.facts),
        }


@dataclass(slots=True)
class Attempt:
    """The output/adjustment transaction one attempt owns. Runtime-side, never injected."""

    request_id: str
    spool: Path
    max_output_bytes: int = MAX_OUTPUT_BYTES
    closed: bool = False
    frames: dict[str, HostFrame] = field(default_factory=dict)
    """handle -> the registered host frame awaiting its codec. In the executor these cross
    the seam and the worker's post thread settles them; the file in `pending` carries
    the media type and no size or digest until then."""
    settle_at_save: bool = False
    """Encode at the save instead (a fake harness: there is no worker to defer to)."""
    writes: bool = True
    """False on a group's other GPUs: GPU 0's saves are the run's, so a save here registers its
    asset and writes, encodes and settles nothing. Its video facts are `unwritten`'s."""
    unwritten: dict[str, SavedVideo] = field(default_factory=dict)
    entered: bool = False
    """Whether the package handler itself was entered."""
    pending: dict[str, File] = field(default_factory=dict)
    committed_files: dict[str, File] = field(default_factory=dict)
    pending_trees: dict[str, Tree] = field(default_factory=dict)
    rows: list[AdjustmentRow] = field(default_factory=list)
    ignored: tuple[str, ...] = ()
    """The request fields its type does not declare, dropped before it decoded."""
    ring: EventRing = field(default_factory=EventRing)
    """The BOUNDED observation record (cr-011). It replaced an unbounded list: a 4,096-step
    attempt used to grow one row per step, so the longest attempt — the one whose triage
    matters most — was the one that leaked."""
    attribution: Attribution = field(default_factory=Attribution)
    #: MONOTONE progress position, in completed units. The worker's liveness detector
    #: reads advance here and nowhere else; it is never a clock.
    position: int = 0
    sink: Callable[[ProgressFrame | Observation], None] | None = None
    """The runtime's LOSSY live lane (cr-007), installed by the executor.

    Best-effort and never authoritative: the lossy lane has no authority over a durable
    fact, and its failure cannot fail an attempt. RETAINED observations ride it too, and
    that is what makes a KILLED executor explainable — a ring that only crosses in the
    reply crosses never when the process that holds it is `kill -9`ed. The worker
    dedupes by the executor's own sequence, so nothing is counted twice.
    """
    #: The metric lane's own budget. A training job emits one row per step for tens of
    #: thousands of steps, so the RATE LIMIT is a number here rather than a hope: past it
    #: metrics are DROPPED and COUNTED, never silently, and never at the cost of the log tail.
    metric_budget: int = 4096
    metrics_emitted: int = 0
    metrics_dropped: int = 0
    _counter: int = 0
    _step_mark: float = 0.0
    #: the device's mark at the previous step (`DEVICE`), when a GPU runs the attempt
    _step_device: object = None
    #: the stepping thread's seconds off the clocks at the previous step (`_activity.waited`)
    _step_waited: float = 0.0
    #: The stepping thread's host-stall sampler while a step loop runs (`_stalls`).
    _stall_watch: _stalls.Watch | None = None
    #: Sends one publish to the worker, which journals it on the run's output log. None in a
    #: harness with no worker: `published` then records what would have been shown.
    publish: Callable[[Publish], Answer] | None = None
    published: list[Publish] = field(default_factory=list)
    #: The result fields `Outputs.publish` may name (`Surface.outputs`); None: not known here.
    outputs: frozenset[str] | None = None
    #: Handles delivered as products, joined into one or given to a child: the result need not
    #: return them.
    shown: set[str] = field(default_factory=set)
    #: A composite asset's parts, by its handle: what `publish` sends instead of one file.
    parts: dict[str, tuple[PublishPart, ...]] = field(default_factory=dict)
    _progress_diagnostics: set[str] = field(default_factory=set)
    #: Its open `tel.stage`s, innermost last: `ctx.progress` from a thread of its own counts
    #: under the innermost.
    _stages: list[str] = field(default_factory=list)
    #: Each open stage's marks (work clock, device, waited) as it last moved on: opened, or a
    #: step of it ended. A count's first step is timed from there, as it ran: a loop with no
    #: model call timed it from its own `ctx.progress`, near 0 ms.
    _stage_marks: dict[str, tuple[float, object, float]] = field(default_factory=dict)
    #: Its last frame of its own (no phase's), and the lock its frames and its phases' are
    #: told under: a phase never says its stage after the attempt moved on (`_phases`).
    _said: ProgressFrame | None = None
    _telling: threading.RLock = field(default_factory=threading.RLock)
    #: Overlapped calls (`author.concurrently`) record from their own threads.
    _recording: threading.Lock = field(default_factory=threading.Lock)
    #: Whether a model component-use scope is open; media reads refuse while one is.
    components_active: Callable[[], bool] = field(default=lambda: False)
    #: The attempt's one media reader: every hydrated input handle reads through it.
    media: MediaReads = field(init=False)

    def __post_init__(self) -> None:
        if not self.ring.subject:
            self.ring.subject = self.request_id
        self.media = MediaReads(self)

    def warn(self, field: str, message: str) -> None:
        """One `warn` row for what a read tolerated in an input, once."""
        row = AdjustmentRow("warn", field, None, None, message, "policy")
        if row not in self.rows:
            self.rows.append(row)

    def emit(self, kind: str, name: str, value: Scalar = None, /, **fields: Scalar) -> Observation:
        """One RETAINED record: the bounded ring, its emit-boundary checks, then the lane."""
        with self._recording:
            # The ring checks `kind` against its `Kind`s and refuses another.
            observation = self.ring.emit(cast("Kind", kind), name, value, **fields)
            if self.sink is not None:
                for row in (observation, *self.ring.notes):
                    self.sink(row)
            self.ring.notes.clear()
        return observation

    def signal(self, frame: ProgressFrame) -> None:
        """One LOSSY frame. Not retained, so a flood cannot evict the retained tail."""
        self.position = frame.advance
        if self.sink is not None:
            self.sink(frame)

    def next_handle(self, kind: str) -> str:
        self._counter += 1
        return f"attempt:{self.request_id}/{kind}/{self._counter:04d}"

    def check_open(self, what: str) -> None:
        if self.closed:
            raise CapabilityError(
                f"{what} used after attempt {self.request_id} closed: an escaped service "
                "handle is a typed failure, never a silent write",
                code="escaped_handle",
            )


class _Bound:
    """Common attempt binding for every injected service."""

    __slots__ = ("_attempt",)

    def __init__(self, attempt: Attempt) -> None:
        self._attempt = attempt


# --------------------------------------------------------------------------- encode


@dataclass(frozen=True, slots=True)
class ImageFrame:
    """Raw 8-bit RGB or RGBA pixels — the SDK's own encoder input, so no imaging library
    is required. RGBA saves keep their alpha in PNG and WebP."""

    width: int
    height: int
    pixels: bytes
    mode: Literal["RGB", "RGBA"] = "RGB"

    def __post_init__(self) -> None:
        if self.mode not in ("RGB", "RGBA"):
            raise OutputError(f"image mode {self.mode!r} is not RGB or RGBA", code="frame_mode")
        expect = self.width * self.height * len(self.mode)
        if len(self.pixels) != expect:
            raise OutputError(
                f"image frame is {len(self.pixels)} bytes, expected {expect} "
                f"for {self.width}x{self.height} {self.mode}",
                code="frame_shape",
            )


@dataclass(frozen=True, slots=True)
class SavedAudioFacts:
    """Audio facts re-probed from one committed streaming MP4."""

    codec: str
    profile: str | None
    channels: int
    sample_rate: int
    codec_frame_samples: int
    decoded_samples: int


@dataclass(frozen=True, slots=True)
class SavedVideo:
    """One atomically committed streaming MP4 plus facts re-probed from its bytes."""

    video: VideoFile
    width: int
    height: int
    frame_count: int
    frame_rate: Fraction
    pixel_aspect_ratio: Fraction
    video_codec: str
    video_profile: str | None
    color_primaries: int
    color_transfer: int
    color_matrix: int
    color_range: int
    audio: SavedAudioFacts | None
    submitted_audio_samples: int


def _saved_video(
    asset: VideoFile, facts: _codec.EncodedVideoFacts, samples: int, *, audio: bool
) -> SavedVideo:
    """A committed MP4's facts as its probe read them; `samples` the sound submitted."""
    return SavedVideo(
        video=asset,
        width=facts.width,
        height=facts.height,
        frame_count=facts.frame_count,
        frame_rate=facts.frame_rate,
        pixel_aspect_ratio=facts.pixel_aspect_ratio,
        video_codec=facts.video_codec,
        video_profile=facts.video_profile,
        color_primaries=facts.color_primaries,
        color_transfer=facts.color_transfer,
        color_matrix=facts.color_matrix,
        color_range=facts.color_range,
        audio=(
            SavedAudioFacts(
                codec=facts.audio_codec,
                profile=facts.audio_profile,
                channels=facts.audio_channels,
                sample_rate=facts.audio_sample_rate,
                codec_frame_samples=facts.audio_frame_samples,
                decoded_samples=facts.audio_decoded_samples,
            )
            if audio
            else None
        ),
        submitted_audio_samples=samples,
    )


@runtime_checkable
class _PilLike(Protocol):
    """Structural view of a PIL image — duck-typed, never imported."""

    mode: str
    size: tuple[int, int]
    has_transparency_data: bool

    def tobytes(self) -> bytes: ...

    def convert(self, mode: str) -> _PilLike: ...


def as_frame(image: object) -> ImageFrame:
    """A PIL image of any mode saves as RGBA when it carries transparency, else as RGB."""
    if isinstance(image, ImageFrame):
        return image
    if isinstance(image, _PilLike):
        mode: Literal["RGB", "RGBA"] = "RGBA" if image.has_transparency_data else "RGB"
        try:
            pixels = image if image.mode == mode else image.convert(mode)
        except ValueError as exc:
            raise OutputError(f"image mode {image.mode!r}: {exc}", code="frame_mode") from exc
        width, height = pixels.size
        return ImageFrame(width, height, pixels.tobytes(), mode)
    raise OutputError(
        f"cannot encode {type(image).__name__}: pass an ImageFrame or a PIL image",
        code="frame_type",
    )


def encode_png(frame: ImageFrame) -> bytes:
    """Encode exact RGB or RGBA pixels as lossless PNG."""

    return _codec.encode_png(frame.width, frame.height, frame.pixels, frame.mode)


def settle_frame(attempt: Attempt, handle: str) -> File:
    """Encode ONE registered frame in place: the blob takes the handle's spool name, the
    file takes its size and digest, the raw snapshot goes. The worker's post thread does
    the same over the seam row; this is the in-process form a fake harness uses."""
    frame = attempt.frames.pop(handle)
    asset = attempt.pending[handle]
    data = _codec.encode_frame(frame.codec, frame.facts, frame.raw.read_bytes())
    settled = sum(a.size_bytes for a in attempt.pending.values()) + sum(
        f.charge for f in attempt.frames.values()
    )
    if settled + len(data) > attempt.max_output_bytes:
        raise OutputError(
            f"output {handle} encodes to {len(data)} bytes, bringing the attempt to "
            f"{settled + len(data)} bytes over its {attempt.max_output_bytes}-byte limit",
            code="output_too_large",
        )
    blob = attempt.spool / f"{asset.kind}-{handle.rsplit('/', 1)[-1]}"
    blob.write_bytes(data)
    frame.raw.unlink(missing_ok=True)
    asset.size_bytes = len(data)
    asset.digest = digest_bytes(data)
    asset._local = blob
    return asset


# --------------------------------------------------------------------------- services


class _AuthorEvents(Iterator[DecodedMediaEvent]):
    """An author's media events. What their iterator raises is the author's, never the encoder's."""

    __slots__ = ("_events", "raised")

    def __init__(self, events: Iterable[DecodedMediaEvent]) -> None:
        self._events = iter(events)
        self.raised: Exception | None = None

    def __next__(self) -> DecodedMediaEvent:
        try:
            return next(self._events)
        except Exception as exc:
            self.raised = exc
            raise


def _adopt_image(attempt: Attempt, asset: File) -> None:
    """Register an image value once at a result, child-input or publish boundary.

    Copies share the pending value. Its actual file remains in the invocation's ordinary
    pending inventory; adopting in another invocation never changes that ownership.
    """
    if not isinstance(asset, ImageFile) or asset._image is None:
        return
    image = asset._image
    if image.saved is None:
        attempt.check_open("image value")
        out = Outputs(attempt)
        frame = image.frame
        assert frame is not None
        image.saved = (
            out._register_frame(
                type(asset),
                image.format,
                (frame.pixels,),
                {"width": frame.width, "height": frame.height, "mode": frame.mode},
                charge=len(frame.pixels),
            )
            if attempt.writes
            else out._unwritten_file(type(asset), image.format)
        )
        image.frame = None
    asset._sync_image()


class Outputs(_Bound):
    """Explicit publication, bounded streams and encoded artifacts (``out``).

    Returning a saved value completes it with the invocation. Passing a saved file to a child
    call gives the child its bytes, and the result need not return it then.
    """

    __slots__ = ()

    @property
    def video_audio_frame_samples(self) -> int:
        """The fixed audio codec quantum used by ``save_video_stream``."""

        return _codec.AAC_FRAME_SAMPLES

    def save_audio(
        self, waveform: _codec.Samples, *, sample_rate: int, format: str = "flac"
    ) -> AudioFile:
        self._attempt.check_open("Outputs.save_audio")
        if format != "flac":
            raise OutputError(
                f"audio format {format!r} has no encoder: save it as flac",
                code="encoder_unavailable",
            )
        self._check_rate(sample_rate)
        if not self._attempt.writes:
            return self._unwritten_file(AudioFile, "flac")
        planar, clipped = _codec.snapshot_audio(waveform, self._attempt.max_output_bytes)
        self._clip_row(clipped)
        channels, samples = planar.shape
        return self._register_frame(
            AudioFile,
            "flac",
            (planar.data,),
            {"channels": channels, "samples": samples, "sample_rate": sample_rate},
            charge=len(planar),
        )

    def save_video(
        self,
        frames: _codec.Samples,
        *,
        fps: float,
        audio: _codec.Samples | None = None,
        sample_rate: int | None = None,
        format: str = "mp4",
        keyframe_interval: int | None = None,
    ) -> VideoFile:
        """`keyframe_interval`: frames between keyframes; None, the encoder's default; 1, every
        frame a keyframe, so any frame shows at once when scrubbed (an orbit)."""
        self._attempt.check_open("Outputs.save_video")
        keyframe_interval = _codec.keyframes(keyframe_interval)
        if format != "mp4":
            raise OutputError(
                f"video format {format!r} has no encoder: save it as mp4 (h264+aac)",
                code="encoder_unavailable",
            )
        if not (isinstance(fps, (int, float)) and 0 < fps < 1000 and fps == fps):
            raise OutputError(f"fps {fps!r} is not a positive frame rate", code="frame_rate")
        if not self._attempt.writes:
            return self._unwritten_file(VideoFile, "mp4")
        video = _codec.snapshot_video(frames, self._attempt.max_output_bytes)
        _, height, width, _ = video.shape
        shaped: tuple[int, ...] = getattr(frames, "shape", ())
        if len(shaped) == 4 and (int(shaped[1]), int(shaped[2])) != (height, width):
            self._attempt.warn(
                "video", f"H.264 takes even sides, so it was cut to {width}x{height}"
            )
        planar = None
        if audio is not None:
            if sample_rate is None:
                raise OutputError(
                    "save_video(audio=...) needs sample_rate: a waveform without its clock "
                    "is not muxable",
                    code="audio_rate",
                )
            self._check_rate(sample_rate)
            planar, clipped = _codec.snapshot_audio(audio, self._attempt.max_output_bytes)
            self._clip_row(clipped)
        facts: dict[str, JsonValue] = {
            "shape": list(video.shape),
            "fps": float(fps),
            "video_bytes": len(video),
            "audio_channels": planar.shape[0] if planar is not None else 0,
            "audio_samples": planar.shape[1] if planar is not None else 0,
            "sample_rate": int(sample_rate or 0),
        }
        if keyframe_interval is not None:
            facts["keyframe_interval"] = keyframe_interval
        parts = (video.data,) if planar is None else (video.data, planar.data)
        # h264/aac are lossy: the raw snapshot bounds nothing about the container, so the
        # registration charges nothing and the post phase bounds the encoded bytes.
        return self._register_frame(VideoFile, "mp4", parts, facts, charge=0)

    def save_video_stream(
        self, events: Iterator[DecodedMediaEvent], *, keyframe_interval: int | None = None
    ) -> SavedVideo:
        """Consume one canonical event stream into one bounded, probed, atomic MP4.
        `keyframe_interval` as `save_video`'s; None, a keyframe a second."""
        self._attempt.check_open("Outputs.save_video_stream")
        keyframe_interval = _codec.keyframes(keyframe_interval)
        _codec.require_encoder()
        source = _AuthorEvents(events)
        try:
            header = next(source)
        except StopIteration:
            raise OutputError("streaming video has no header", code="media_header") from None
        if not isinstance(header, DecodedMediaHeader) or header.video is None:
            raise OutputError(
                "streaming video must begin with one video header", code="media_header"
            )
        video_format = header.video
        rate = video_format.nominal_frame_rate
        if rate is None or not 0 < rate < 1000:
            self._attempt.warn("video", "it names no frame rate this can write; written at 24 fps")
            rate = Fraction(24)
        width, height = video_format.width, video_format.height
        even = (width - width % 2, height - height % 2)
        if even != (width, height):
            self._attempt.warn(
                "video",
                f"H.264 takes even sides, so {width}x{height} was cut to {even[0]}x{even[1]}",
            )
        audio_format = header.audio

        def feed(encoder: _codec.StreamingMP4Encoder) -> int:
            # A source's clock needn't start at 0, hold one rate or start its sound with its first
            # frame: the first frame is 0, each frame takes the next slot of `rate`, and the sound
            # is placed once against the first frame, then runs on.
            audio_samples = 0
            first: Fraction | None = None
            early: list[DecodedMediaEvent] = []

            def write_sound(chunk: DecodedMediaEvent) -> int:
                assert first is not None
                planar = self._audio_planar(audio_format, chunk, audio_samples, clocked=False)
                if audio_samples or not isinstance(chunk, DecodedAudioChunk):
                    encoder.write_audio(planar)
                    return audio_samples + planar.shape[1]
                lead = round((chunk.start_time - first) * chunk.sample_rate)
                if lead > 0:
                    silence = (bytes(lead * 4),) * chunk.channels
                    encoder.write_audio(_codec.audio_chunk(silence, lead)[0])
                    encoder.write_audio(planar)
                    return lead + planar.shape[1]
                if -lead >= chunk.sample_count:
                    return 0
                kept = tuple(pcm[-lead * 4 :] for pcm in chunk.pcm_f32le)
                encoder.write_audio(_codec.audio_chunk(kept, chunk.sample_count + lead)[0])
                return chunk.sample_count + lead

            for event in source:
                self._attempt.check_open("Outputs.save_video_stream")
                if isinstance(event, DecodedMediaHeader):
                    raise OutputError(
                        "streaming video contains a second header", code="media_header"
                    )
                if not isinstance(event, DecodedVideoFrame):
                    if first is None:
                        early.append(event)
                    else:
                        audio_samples = write_sound(event)
                    continue
                if (
                    event.width != video_format.width
                    or event.height != video_format.height
                    or event.time_base != video_format.time_base
                    or event.pixel_aspect_ratio != video_format.pixel_aspect_ratio
                    or event.color_primaries != video_format.color_primaries
                    or event.color_transfer != video_format.color_transfer
                    or event.color_matrix != video_format.color_matrix
                    or event.color_range != video_format.color_range
                ):
                    raise OutputError(
                        "streaming video frame differs from its header", code="frame_shape"
                    )
                first = event.start_time if first is None else first
                if abs(event.start_time - first - encoder.video_frames / rate) * rate > 1:
                    self._attempt.warn(
                        "video",
                        f"its frames aren't on a constant clock; written at {float(rate):g} fps, "
                        "so its timing is evened out",
                    )
                encoder.write_video(_codec.even_rgb(event.rgb, width, height))
                for chunk in early:
                    audio_samples = write_sound(chunk)
                early.clear()
            return audio_samples

        return self._save_mp4(
            _VideoFormat(
                width=even[0],
                height=even[1],
                frame_rate=rate,
                pixel_aspect_ratio=video_format.pixel_aspect_ratio,
                color_primaries=video_format.color_primaries,
                color_transfer=video_format.color_transfer,
                color_matrix=video_format.color_matrix,
                color_range=video_format.color_range,
            ),
            audio_format,
            source,
            feed,
            keyframe_interval=keyframe_interval,
        )

    def save_video_concat(
        self,
        videos: Sequence[VideoFile],
        soundtrack: Callable[[Sequence[int]], Iterator[DecodedMediaEvent]],
    ) -> SavedVideo:
        """Join H.264 videos by packet copy under one newly encoded soundtrack.

        No picture is decoded or encoded. Every video must be one H.264 track with the same
        parameters, starting on a keyframe, on a zero-based fixed frame clock; otherwise it
        refuses `video_copy_incompatible` before `soundtrack` is called. `soundtrack` receives
        each video's frame count and returns an audio-only header and its chunks on the
        zero-based sample clock, encoded as `save_video_stream` encodes audio.
        """
        self._attempt.check_open("Outputs.save_video_concat")
        _codec.require_encoder()
        if not videos:
            raise OutputError("a joined video needs at least one video", code="media_header")
        if self._attempt.writes:
            for video in videos:
                if (
                    not isinstance(video, VideoFile)
                    or video._local is None
                    or video._attempt != self._attempt.request_id
                ):
                    raise CapabilityError(
                        "joined videos must be hydrated inputs of this attempt", code="foreign_asset"
                    )
                video._check_file()
            rate, frames = _codec.copy_frames(cast(Path, video._local) for video in videos)
        else:
            shapes = [self._shape(video) for video in videos]
            rate, frames = shapes[0].frame_rate, tuple(shape.frame_count for shape in shapes)
        source = _AuthorEvents(soundtrack(frames))
        header = next(source, None)
        if (
            not isinstance(header, DecodedMediaHeader)
            or header.video is not None
            or not header.audio
        ):
            raise OutputError(
                "a joined soundtrack must begin with an audio header", code="media_header"
            )
        # The one join writer (cl-1210), on a group's GPU 0 and its other GPUs alike, so both take the same handles: each
        # video's stretch of the soundtrack goes in with it.
        join = self.join_video(header.audio)
        pending: DecodedMediaEvent | None = next(source, None)
        ends = list(accumulate(Fraction(count) / rate for count in frames))

        def stretch(end: Fraction | None) -> Iterator[DecodedMediaEvent]:
            nonlocal pending
            while pending is not None and (
                end is None
                or not isinstance(pending, DecodedAudioChunk)  # refused when written
                or pending.start_time < end
            ):
                yield pending
                pending = next(source, None)

        def until(end: Fraction | None) -> Callable[[int], Iterator[DecodedMediaEvent]]:
            return lambda _: stretch(end)

        try:
            for index, video in enumerate(videos):
                last = index + 1 == len(videos)
                join.add(video, until(None if last else ends[index]), last=last)
            return join.finish()
        except Exception as exc:
            if isinstance(exc, AuthorError) or exc is source.raised:
                raise
            raise OutputError(
                f"joined video failed: {type(exc).__name__}: {exc}", code="output_encode"
            ) from exc

    def join_video(self, audio: DecodedAudioFormat | None) -> VideoJoin:
        """A packet-copy join that grows one video at a time, for publishing as it grows.

        Each `append` copies one more H.264 video's packets (no picture is decoded or encoded)
        with its stretch of `audio`, the one soundtrack encoded across the join, and returns
        the video joined so far, publishable with `publish` as a normal indexed MP4 snapshot.
        Each revision copies encoded packets; internal fragments keep append work incremental.
        `last=True` or `finish` also flushes the soundtrack;
        `finish` returns the last revision byte for byte when the last append said `last=True`.
        """
        self._attempt.check_open("Outputs.join_video")
        _codec.require_encoder()
        return VideoJoin(self, audio) if self._attempt.writes else _UnwrittenJoin(self, audio)

    def splice_video(
        self,
        source: VideoFile,
        start: int,
        end: int | None = None,
        window: Iterable[DecodedMediaEvent] = (),
    ) -> SavedVideo:
        """`source` with its frames `start` to before `end` (its last, by default) replaced by
        `window`'s; every other packet of picture and sound is the source's, byte for byte.

        Pictures are encoded again only between the last point before `start` that no reordered
        frame crosses (`start` itself without B-frames) and the first IDR from `end`, at the
        source's profile, level, pixel format, colour and frame clock; sound over the AAC frames
        within two of each seam. `window` is a stream as `save_video_stream` takes: display-
        oriented frames, one per source frame slot, scaled to the source's size, and sound placed
        against its first frame, converted to the source's rate and channels and cut or padded to
        its frames. Without frames it cuts `start`-`end` out; `start == end` inserts. A blend
        across a seam is the caller's: put the mixed frames and sound in the window. When the
        window changes the length, the sound after it moves with its picture to the nearest AAC
        frame (within 512 samples). Refuses `video_copy_incompatible` unless `source` is one H.264
        track on a fixed frame clock, no frame hidden by an edit list, with at most one mono or
        stereo AAC-LC track.
        """
        self._attempt.check_open("Outputs.splice_video")
        _codec.require_encoder()
        events = _AuthorEvents(window)
        header = next(events, None)
        if header is not None and (
            not isinstance(header, DecodedMediaHeader) or header.video is None
        ):
            raise OutputError("a window must begin with one video header", code="media_header")
        sound = header.audio if header is not None else None
        if not self._attempt.writes:
            return self._unwritten_splice(source, start, end, events)
        if (
            not isinstance(source, VideoFile)
            or source._local is None
            or source._attempt != self._attempt.request_id
        ):
            raise CapabilityError(
                "a spliced video must be a hydrated input of this attempt", code="foreign_asset"
            )
        source._check_file()
        handle = self._attempt.next_handle(VideoFile.kind)
        tail = handle.rsplit("/", 1)[-1]
        temporary = self._attempt.spool / f".video-{tail}.partial"
        final = self._attempt.spool / f"video-{tail}"
        splice: _splice.VideoSplice | None = None
        try:
            splice = _splice.VideoSplice(
                source._local,
                temporary,
                start,
                end,
                scratch=self._attempt.spool / f".video-{tail}.run",
                max_bytes=self._attempt.max_output_bytes,
            )
            written = 0
            for event in events:
                self._attempt.check_open("Outputs.splice_video")
                if isinstance(event, DecodedVideoFrame):
                    splice.write_video(event.rgb, event.width, event.height, event.start_time)
                elif isinstance(event, DecodedAudioChunk):
                    planar = self._audio_planar(sound, event, written, clocked=False)
                    splice.write_audio(planar, event.sample_rate, event.start_time)
                    written += planar.shape[1]
                else:
                    raise OutputError("a window contains a second header", code="media_header")
            done = splice.finish()
            if splice.scaled is not None:
                width, height = splice.scaled
                self._attempt.warn(
                    "video",
                    f"the window is {width}x{height}, so it is scaled to the source's "
                    f"{splice.size[0]}x{splice.size[1]}",
                )
            if written and splice.sound is None:
                self._attempt.warn("audio", "the source has no sound, so the window's is dropped")
            return self._commit_mp4(
                handle, temporary, final, done.facts, done.samples, audio=splice.sound is not None
            )
        except Exception as exc:
            if isinstance(exc, AuthorError) or exc is events.raised:
                raise
            raise OutputError(
                f"video splice failed: {type(exc).__name__}: {exc}", code="output_encode"
            ) from exc
        finally:
            if splice is not None:
                splice.close()
            temporary.unlink(missing_ok=True)
            if handle not in self._attempt.pending:
                final.unlink(missing_ok=True)

    def _unwritten_splice(
        self,
        source: VideoFile,
        start: int,
        end: int | None,
        events: Iterator[DecodedMediaEvent],
    ) -> SavedVideo:
        """`splice_video` on a group's other GPU: the window runs, nothing is read or written."""
        shape = self._shape(source)
        frames = sum(isinstance(event, DecodedVideoFrame) for event in events)
        end = shape.frame_count if end is None else end
        sound = (
            shape.audio
            if isinstance(shape, SavedVideo)
            else SavedAudioFacts(
                shape.audio_codec,
                shape.audio_profile,
                shape.audio_channels,
                shape.audio_sample_rate,
                shape.audio_frame_samples,
                shape.audio_decoded_samples,
            )
            if shape.audio_codec
            else None
        )
        samples = 0
        if sound is not None:
            moved = round(
                Fraction(frames - (end - start), 1) / shape.frame_rate * sound.sample_rate
            )
            if end < shape.frame_count:
                moved = _codec.AAC_FRAME_SAMPLES * round(Fraction(moved, _codec.AAC_FRAME_SAMPLES))
            samples = sound.decoded_samples + moved
        handle = self._attempt.next_handle(VideoFile.kind)
        count = shape.frame_count - (end - start) + frames
        return self._unwritten(handle, _Picture.of(shape), sound, count, samples)

    def _unwritten(
        self,
        handle: str,
        picture: _Picture,
        audio: DecodedAudioFormat | SavedAudioFacts | None,
        frames: int,
        samples: int,
    ) -> SavedVideo:
        """A video saved on a group's other GPU: its asset and the facts GPU 0's would have."""
        saved = SavedVideo(
            video=VideoFile(handle, media_type="video/mp4", attempt=self._attempt.request_id),
            width=picture.width,
            height=picture.height,
            frame_count=frames,
            frame_rate=picture.frame_rate,
            pixel_aspect_ratio=picture.pixel_aspect_ratio,
            video_codec="h264",
            video_profile=None,
            color_primaries=picture.color_primaries,
            color_transfer=picture.color_transfer,
            color_matrix=picture.color_matrix,
            color_range=picture.color_range,
            audio=(
                SavedAudioFacts(
                    "aac",
                    None,
                    audio.channels,
                    audio.sample_rate,
                    _codec.AAC_FRAME_SAMPLES,
                    samples,
                )
                if audio is not None
                else None
            ),
            submitted_audio_samples=samples,
        )
        self._attempt.pending[handle] = saved.video
        self._attempt.unwritten[handle] = saved
        return saved

    def _shape(self, video: VideoFile) -> SavedVideo | _codec.EncodedVideoFacts:
        """A video's facts on a group's other GPU: its own unwritten save's, or an input's probe."""
        if (saved := self._attempt.unwritten.get(video.ref)) is not None:
            return saved
        if video._local is None:
            raise CapabilityError(
                "joined videos must be hydrated inputs of this attempt", code="foreign_asset"
            )
        return _codec.probe_mp4(video._local)

    def _write_audio(
        self,
        encoder: _codec.StreamingMP4Encoder,
        audio_format: DecodedAudioFormat | None,
        event: DecodedMediaEvent,
        written: int,
    ) -> int:
        """One chunk on the declared format and sample clock; the samples now written."""
        planar = self._audio_planar(audio_format, event, written)
        encoder.write_audio(planar)
        return written + planar.shape[1]

    def _audio_planar(
        self,
        audio_format: DecodedAudioFormat | None,
        event: DecodedMediaEvent,
        written: int,
        *,
        clocked: bool = True,
    ) -> _codec.Planar:
        """One chunk checked against the declared format and, when `clocked`, continuing the sample
        clock."""
        if not isinstance(event, DecodedAudioChunk):
            raise OutputError(
                f"streaming video received {type(event).__name__}, not a media event",
                code="media_event",
            )
        if audio_format is None:
            raise OutputError("streaming video contains undeclared audio", code="audio_absent")
        if (
            event.channels != audio_format.channels
            or event.sample_rate != audio_format.sample_rate
            or event.channel_layout != audio_format.channel_layout
            or event.channel_names != audio_format.channel_names
            or event.time_base != audio_format.time_base
        ):
            raise OutputError("streaming audio chunk differs from its header", code="audio_format")
        expected = Fraction(written, audio_format.sample_rate)
        if clocked and event.start_time != expected:
            raise OutputError(
                f"streaming audio starts at {event.start_time}, expected {expected}",
                code="audio_discontinuity",
            )
        planar, clipped = _codec.audio_chunk(event.pcm_f32le, event.sample_count)
        self._clip_row(clipped)
        return planar

    def _save_mp4(
        self,
        video: _VideoFormat,
        audio_format: DecodedAudioFormat | None,
        source: _AuthorEvents,
        feed: Callable[[_codec.StreamingMP4Encoder], int],
        *,
        keyframe_interval: int | None = None,
    ) -> SavedVideo:
        """Write, probe and atomically register one MP4; `feed` writes `source` and returns
        its audio samples. Only encoder failures become `output_encode`."""
        handle = self._attempt.next_handle(VideoFile.kind)
        if not self._attempt.writes:
            counted = _Unwritten()
            # the author's events still run: only the encode is gone
            samples = feed(cast(_codec.StreamingMP4Encoder, counted))
            return self._unwritten(handle, _Picture(**video), audio_format, counted.video_frames, samples)
        tail = handle.rsplit("/", 1)[-1]
        temporary = self._attempt.spool / f".video-{tail}.partial"
        final = self._attempt.spool / f"video-{tail}"
        encoder: _codec.StreamingMP4Encoder | None = None
        finished = False
        registered = False
        try:
            encoder = _codec.StreamingMP4Encoder(
                temporary,
                **video,
                max_bytes=self._attempt.max_output_bytes,
                audio_channels=audio_format.channels if audio_format is not None else 0,
                audio_sample_rate=audio_format.sample_rate if audio_format is not None else 0,
                keyframe_interval=keyframe_interval,
            )
            audio_samples = feed(encoder)
            if audio_format is not None and audio_samples == 0:
                raise OutputError(
                    "streaming video declared audio but yielded no samples", code="audio_shape"
                )
            frame_count = encoder.video_frames
            facts = encoder.finish()
            finished = True
            if (
                facts.width != video["width"]
                or facts.height != video["height"]
                or facts.frame_count != frame_count
                or facts.frame_rate != video["frame_rate"]
                or facts.pixel_aspect_ratio != video["pixel_aspect_ratio"]
                or facts.color_primaries != video["color_primaries"]
                or facts.color_transfer != video["color_transfer"]
                or facts.color_matrix != video["color_matrix"]
                or facts.color_range != video["color_range"]
                or facts.video_codec != "h264"
                or (audio_format is None and facts.audio_codec)
                or (audio_format is not None and facts.audio_codec != "aac")
                or (
                    audio_format is not None
                    and (
                        facts.audio_channels != audio_format.channels
                        or facts.audio_sample_rate != audio_format.sample_rate
                        or facts.audio_frame_samples != self.video_audio_frame_samples
                    )
                )
                or facts.audio_decoded_samples != audio_samples
            ):
                raise OutputError(
                    "streaming MP4 probe disagrees with submitted media: "
                    f"submitted frames={frame_count} rate={video['frame_rate']} "
                    f"audio={audio_samples}; probed {facts}",
                    code="output_probe",
                )

            saved = self._commit_mp4(
                handle, temporary, final, facts, audio_samples, audio=audio_format is not None
            )
            registered = True
            return saved
        except Exception as exc:
            if isinstance(exc, AuthorError) or exc is source.raised:
                raise
            raise OutputError(
                f"streaming video encode failed: {type(exc).__name__}: {exc}",
                code="output_encode",
            ) from exc
        finally:
            if temporary.exists():
                if encoder is not None and not finished:
                    encoder.abort()
                else:
                    temporary.unlink(missing_ok=True)
            if not registered:
                final.unlink(missing_ok=True)

    def _commit_mp4(
        self,
        handle: str,
        temporary: Path,
        final: Path,
        facts: _codec.EncodedVideoFacts,
        samples: int,
        *,
        audio: bool,
    ) -> SavedVideo:
        """Register a written, probed MP4 as this attempt's output `handle`, atomically."""
        size, digest = self._measure_file(temporary)
        if self._pending_bytes() + size > self._attempt.max_output_bytes:
            raise OutputError(
                "streaming output would cross the attempt aggregate output limit",
                code="output_too_large",
            )
        os.link(temporary, final)
        self._fsync_directory(final.parent)
        temporary.unlink()
        asset = VideoFile(
            handle,
            media_type="video/mp4",
            size_bytes=size,
            digest=digest,
            local=final,
            attempt=self._attempt.request_id,
        )
        self._attempt.pending[handle] = asset
        return _saved_video(asset, facts, samples, audio=audio)

    @staticmethod
    def _check_rate(sample_rate: object) -> None:
        if not (isinstance(sample_rate, int) and 0 < sample_rate <= 384_000):
            raise OutputError(
                f"sample_rate {sample_rate!r} is not a positive sample rate", code="audio_rate"
            )

    def _clip_row(self, clipped: int) -> None:
        """The encoder's clamp is runtime policy, so it is VISIBLE as an adjustment row —
        never a silent rewrite of the author's waveform."""
        if clipped:
            self._attempt.rows.append(
                AdjustmentRow(
                    "clamp",
                    "audio",
                    f"{clipped} samples outside [-1, 1]",
                    "clamped to [-1, 1]",
                    "encoder input range is [-1, 1]; excursions are clamped and counted",
                    source="policy",
                )
            )

    def publish(self, output: str, asset: File, *, label: str = "") -> None:
        """Show `asset` to the run's owner now, as a product of `output`: a file field of
        this function's declared result (any other name warns and drops the product). A single
        field's product is replaced by each publish; a `list[...]` field grows by one.
        Returning the result is the last publish, so the returned value keeps what was
        published (a list extends it). `label` is for people: its first 256 characters,
        printable ASCII (others read "?"). A child call's publishes are not shown; its parent
        publishes what it wants seen. An `ImageFile.from_image` value is encoded here."""
        attempt = self._attempt
        attempt.check_open("Outputs.publish")
        if not isinstance(asset, File):
            raise OutputError("publish takes one saved or received asset", code="output_kind")
        _adopt_image(attempt, asset)
        # The log carries printable ASCII: anything else reads as "?", never a refusal.
        label = "".join(char if 0x20 <= ord(char) <= 0x7E else "?" for char in label[:256])
        # Published or dropped, the author meant it as a product, never an unreturned save.
        attempt.shown.add(asset.ref)
        if attempt.outputs is not None and output not in attempt.outputs:
            declared = ", ".join(sorted(attempt.outputs)) or "none"
            self._drop(output, f"its result declares file outputs: {declared}")
            return
        if asset.ref in attempt.frames:
            settle_frame(attempt, asset.ref)
            _adopt_image(attempt, asset)
        request = Publish(
            output=output,
            label=label,
            asset_ref=asset.ref,
            asset_kind=asset.kind,
            media_type=asset.media_type,
            size_bytes=asset.size_bytes,
            digest=asset.digest,
            parts=attempt.parts.get(asset.ref, ()),
        )
        if attempt.publish is None:
            attempt.published.append(request)
        else:
            answer = attempt.publish(request)
            if answer.code == "output_undeclared":
                self._drop(output, answer.detail)
                return
            if not answer.ok:
                raise OutputError(
                    answer.detail or "the worker refused the publish", code=answer.code
                )

    def _drop(self, output: str, why: str) -> None:
        """An undeclared output warns and drops its product; the run goes on (unknown fields
        warn, never fail). The warning reaches the run log and a CPU test of the package."""
        self._attempt.emit("log", "undeclared output dropped", "warn", output=output, reason=why)
        warnings.warn(f"publish to undeclared output {output!r} dropped: {why}", stacklevel=3)

    @overload
    def save_bytes(self, data: bytes, *, media_type: VideoMedia) -> VideoFile: ...
    @overload
    def save_bytes(self, data: bytes, *, media_type: ImageMedia) -> ImageFile: ...
    @overload
    def save_bytes(self, data: bytes, *, media_type: AudioMedia) -> AudioFile: ...
    @overload
    def save_bytes(self, data: bytes, *, media_type: str) -> File: ...
    def save_bytes(self, data: bytes, *, media_type: str) -> File:
        """Encoded bytes as they are, typed by their media type: `video/mp4` is a `VideoFile`,
        which a `VideoFile` result field takes; a type no kind reads is a `File`."""
        return self._register(data, _saved(media_type), media_type)

    def save_tree(self, path: Path | str) -> Tree:
        """Snapshot regular files now; native retention commits after the handler returns."""
        self._attempt.check_open("Outputs.save_tree")
        source = Path(path)
        if source.is_symlink() or not source.is_dir():
            raise OutputError("output tree must be a regular directory", code="output_tree")
        handle = self._attempt.next_handle("tree")
        if not self._attempt.writes:
            tree = Tree(handle, root=source, attempt=self._attempt.request_id)
            self._attempt.pending_trees[handle] = tree
            return tree
        target = self._attempt.spool / f"tree-{handle.rsplit('/', 1)[-1]}"
        target.mkdir()
        available = self._attempt.max_output_bytes - self._pending_bytes()
        count, total = 0, 0
        try:
            for directory, dirs, files in os.walk(source, followlinks=False):
                current = Path(directory)
                if any((current / name).is_symlink() for name in dirs):
                    raise OutputError("output tree cannot contain symlinks", code="output_tree")
                for name in sorted(files):
                    count += 1
                    if count > 8192:
                        raise OutputError("output tree exceeds its file bound", code="output_tree")
                    original = current / name
                    fd = os.open(original, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                    with os.fdopen(fd, "rb") as reader:
                        if not stat.S_ISREG(os.fstat(reader.fileno()).st_mode):
                            raise OutputError(
                                "output tree requires regular files", code="output_tree"
                            )
                        dest = target / original.relative_to(source)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with dest.open("xb") as writer:
                            while chunk := reader.read(min(1 << 20, available - total + 1)):
                                total += len(chunk)
                                if total > available:
                                    raise OutputError(
                                        "output tree exceeds its byte grant",
                                        code="output_too_large",
                                    )
                                writer.write(chunk)
            if not count:
                raise OutputError("output tree must contain at least one file", code="output_tree")
            tree = Tree(handle, root=target, attempt=self._attempt.request_id)
            tree.size_bytes = total
            self._attempt.pending_trees[handle] = tree
            return tree
        except Exception:
            shutil.rmtree(target)
            raise

    @overload
    def save_file(self, path: Path | str, *, media_type: VideoMedia) -> VideoFile: ...
    @overload
    def save_file(self, path: Path | str, *, media_type: ImageMedia) -> ImageFile: ...
    @overload
    def save_file(self, path: Path | str, *, media_type: AudioMedia) -> AudioFile: ...
    @overload
    def save_file(self, path: Path | str, *, media_type: str = ...) -> File: ...
    def save_file(self, path: Path | str, *, media_type: str = "application/octet-stream") -> File:
        """Copies immediately: a MUTABLE AUTHOR PATH is never retained (§3.4 step 2). Typed as
        `save_bytes` types its bytes."""
        if not self._attempt.writes:
            return self._unwritten_file(_saved(media_type), media_type)
        return self._register(Path(path).read_bytes(), _saved(media_type), media_type)

    def temporary_file(self, suffix: str = "") -> Path:
        """A bounded attempt-spool target for encoders that need a filesystem path.

        Becomes an output only when a save converts it; otherwise it dies with the spool.
        No general scratch directory exists for packages.
        """
        self._attempt.check_open("Outputs.temporary_file")
        tmp = self._attempt.spool / "tmp"
        tmp.mkdir(exist_ok=True)
        return tmp / f"{self._attempt.next_handle('tmp').rsplit('/', 1)[-1]}{suffix}"

    def _register(self, data: bytes, kind: type[A], media_type: str) -> A:
        self._attempt.check_open("Outputs.save")
        if self._pending_bytes() + len(data) > self._attempt.max_output_bytes:
            raise OutputError(
                f"output would bring the attempt to {self._pending_bytes() + len(data)} bytes, "
                f"over its {self._attempt.max_output_bytes}-byte aggregate limit",
                code="output_too_large",
            )
        if not self._attempt.writes:
            return self._unwritten_file(kind, media_type)
        handle = self._attempt.next_handle(kind.kind)
        blob = self._attempt.spool / f"{kind.kind}-{handle.rsplit('/', 1)[-1]}"
        blob.write_bytes(data)
        asset = kind(
            handle,
            media_type=media_type,
            size_bytes=len(data),
            digest=digest_bytes(data),
            local=blob,
            attempt=self._attempt.request_id,
        )
        self._attempt.pending[handle] = asset
        return asset

    def _register_frame(
        self,
        kind: type[A],
        codec: str,
        parts: tuple[Buffer, ...],
        facts: dict[str, JsonValue],
        *,
        charge: int,
    ) -> A:
        """REGISTER a host frame: the raw snapshot lands in the spool, the aggregate ceiling
        is charged now, and the codec runs later — in the worker's post phase, or here
        when the attempt settles at the save. `parts` are written back to back: the spool
        write is the one host copy, never a concatenation before it."""
        self._attempt.check_open("Outputs.save")
        if self._pending_bytes() + charge > self._attempt.max_output_bytes:
            raise OutputError(
                f"output would bring the attempt to {self._pending_bytes() + charge} bytes, "
                f"over its {self._attempt.max_output_bytes}-byte aggregate limit",
                code="output_too_large",
            )
        handle = self._attempt.next_handle(kind.kind)
        path = self._attempt.spool / f"{kind.kind}-{handle.rsplit('/', 1)[-1]}.raw"
        raw_bytes = 0
        with path.open("wb") as spool:
            for part in parts:
                raw_bytes += spool.write(part)
        frame = HostFrame(handle, codec, path, raw_bytes, charge, facts)
        asset = kind(handle, media_type=frame.media_type, attempt=self._attempt.request_id)
        self._attempt.pending[handle] = asset
        self._attempt.frames[handle] = frame
        if self._attempt.settle_at_save:
            settle_frame(self._attempt, handle)
        return asset

    def _unwritten_file(self, kind: type[A], codec: str) -> A:
        """A save on a group's other GPU: GPU 0's is the run's, so this one names its asset and
        reads, copies, encodes and writes nothing."""
        self._attempt.check_open("Outputs.save")
        handle = self._attempt.next_handle(kind.kind)
        media_type = _codec.FRAME_MEDIA_TYPES.get(codec, codec)
        unwritten = kind(handle, media_type=media_type, attempt=self._attempt.request_id)
        self._attempt.pending[handle] = unwritten
        return unwritten

    def _pending_bytes(self) -> int:
        return (
            sum(asset.size_bytes for asset in self._attempt.pending.values())
            + sum(tree.size_bytes for tree in self._attempt.pending_trees.values())
            + sum(frame.charge for frame in self._attempt.frames.values())
        )

    @staticmethod
    def _measure_file(path: Path) -> tuple[int, str]:
        digest = hashlib.blake2b(digest_size=16)
        length = 0
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1 << 20), b""):
                length += len(chunk)
                digest.update(chunk)
        return length, "blake2b:" + digest.hexdigest()

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        if os.name != "posix":
            return
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


class VideoJoin:
    """`Outputs.join_video`: a packet-copy join published as it grows (`_codec.GrowingMP4`).
    Each revision is published as its parts, every `mdat` then its index, so the next revision
    keeps all of this one's but the index and a reader holding it reads only what's new."""

    def __init__(self, outputs: Outputs, audio: DecodedAudioFormat | None) -> None:
        self._outputs, self._attempt, self._audio = outputs, outputs._attempt, audio
        self._written = 0
        directory = (
            self._attempt.spool / f"join-{self._attempt.next_handle('join').rsplit('/', 1)[-1]}"
        )
        directory.mkdir()
        self._join = _codec.GrowingMP4(
            directory,
            audio_channels=audio.channels if audio is not None else 0,
            audio_sample_rate=audio.sample_rate if audio is not None else 0,
            max_bytes=self._attempt.max_output_bytes,
        )

    def append(
        self,
        video: VideoFile,
        soundtrack: Callable[[int], Iterable[DecodedMediaEvent]] = lambda frames: (),
        *,
        last: bool = False,
    ) -> VideoFile:
        """Join `video` after the others with its stretch of the soundtrack: the audio chunks
        `soundtrack` returns given the video's frame count, continuing the joined sample
        clock. Each returned revision has a duration and seek index. `last` also closes
        the soundtrack; neither publishing nor closing re-encodes the joined media."""
        self._attempt.check_open("VideoJoin.append")
        self.add(video, soundtrack, last=last)
        return self._revision()

    def add(
        self,
        video: VideoFile,
        soundtrack: Callable[[int], Iterable[DecodedMediaEvent]],
        *,
        last: bool = False,
    ) -> None:
        """`append` without a revision to publish."""
        if (
            not isinstance(video, VideoFile)
            or video._local is None
            or video._attempt != self._attempt.request_id
        ):
            raise CapabilityError(
                "joined videos must be hydrated inputs of this attempt", code="foreign_asset"
            )
        video._check_file()

        def planars(frames: int) -> Iterator[_codec.Planar]:
            for event in soundtrack(frames):
                planar = self._outputs._audio_planar(self._audio, event, self._written)
                self._written += planar.shape[1]
                yield planar

        self._join.append(video._local, planars, last=last)
        video._check_file()
        # Its bytes live on in the joined video: a saved segment need not be returned.
        self._attempt.shown.add(video.ref)

    def finish(self) -> SavedVideo:
        """The joined video, registered as this attempt's output: the last revision byte for
        byte, its parts the same, so publishing it again costs nothing."""
        self._attempt.check_open("VideoJoin.finish")
        if self._audio is not None and self._join.parts and not self._written:
            raise OutputError("the joined video declared audio but was given no samples", code="audio_shape")
        parts = self._join.finish()
        handle = self._attempt.next_handle(VideoFile.kind)
        tail = handle.rsplit("/", 1)[-1]
        # Written whole under a temporary name, then named durably: a crash leaves no half take under the final one.
        temporary = self._attempt.spool / f".video-{tail}.partial"
        final = self._attempt.spool / f"video-{tail}"
        try:
            with temporary.open("xb") as writer:
                for part, _ in parts:
                    with part.open("rb") as reader:
                        shutil.copyfileobj(reader, writer, 1 << 20)
                writer.flush()
                os.fsync(writer.fileno())
            facts = _codec.probe_mp4(temporary)
            if facts.frame_count != self._join.frames or (
                self._audio is not None and facts.audio_decoded_samples != self._written
            ):
                raise OutputError(
                    f"joined MP4 probe disagrees: {facts.frame_count} frames of {self._join.frames}, "
                    f"{facts.audio_decoded_samples} samples of {self._written}",
                    code="output_probe",
                )
            size, digest = self._outputs._measure_file(temporary)
            if self._outputs._pending_bytes() + size > self._attempt.max_output_bytes:
                raise OutputError(
                    "the joined video would cross the attempt aggregate output limit",
                    code="output_too_large",
                )
            os.link(temporary, final)
            self._outputs._fsync_directory(final.parent)
        finally:
            temporary.unlink(missing_ok=True)
        asset = VideoFile(
            handle,
            media_type="video/mp4",
            size_bytes=size,
            digest=digest,
            local=final,
            attempt=self._attempt.request_id,
        )
        self._attempt.pending[handle] = asset
        self._attempt.parts[handle] = _published(parts)
        return SavedVideo(
            video=asset,
            width=facts.width,
            height=facts.height,
            frame_count=facts.frame_count,
            frame_rate=facts.frame_rate,
            pixel_aspect_ratio=facts.pixel_aspect_ratio,
            video_codec=facts.video_codec,
            video_profile=facts.video_profile,
            color_primaries=facts.color_primaries,
            color_transfer=facts.color_transfer,
            color_matrix=facts.color_matrix,
            color_range=facts.color_range,
            audio=(
                SavedAudioFacts(
                    codec=facts.audio_codec,
                    profile=facts.audio_profile,
                    channels=facts.audio_channels,
                    sample_rate=facts.audio_sample_rate,
                    codec_frame_samples=facts.audio_frame_samples,
                    decoded_samples=facts.audio_decoded_samples,
                )
                if self._audio is not None
                else None
            ),
            submitted_audio_samples=self._written,
        )

    def _revision(self) -> VideoFile:
        """The join so far, to publish: its parts, whose bytes are one indexed MP4."""
        parts = self._join.revision()
        handle = self._attempt.next_handle("revision")
        revision = VideoFile(
            handle,
            media_type="video/mp4",
            size_bytes=sum(part.stat().st_size for part, _ in parts),
            attempt=self._attempt.request_id,
        )
        self._attempt.parts[handle] = _published(parts)
        return revision


def _published(parts: Sequence[tuple[Path, int]]) -> tuple[PublishPart, ...]:
    """A join's parts as a publish names them: by their place in the spool, each with its media time."""
    return tuple(
        PublishPart(local=f"{part.parent.name}/{part.name}", duration_us=micros)
        for part, micros in parts
    )


class _Unwritten:
    """What a save on a group's other GPU feeds its events into: it counts frames, no more."""

    def __init__(self) -> None:
        self.video_frames = 0

    def write_video(self, rgb: object) -> None:
        self.video_frames += 1

    def write_audio(self, planar: object) -> None:
        return None


@dataclass(frozen=True, slots=True)
class _Picture:
    """A video's picture facts, which a save a group's other GPU does not write still states."""

    width: int
    height: int
    frame_rate: Fraction
    pixel_aspect_ratio: Fraction
    color_primaries: int
    color_transfer: int
    color_matrix: int
    color_range: int

    @classmethod
    def of(cls, shape: SavedVideo | _codec.EncodedVideoFacts) -> _Picture:
        return cls(
            shape.width,
            shape.height,
            shape.frame_rate,
            shape.pixel_aspect_ratio,
            shape.color_primaries,
            shape.color_transfer,
            shape.color_matrix,
            shape.color_range,
        )


class _UnwrittenJoin(VideoJoin):
    """`Outputs.join_video` on a group's other GPU: soundtracks run, nothing is copied."""

    def __init__(self, outputs: Outputs, audio: DecodedAudioFormat | None) -> None:
        self._outputs, self._attempt, self._audio = outputs, outputs._attempt, audio
        self._attempt.next_handle("join")
        self._shapes: list[SavedVideo | _codec.EncodedVideoFacts] = []
        self._samples = 0

    def append(
        self,
        video: VideoFile,
        soundtrack: Callable[[int], Iterable[DecodedMediaEvent]] = lambda frames: (),
        *,
        last: bool = False,
    ) -> VideoFile:
        self._attempt.check_open("VideoJoin.append")
        self.add(video, soundtrack, last=last)
        handle = self._attempt.next_handle("revision")
        return VideoFile(handle, media_type="video/mp4", attempt=self._attempt.request_id)

    def add(
        self,
        video: VideoFile,
        soundtrack: Callable[[int], Iterable[DecodedMediaEvent]],
        *,
        last: bool = False,
    ) -> None:
        shape = self._outputs._shape(video)
        self._shapes.append(shape)
        for event in soundtrack(shape.frame_count):
            if isinstance(event, DecodedAudioChunk):
                self._samples += event.sample_count
        self._attempt.shown.add(video.ref)

    def finish(self) -> SavedVideo:
        self._attempt.check_open("VideoJoin.finish")
        if self._audio is not None and self._shapes and not self._samples:
            raise OutputError("the joined video declared audio but was given no samples", code="audio_shape")
        if not self._shapes:
            raise OutputError("a joined video needs at least one video", code="media_header")
        handle = self._attempt.next_handle(VideoFile.kind)
        frames = sum(shape.frame_count for shape in self._shapes)
        return self._outputs._unwritten(
            handle, _Picture.of(self._shapes[0]), self._audio, frames, self._samples
        )


class Telemetry(_Bound):
    """User-facing status and operator diagnostics (`tel`). Observability only: it never
    changes availability, placement, or the ComponentUseContract."""

    __slots__ = ("_ctx",)

    def __init__(self, attempt: Attempt, ctx: Context) -> None:
        super().__init__(attempt)
        self._ctx = ctx

    def _progress(self, stage_fraction: float, *, stage: str) -> None:
        """A share of `stage` done: the Runtime's own work that counts no steps (a decode, a
        quantization). Authors report steps with `ctx.progress`."""
        attempt = self._attempt
        attempt.check_open("Telemetry.progress")
        self._ctx.raise_if_cancelled()
        name = self._stage_name(stage)
        if name is None:
            return
        fraction = self._fraction(stage_fraction, "stage_fraction")
        if fraction is not None:
            self._progress_frame(name, stage_fraction=fraction)

    def _tokens(self, count: int, most: int, *, stage: str) -> None:
        """`count` tokens decoded under `stage`, of at most `most`: a count, never a share, as a
        decode that stops early is done."""
        attempt = self._attempt
        attempt.check_open("Telemetry.progress")
        self._ctx.raise_if_cancelled()
        name = self._stage_name(stage)
        if name is not None and most > 0:
            self._progress_frame(name, position=min(max(count, 0), most), total=most, unit="tokens")

    def _step_counter(self, total: int, *, stage: str) -> Callable[[int], None]:
        """One count of `total` steps under `stage`, called with each finished step's index.

        It is also the STEP-TIME instrument: the interval between consecutive calls is
        accumulated in place (five floats per stage), so inference step time is attributable
        without one retained row per step. The hot-path cost is one `perf_counter` and a
        handful of float operations.
        """
        attempt = self._attempt
        attempt.check_open("ctx.progress")
        name = self._stage_name(stage)
        valid_total = (
            isinstance(total, int) and not isinstance(total, bool) and 0 < total <= 1_000_000_000
        )
        if not valid_total:
            self._diagnose("total must be an integer in 1..1000000000")
        # The mark starts HERE, at callback construction, so the FIRST step has an interval
        # too. Starting it at the first call would silently drop step 0 from the count — and
        # on a one-step request that is the whole measurement.
        attempt._step_mark, attempt._step_waited = work_clock(), waited()
        STEP_NOW.set((name or stage, 0))
        clock = DEVICE[0] if DEVICE else None
        attempt._step_device = clock.mark() if clock is not None else None
        # Its stage open: its first step began as the stage opened, or as its last step ended.
        moved = attempt._stage_marks.get(name) if name is not None else None
        if moved is not None:
            attempt._step_mark, attempt._step_device, attempt._step_waited = moved
        if attempt._stall_watch is None:
            attempt._stall_watch = _stalls.watch(lambda: not attempt.closed)
            if attempt._stall_watch is not None:
                self._ctx._pause_stall_watch = attempt._stall_watch.pause

        def on_step(step: int) -> None:
            self._ctx.raise_if_cancelled()
            self._ctx._steps += 1
            STEP_NOW.set((name or stage, step + 1 if isinstance(step, int) else self._ctx._steps))
            now, off = work_clock(), waited()
            mark = attempt._step_mark
            ran = clock.mark() if clock is not None else None
            if mark and name is not None:
                # The device's clock runs on through a phase (a first read of the weights): the
                # host's seconds off its clocks are no step's on the device either.
                marks = (
                    (attempt._step_device, ran, (off - attempt._step_waited) * 1000)
                    if ran is not None
                    else None
                )
                attempt.attribution.step(name, (now - mark) * 1000, marks)
            stalls = attempt._stall_watch
            if stalls is not None:
                for code, ms in stalls.take().items():
                    attempt.attribution.stage(f"host · {code}", ms)
                if step == total - 1:
                    stalls.stop()
                    attempt._stall_watch = None
            attempt._step_mark, attempt._step_device, attempt._step_waited = now, ran, off
            if name is not None and name in attempt._stage_marks:
                attempt._stage_marks[name] = (now, ran, off)
            step_ms = (now - mark) * 1000 if mark else 0.0
            if (
                name is None
                or not valid_total
                or not isinstance(step, int)
                or isinstance(step, bool)
                or not 0 <= step < total
            ):
                if valid_total and (not isinstance(step, int) or isinstance(step, bool)):
                    self._diagnose("step must be an integer")
                elif valid_total and isinstance(step, int) and not 0 <= step < total:
                    self._diagnose("step must be within the declared total")
                return
            self._progress_frame(
                name,
                stage_fraction=round((step + 1) / total, 6),
                position=step + 1,
                total=total,
                step_ms=step_ms,
            )

        return on_step

    def loop_progress(self) -> tuple[Callable[[int, int], None], Callable[[str], None]]:
        """`ctx.progress(step, total)` and a model method call's activity (`ctx._called`).

        Progress is a step count under the enclosing stage: this thread's, else the attempt's
        innermost open one, else "denoise". A step 0 starts a new count, timed from the first
        model call in its stage after the previous progress (one in an earlier stage, a text
        encoder's, is none of its first step). Until the attempt reports progress, model calls
        show as a count, at most two frames a second.
        """
        attempt = self._attempt
        counts: dict[tuple[str, int], Callable[[int], None]] = {}
        state: _LoopState = {"said": False, "calls": 0, "shown": 0.0, "began": None}

        def stage(otherwise: str) -> str:
            current = _stage.get()
            if current is not None and current[0]._attempt is attempt:
                return current[1]
            return attempt._stages[-1] if attempt._stages else otherwise

        def progress(step: int, total: int) -> None:
            state["said"] = True
            # A decode's count: tokens, timed as no step.
            if counting.get() == "tokens":
                self._tokens(step + 1, total, stage=stage("decoding"))
                return
            key = (stage("denoise"), total)
            if step == 0 or key not in counts:
                counts[key] = self._step_counter(total, stage=key[0])
                began = state["began"]
                if began is not None and began[3] == key[0]:
                    attempt._step_mark, attempt._step_device, attempt._step_waited = began[:3]
            state["began"] = None
            counts[key](step)

        def called(method: str) -> None:
            here, began = stage("denoise"), state["began"]
            if began is None or began[3] != here:
                clock = DEVICE[0] if DEVICE else None
                state["began"] = (
                    work_clock(),
                    clock.mark() if clock is not None else None,
                    waited(),
                    here,
                )
            if state["said"] or attempt.closed:
                return
            state["calls"] += 1
            now = work_clock()
            if now - state["shown"] >= 0.5:
                state["shown"] = now
                self._progress_frame(stage(method), position=state["calls"], said=False)

        return progress, called

    def log(self, message: str, /, *, level: str = "info", **fields: Scalar) -> None:
        self._attempt.check_open("Telemetry.log")
        self._attempt.emit("log", message, level, **fields)

    @contextmanager
    def scope(self, name: str) -> Iterator[None]:
        """Name a part of the work: progress inside it, a managed call's too, shows as
        `<name> / <stage>`. Ordinary timing stages keep their semantics."""
        self._attempt.check_open("Telemetry.scope")
        self._ctx.raise_if_cancelled()
        stage = self._stage_name(name)
        if stage is None:
            yield
            return
        parent = _progress_scope.get()
        if parent is not None and parent.telemetry._attempt is self._attempt:
            stage = f"{parent.name} / {stage}"[:120]
        self._progress_frame(stage)
        token = _progress_scope.set(_ProgressScope(self, stage))
        try:
            yield
        finally:
            _progress_scope.reset(token)

    def _child_progress(self, payload: Mapping[str, object], scope: _ProgressScope) -> None:
        """Relay measured child coordinates without making child completion parent completion."""
        self._attempt.check_open("Telemetry.child_progress")
        stage_name = payload.get("stage")
        # Machine preparation can name several checkpoints in one stage. Bound its
        # display text without dropping the child's progress or accepting control text.
        if isinstance(stage_name, str) and stage_name.isprintable():
            stage_name = stage_name[:120]
        stage = self._stage_name(stage_name)
        if stage is None:
            return
        fraction = (
            self._fraction(payload["stage_fraction"], "stage_fraction")
            if "stage_fraction" in payload
            else None
        )
        position, total = payload.get("position"), payload.get("total")
        counted = payload.get("unit", "")
        unit = counted if isinstance(counted, str) and counted in _RELAYED_UNITS else ""
        if not (
            type(position) is int
            and type(total) is int
            and 0 <= position <= total <= _RELAYED_UNITS[unit]
            and total > 0
        ):
            position = total = None
        timing = payload.get("step_ms", 0.0)
        step_ms = 0.0
        try:
            if (
                not isinstance(timing, bool)
                and isinstance(timing, (int, float))
                and math.isfinite(timing)
                and timing >= 0
            ):
                step_ms = timing
        except OverflowError:
            pass
        call_request, call_attempt = payload.get("call_request"), payload.get("call_attempt")
        if not isinstance(call_request, str) or not 0 < len(call_request) <= 255:
            call_request = None
        if type(call_attempt) is not int or call_attempt <= 0:
            call_attempt = None
        self._progress_frame(
            f"{scope.name} / {stage}"[:120],
            stage_fraction=fraction,
            position=position,
            total=total,
            step_ms=step_ms,
            call_request=call_request,
            call_attempt=call_attempt,
            scoped=False,
            unit=unit,
        )

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Per-stage timing bracket; `stage_ms` feeds the duration model and benchmarks.
        `ctx.progress` inside it counts this stage's steps.

        Structurally separate from a component-use scope: this records a NUMBER and touches
        no residency, no placement and no ComponentUseContract.
        """
        attempt = self._attempt
        attempt.check_open("Telemetry.stage")
        self._ctx.raise_if_cancelled()
        stage = self._stage_name(name)
        if stage is not None:
            self._progress_frame(stage)
            attempt._stages.append(stage)
        start = work_clock()
        if stage is not None:
            clock = DEVICE[0] if DEVICE else None
            device = clock.mark() if clock is not None else None
            attempt._stage_marks[stage] = (start, device, waited())
        token = _stage.set((self, stage)) if stage is not None else None
        try:
            yield
            settle()
        finally:
            if token is not None:
                _stage.reset(token)
            elapsed = (work_clock() - start) * 1000
            if stage is not None:
                with suppress(ValueError):
                    attempt._stages.remove(stage)
                if stage not in attempt._stages:
                    attempt._stage_marks.pop(stage, None)
                attempt.attribution.stage(stage, elapsed)
                attempt.emit("stage", stage, round(elapsed, 3))

    def metric(self, name: str, value: float, *, unit: str | None = None) -> None:
        self._attempt.check_open("Telemetry.metric")
        if self._admit():
            self._attempt.emit("metric", name, value, unit=unit or "")

    def training_metric(self, name: str, value: float, *, step: int) -> None:
        """The per-step training lane. RATE-LIMITED like `metric`: a 50,000-step job must
        not be able to spend the attempt's whole observation budget on one number."""
        self._attempt.check_open("Telemetry.training_metric")
        if self._admit():
            self._attempt.emit("metric", name, value, step=step)

    def _admit(self) -> bool:
        attempt = self._attempt
        if attempt.metrics_emitted >= attempt.metric_budget:
            attempt.metrics_dropped += 1
            return False
        attempt.metrics_emitted += 1
        return True

    def _progress_frame(
        self,
        stage: str | None,
        *,
        stage_fraction: float | None = None,
        position: int | None = None,
        total: int | None = None,
        step_ms: float = 0.0,
        call_request: str | None = None,
        call_attempt: int | None = None,
        scoped: bool = True,
        unit: str = "",
        said: bool = True,
    ) -> None:
        """One frame of its own. `said`: False for a count of model calls, which says no stage
        a phase under it moved on from (`_AttemptTeller`)."""
        name = self._stage_name(stage)
        if name is None:
            return
        scope = _progress_scope.get() if scoped else None
        if (
            scope is not None
            and scope.telemetry._attempt is self._attempt
            and name != scope.name
            and not name.startswith(scope.name + " / ")
        ):
            name = f"{scope.name} / {name}"[:120]
        attempt = self._attempt
        with attempt._telling:
            frame = ProgressFrame(
                stage=name,
                stage_fraction=stage_fraction,
                advance=attempt.position + 1,
                position=position,
                total=total,
                step_ms=step_ms,
                call_request=call_request,
                call_attempt=call_attempt,
                unit=unit,
            )
            if said:
                attempt._said = frame
            attempt.signal(frame)

    def _base(self) -> str:
        """The stage path this thread shows under now ("" none): what a phase shows below."""
        attempt = self._attempt
        current = _stage.get()
        name = (
            current[1]
            if current is not None and current[0]._attempt is attempt
            else attempt._stages[-1]
            if attempt._stages
            else ""
        )
        scope = _progress_scope.get()
        if scope is None or scope.telemetry._attempt is not attempt:
            return name
        if not name:
            return scope.name
        if name == scope.name or name.startswith(scope.name + " / "):
            return name
        return f"{scope.name} / {name}"[:120]

    def _stage_name(self, value: object) -> str | None:
        if not isinstance(value, str) or not value or len(value) > 120 or not value.isprintable():
            self._diagnose("stage must be 1..120 printable characters")
            return None
        return value

    def _fraction(self, value: object, field: str) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            self._diagnose(f"{field} must be a finite number in 0..1")
            return None
        try:
            number = float(value)
        except (OverflowError, ValueError):
            self._diagnose(f"{field} must be a finite number in 0..1")
            return None
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            self._diagnose(f"{field} must be a finite number in 0..1")
            return None
        return round(number, 6)

    def _diagnose(self, reason: str) -> None:
        attempt = self._attempt
        if reason in attempt._progress_diagnostics:
            return
        attempt._progress_diagnostics.add(reason)
        attempt.emit("log", "progress omitted", "warn", reason=reason)


class _AttemptTeller:
    """An attempt's phases, told on its live lane under the stage they ran in (`_phases`)."""

    __slots__ = ("_attempt", "_opened", "base")

    def __init__(self, attempt: Attempt, base: str) -> None:
        self._attempt, self.base = attempt, base
        #: its frame when the phase began: its stage, else the stage of the steps it counted
        #: (`denoise`, where none is open)
        self._opened = attempt._said

    @property
    def owner(self) -> object:
        return self._attempt

    def _here(self, said: ProgressFrame) -> bool:
        """Whether `said` is of the stage the phase began in: the attempt has not moved on."""
        return said.stage == self.base or (
            self._opened is not None and said.stage == self._opened.stage
        )

    def tell(self, stage: str, position: int | None, total: int | None, unit: str) -> bool:
        attempt = self._attempt
        with attempt._telling:
            said = attempt._said
            if attempt.closed or (said is not None and not self._here(said)):
                return False
            attempt.signal(
                ProgressFrame(
                    stage=stage,
                    stage_fraction=round(min(position / total, 1.0), 6)
                    if position is not None and total
                    else None,
                    advance=attempt.position + 1,
                    position=position,
                    total=total,
                    unit=unit,
                )
            )
        return True

    def back(self) -> None:
        attempt = self._attempt
        with attempt._telling:
            said = attempt._said
            if not attempt.closed and said is not None and self._here(said):
                attempt.signal(replace(said, advance=attempt.position + 1, step_ms=0.0))

    def row(self, name: str, ms: float) -> None:
        attempt = self._attempt
        with attempt._recording:
            attempt.attribution.stage(name, ms)
        attempt.emit("stage", name, round(ms, 3))


def _attempt_teller() -> _AttemptTeller | None:
    telemetry = TELLING.get()
    if telemetry is None:
        return None
    attempt = telemetry._attempt
    if attempt.closed or attempt.sink is None:
        return None
    return _AttemptTeller(attempt, telemetry._base())


_phases.attempt = _attempt_teller


class _AdjustmentMethods:
    __slots__ = ()

    def adjusted(self, field: str, requested: object, applied: object, reason: str) -> None:
        self._row("adjusted", field, requested, applied, reason)

    def clamp(self, field: str, requested: object, applied: object, reason: str) -> None:
        self._row("clamp", field, requested, applied, reason)

    def warn(self, field: str, message: str) -> None:
        self._row("warn", field, None, None, message)

    def _row(
        self, kind: RowKind, field: str, requested: object, applied: object, reason: str
    ) -> None:
        raise NotImplementedError


class AdjustmentRows(_AdjustmentMethods):
    """Pure adjustment collection for shared preflight/handler parameter resolution."""

    __slots__ = ("rows",)

    def __init__(self) -> None:
        self.rows: list[AdjustmentRow] = []

    def _row(
        self, kind: RowKind, field: str, requested: object, applied: object, reason: str
    ) -> None:
        self.rows.append(AdjustmentRow(kind, field, requested, applied, reason))


class Adjustments(_Bound, _AdjustmentMethods):
    """Handler-authored rows in the adjustments envelope (`adj`).

    Runtime-owned rows — ModelDefault resolution and deployment policy clamps — reach the
    envelope WITHOUT this service; a handler requests it only when its own model logic
    performs an additional caller-visible adjustment (§1.2).
    """

    __slots__ = ()

    def extend(self, rows: Iterable[AdjustmentRow]) -> None:
        """Publish the exact adjustment rows already computed by this request's preflight."""
        self._attempt.check_open("Adjustments")
        self._attempt.rows.extend(rows)

    def _row(
        self, kind: RowKind, field: str, requested: object, applied: object, reason: str
    ) -> None:
        self._attempt.check_open("Adjustments")
        self._attempt.rows.append(AdjustmentRow(kind, field, requested, applied, reason))


@dataclass(frozen=True, slots=True)
class EgressResponse:
    status: int
    headers: Mapping[str, str]
    body: bytes


#: `(url, method, headers, body)` to the response the broker fetched.
type EgressBroker = Callable[[str, str, dict[str, str], bytes | None], object]


class Egress(_Bound):
    """Worker-brokered outbound HTTP (`net`) — connector endpoints only (§1.3).

    NOT GRANTABLE YET, and `UNGRANTABLE` is where that is stated: a package declaring
    `net: Egress` refuses at DESCRIBE rather than passing every gate and raising on its
    first real request. The type and the capability derivation stand so that cr-012 lands
    the broker, its injection and the control-plane allowlist together. `fakes.fake_egress`
    drives this class directly, which is the only way an `Egress` is reachable today; the
    refusal below is its fail-closed floor.
    """

    __slots__ = ("_broker",)

    def __init__(self, attempt: Attempt, broker: EgressBroker | None = None) -> None:
        super().__init__(attempt)
        self._broker = broker

    def fetch(
        self,
        url: str,
        *,
        method: str = "GET",
        headers: Mapping[str, str] | None = None,
        body: bytes | None = None,
    ) -> EgressResponse:
        self._attempt.check_open("Egress.fetch")
        if self._broker is None:
            raise CapabilityError(
                f"{method} {url}: a package can't reach the network this way yet, so fetch "
                "what it needs before the run and pass it as a file",
                code="egress_broker_unavailable",
            )
        result = self._broker(url, method, dict(headers or {}), body)
        assert isinstance(result, EgressResponse)
        return result


class Settings[T]:
    """Typed deployment settings. The author declares the strict schema; the VALUES are
    owned by the deployment config plane, validated against it and digest-pinned into the
    execution spec. No ambient environment variable ever carries configuration (§3.5).
    Not grantable until that plane exists (`UNGRANTABLE`)."""

    __slots__ = ("value",)

    def __init__(self, value: T) -> None:
        self.value = value


class Secrets[S]:
    """Granted secrets against a strict named schema — a bare unbounded bag is invalid.
    Never raw getenv; injectable only when the capability is declared. Not grantable until a
    secret grant path exists (`UNGRANTABLE`)."""

    __slots__ = ("value",)

    def __init__(self, value: S) -> None:
        self.value = value


#: capability name -> service type. The ONE table injection and derivation share, so a
#: capability cannot exist without an injectable service or vice versa.
SERVICES: Mapping[str, type] = {
    "save": Outputs,
    "telemetry": Telemetry,
    "adjust": Adjustments,
    "egress": Egress,
    "settings": Settings,
    "secrets": Secrets,
}

#: capability name -> why NOTHING can grant it yet. A capability with no grant path refuses
#: at BUILD, naming what has to land, rather than passing describe and deploy and failing on
#: the first real request — which is the worst clock to learn it on.
UNGRANTABLE: Mapping[str, str] = {
    "egress": "outbound HTTP is unavailable: the author broker has no machine-granted "
    "destination allowlist. Package-authored URLs cannot grant network access. This "
    "declaration refuses at build until the machine grant and broker path exist",
    "settings": "deployment settings are unavailable: no config plane delivers a Settings[T] "
    "value to a request. This declaration refuses at build until one does",
    "secrets": "secrets are unavailable: no grant path delivers a Secrets[S] value to a "
    "request. This declaration refuses at build until one does",
}
