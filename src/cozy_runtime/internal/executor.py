"""The long-lived device executor: Python, CUDA, loaded constructions, one GPU attempt.

Runtime imports the package's Torch stack and constructs its models in this process.
TensorD makes model data available, prepares shared CPU buffers through TensorFS and
coordinates machine budgets. Runtime allocates ordinary Torch tensors and lends their storage
through TensorFS's read interface. Each executor owns its allocations; TensorFS runs in both
processes as a library.

The executor lives for its (environment, lane) and holds its loaded constructions.
TensorD supervises its disposable lifetime and owns durable execution records; source and
output transaction durability remain with the native TensorFS store and execution owner.

Its whole surface is the seam (`internal/seam.py`), and its whole vocabulary is TensorD's eight
commands, defined once in Rust and read here as `tensorfs.executor`'s classes:

    hello     process facts: pid, parent, versions, the SEALED env
    start     spawn and join every rank, import torch, the runtime and the package, warm up
    fork      fork an import-only executor into a new one on its own seam
    load      construct + fill one construction under its key; idempotent per key
    prepare_request  resolve ONE request (decode, normalize, preflight) and retain it, so
              TensorD prices a plan against the record the handler will actually run
    cancel    discard a queued preparation, or mark a running call cancelled
    invoke    run ONE PREPARED attempt through the author invocation kernel and report its facts
    map       warm a loaded construction's models, on the GPU or in RAM
    release   drop loaded constructions no call uses (out of band, like cancel; tfs-303)

A group's other GPUs answer GPU 0's own commands as well (`parallel.commands`).

Calls run side by side, as tasks on one bounded pool (`serve`): every per-call command,
reply and frame names its `request_id`, and answers to the executor's requests come back by
`seq` (`seam.Mux`). Cancellation is call-keyed: `ctx.raise_if_cancelled` reads the mark a
`cancel` command left for this exact request. Every telemetry step, stage and progress call
is a safe point. In a group every GPU runs each attempt's handler (`parallel/spmd`). TensorD
supervises executor lifetime and records each attempt's terminal outcome.

The env seal is enforced, not trusted: the sealed values are snapshotted BEFORE torch is
imported, re-imposed before Torch import, CUDA init and every reply, and any names package
code changed are reported in `env_changed` rather than silently ignored.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import contextvars
import ctypes
import dataclasses
import faulthandler
import functools
import gc
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import secrets
import shutil
import signal
import socket
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal, NoReturn, Protocol, TypedDict, cast

import msgspec
import tensorfs
from msgspec import UNSET, UnsetType
from tensorfs.executor import (
    Answer,
    Binding,
    CallInterface,
    CheckpointItem,
    ChildEvents,
    Fork,
    Hello,
    InputFile,
    Invoke,
    Load,
    Malformed,
    Map,
    ModelNeed,
    PrepareRequest,
    Request,
    Start,
    TensorFSOptions,
    View,
    decode_answer,
)
from tensorfs.varena import _runtime as varena

from cozy_runtime import __version__ as RUNTIME_VERSION
from cozy_runtime import graphs, weights_store
from cozy_runtime.accel import stepcache
from cozy_runtime.accel.attention import _close as close_producer_states
from cozy_runtime.accel.kernels import _SETS as KERNEL_SETS
from cozy_runtime.accel.kernels import Launch, Plan, TritonKernels
from cozy_runtime.author import _activity, _model, _phases, _split, _watchers
from cozy_runtime.author import _request_path as request_path
from cozy_runtime.author._activity import ThreadPoolExecutor
from cozy_runtime.author._artifacts import ModelChoice
from cozy_runtime.author._calls import Exchange, Nudges, _Broker, _CallType
from cozy_runtime.author._context import CURRENT, Device, place
from cozy_runtime.author._demand import shape_cell
from cozy_runtime.author._describe import freeze
from cozy_runtime.author._errors import (
    DEVICE_FAULT,
    DEVICE_OOM,
    DOES_NOT_FIT,
    MEMORY_EXHAUSTED,
    CapabilityError,
    ConformanceError,
    Fault,
    InvalidRequest,
    Outcome,
    RuntimeFailure,
    classify,
    ends,
    fault,
    unwind,
)
from cozy_runtime.author._files import File, GrantedInput, InputMetadata, References, Tree
from cozy_runtime.author._invoke import (
    Invocation,
    InvocationResult,
    PreparedRequest,
    prepare,
    run_prepared,
)
from cozy_runtime.author._loader import Artifact, Config, ModelFitRefused
from cozy_runtime.author._model import (
    LANDED,
    RECOVERED,
    SCOPES,
    WARNINGS,
    Model,
    ModelRegistry,
    WarningRow,
    component_use,
)
from cozy_runtime.author._observations import DEVICE, FIELDS_CAP, PLANS, Attribution, Observation
from cozy_runtime.author._preview import PreviewFrame
from cozy_runtime.author._services import AdjustmentRow, ProgressFrame
from cozy_runtime.author._services import Attempt as AuthorAttempt
from cozy_runtime.author._signature import analyze
from cozy_runtime.author._weights import Weights as RawWeights
from cozy_runtime.derive import recipes as declared_recipes
from cozy_runtime.derive.operations import app as builtin_operations_app
from cozy_runtime.derive.operations import run_recipe
from cozy_runtime.internal import (
    accel,
    arch,
    attention,
    attention_capture,
    attention_sol,
    attention_ulysses,
    builtin_operations,
    call_scope,
    canonical,
    child_env,
    contract,
    crash,
    effect_interfaces,
    execution_evidence,
    fp8_linear,
    fused_rows,
    int8_linear,
    kernel_cache,
    kernel_compile,
    kernel_ready,
    model_config,
    numerical_environment,
    pacing,
    package_interface,
    philox,
    prebuilt,
    prepare_diagnostics,
    proctree,
    sandbox,
    schema,
    spawn,
    stage_memo,
    tools,
    w4a8_linear,
    zygote,
)
from cozy_runtime.internal.accel import ResidencyError
from cozy_runtime.internal.config import inherited_environment, restore_seal, seal_snapshot
from cozy_runtime.internal.derive import Observations, serving_substrate
from cozy_runtime.internal.discovery import discover_installed
from cozy_runtime.internal.encoding import leaves
from cozy_runtime.internal.encoding.leaves import FORMATS, serving
from cozy_runtime.internal.encoding.selection import (
    launch_providers,
    measure_device,
    measure_runtime,
)
from cozy_runtime.internal.executor_replies import GpuMemory
from cozy_runtime.internal.exits import Exit
from cozy_runtime.internal.fill import (
    Checkpoint,
    FillRefusal,
    dtype_name,
    normalized,
    store_refusals,
    tensor_schema_of,
)
from cozy_runtime.internal.lora_composition import bind as bind_adapters
from cozy_runtime.internal.lora_contract import read as read_adapter_graph
from cozy_runtime.internal.model_values import read_values_into
from cozy_runtime.internal.parallel import commands, copy_engine, cp, links, spmd, wire
from cozy_runtime.internal.parallel.commands import (
    Attention,
    Choice,
    Form,
    Forwarded,
    GroupHardware,
    Join,
    Kernels,
    Shutdown,
)
from cozy_runtime.internal.parallel.group import (
    ENDED,
    LINK_STEPS,
    STACKS,
    ChildProcess,
    RankGroup,
    RankSpec,
    abort_process_group,
    aborted,
    form_rank,
    ready_rank,
    rejoined,
)
from cozy_runtime.internal.parallel.plan import (
    GpuDivergence,
    GroupPlan,
    GroupRefusal,
    rank_invariant_digest,
)
from cozy_runtime.internal.resolution import (
    ConstructionFacts,
    PlanRefusal,
    RefusedLeaves,
    Variant,
    resolve,
)
from cozy_runtime.internal.seam import (
    RESULT_DOCUMENT,
    Channel,
    Frame,
    Mux,
    SeamError,
    connect,
)

if sys.platform == "win32":
    from ctypes import wintypes

    from cozy_runtime.internal import winpipe
else:
    import resource

if TYPE_CHECKING:
    import torch.distributed
    from torch import device as TorchDevice
    from torch._C._distributed_c10d import Store

    from cozy_runtime.author._context import DeviceType
    from cozy_runtime.author._model import ModelRegistry, Residency
    from cozy_runtime.author._observations import Scalar
    from cozy_runtime.author._signature import Surface
    from cozy_runtime.internal.discovery import Discovered
    from cozy_runtime.internal.encoding.selection import DeviceFacts
    from cozy_runtime.internal.residency import Memory
    from cozy_runtime.internal.residency import Request as MemoryRequest
    from cozy_runtime.internal.triton_kernels import DeviceLike
    from cozy_runtime.internal.weights import Backend, Placement

    class _Reselect(Protocol):
        """This construction's `attention.select`, bound but for what to pass over."""

        def __call__(self, *, passed: Mapping[str, str] | None = None) -> attention.Applied: ...

    class _Load(Protocol):
        """`triton_kernels.load`."""

        def __call__(self, kernels: TritonKernels, *, device: DeviceLike) -> Launch: ...

    class _Ready(Protocol):
        """`triton_kernels.ready`."""

        def __call__(
            self, kernels: TritonKernels, wait: bool = False, *, device: DeviceLike
        ) -> Launch | None: ...

#: The native inline-result door: a small typed result rides
#: the terminal envelope and skips the file-store round trip. Larger than this REFUSES at
#: cr-007 — the blob-receipt branch needs a real write-and-receipt transaction, and minting
#: a receipt for bytes nobody wrote is the fabrication class this runtime exists to prevent.
INLINE_RESULT_MAX = 4 * 1024 * 1024

#: Outcomes that are capacity, not broken state: they fail the attempt and keep the executor.
CAPACITY_CODES = frozenset({DEVICE_OOM, MEMORY_EXHAUSTED, DOES_NOT_FIT})

#: Calls this executor runs at once: its pool's workers. More wait their turn in the pool.
CALLS_IN_FLIGHT = 16

#: How many PREPARED requests this epoch holds at once: anything past the newest few beyond
#: the calls in flight is a request the worker prepared and then never dispatched.
PREPARED_HELD = 2 * CALLS_IN_FLIGHT

#: The environment as it was when this process started, restricted to the sealed names.
#: Captured before any import that could initialize CUDA.
_SEALED: dict[str, str] = {}

#: macOS's ceiling on a process's soft descriptor limit (`<sys/syslimits.h>`).
_OPEN_MAX = 10240


class CallBindings(Mapping[tuple[str, str], _CallType]):
    """Admitted identities, with function bindings only for this package and Runtime builtins.
    Foreign calls supply generated declarations and never import their implementation."""

    def __init__(
        self, bound: dict[tuple[str, str], _CallType], installed: Collection[tuple[str, str]]
    ) -> None:
        self._bound, self._installed = bound, frozenset(installed) - bound.keys()

    def __getitem__(self, key: tuple[str, str]) -> _CallType:
        binding = self._bound.get(key)
        if binding is None:
            if key not in self._installed:
                raise KeyError(key)
            raise CapabilityError(
                f"{key[0]}:{key[1]} is another package's function: call its generated reference "
                "(`cozy-runtime calls <distribution> <file.py>`)",
                code="child_reference_required",
            )
        return binding

    def __iter__(self) -> Iterator[tuple[str, str]]:
        return iter((*self._bound, *self._installed))

    def __len__(self) -> int:
        return len(self._bound) + len(self._installed)


#: One reply, event or document on the seam: JSON, readers narrow (`seam.Channel.send`).
type Reply = dict[str, object]


def _capture_seal() -> None:
    """Snapshot the seal BEFORE anything that could initialize CUDA."""
    _SEALED.update(seal_snapshot())


def _seal() -> dict[str, str]:
    """The seal as it holds now: a placed call's TMPDIR stands for the executor's (`call_scope`)."""
    own = call_scope.names()
    return {**_SEALED, **{name: own[name] for name in own.keys() & child_env.ALLOWLIST.keys()}}


def _env_changes() -> tuple[str, ...]:
    """Names whose current values differ from the pre-Torch executor seal.

    Values never cross the seam. The names are enough to diagnose which reviewed
    imposition moved without leaking paths or future secret-bearing values into a terminal.
    """
    current, sealed = seal_snapshot(), _seal()
    return tuple(
        name
        for name in sorted(sealed.keys() | current.keys())
        if current.get(name) != sealed.get(name)
    )


def _attention_pin(kernel: str, bits: int) -> str:
    """A request's attention override: its pin, else level 16 at 16 bits (C4). A pin on a kernel
    no longer here is none (`invoke` warns)."""
    return ("" if attention.retired(kernel) else kernel) or (attention.EXACT if bits == 16 else "")


def _sealed_entries() -> tuple[str, ...]:
    """The seal's `CUDA_VISIBLE_DEVICES` entries: one per device this process may use."""
    return tuple(
        entry.strip()
        for entry in _SEALED.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if entry.strip()
    )


def _gpu_numbers(degree: int) -> list[int]:
    """The group's GPUs as nvidia-smi numbers them, from the seal's entries."""
    entries = _sealed_entries()[:degree]
    return [execution_evidence.identify(entry)["gpu"] for entry in entries]


def _gpu(rank: int) -> str:
    """How people name the GPU group process `rank` drives: `GPU 3`, nvidia-smi's number."""
    return execution_evidence.gpu_name(_sealed_entries(), rank)


def _restore_seal() -> tuple[str, ...]:
    """Re-impose sealed values that package code changed, and name them.

    The seal compares a reviewed allowlist of environment VALUES (device list, NCCL
    and allocator settings, thread cap, cache and store paths), not files or hashes.
    Torch and CUDA read them once, so re-imposing before CUDA init keeps exactly the
    lane's devices and settings, and after it keeps the process consistent with the
    configuration it runs. A package's change is a no-op either way: warn, never refuse.
    """
    changed = _env_changes()
    restore_seal(_seal(), changed)
    if changed:
        print(
            f"[executor] restored sealed environment names changed by package code: "
            f"{', '.join(changed)}",
            file=sys.stderr,
            flush=True,
        )
    return changed


def _env_document() -> Reply:
    """The seal holds for every reply once re-imposed; names package code changed are reported."""
    changed = _restore_seal()
    return {"env_intact": not _env_changes(), "env_changed": list(changed)}


#: The call the current thread serves ("" outside every call): its requests and its compile
#: waits' progress name it.
_CALL: contextvars.ContextVar[str] = contextvars.ContextVar("cozy_call", default="")
#: This thread serves a command the machine is shown the phases of (`_phases`): GPU 0's, past
#: an import-only start (a process that may still fork starts no thread).
_TELLS: contextvars.ContextVar[bool] = contextvars.ContextVar("cozy_tells", default=False)

#: Calls whose process-ending fault is told in their own log (`Executor._call`).
_TOLD: set[str] = set()


def code_path(entrypoint: str, payload: object) -> str:
    """The code path a call takes, as varena keeps the card's room for it (var-040): its function
    and the names of the non-empty inputs it gave, never their values. A path's first run in a
    process loads libraries its others never did (a Qwen Image 2 edit's references reach an FFT)."""
    fields = cast("dict[str, object]", payload) if isinstance(payload, dict) else {}
    given = sorted(name for name, value in fields.items() if value not in (None, "", [], {}))
    return " ".join([entrypoint, *given])


def _scratch(command: Invoke) -> Path | None:
    """The call's own folder in its project (`call_scope`); none: the executor's."""
    return Path(command.scratch) if command.scratch else None


def _call_store(command: Invoke) -> Path | None:
    """The TensorFS store this call writes its weights outputs into; none: the executor's."""
    return Path(command.store) if command.store else None


class _CommandTeller:
    """A command's phases outside any attempt (`_phases`): the executor's start, a load, a
    construction, told to the machine as its call's stage."""

    __slots__ = ("_channel", "owner")
    base = ""

    def __init__(self, channel: Channel, call: str) -> None:
        self._channel, self.owner = channel, call

    def tell(self, stage: str, position: int | None, total: int | None, unit: str) -> bool:
        with contextlib.suppress(SeamError):
            self._channel.send(
                {
                    "event": "progress",
                    "request_id": self.owner,
                    "kind": "progress",
                    "stage": stage,
                    "stage_fraction": round(min(position / total, 1.0), 6)
                    if position is not None and total
                    else None,
                    "position": position,
                    "total": total,
                    "unit": unit,
                    "advance": 0,
                }
            )
        return True

    def back(self) -> None:
        """The next command or attempt says its own stage."""

    def row(self, name: str, ms: float) -> None:
        """Its record has its legs (`stage`): no row here."""


def _command_teller(channel: Channel) -> _CommandTeller | None:
    return _CommandTeller(channel, _CALL.get()) if _TELLS.get() else None


def _package(application: str) -> str:
    """How a phase names the package an `<module>:<app>` application is: its module."""
    return application.partition(":")[0] or "the package"


@contextlib.contextmanager
def _held(
    mux: Mux, request_id: str, waits: Attribution, waiter: str, wake: Callable[[], None]
) -> Iterator[Callable[[], bool]]:
    """A compile wait of this request's preparation (`kernel_compile.held`): a stage of its
    record, woken at once when a cancel names it."""
    started = time.perf_counter()
    try:
        with mux.watch(request_id, wake):
            yield functools.partial(mux.cancelled, request_id)
    finally:
        waits.stage(f"waiting for {waiter} compile", (time.perf_counter() - started) * 1000)


def _supplied(bearers: weights_store.Bearers, frame: Frame) -> None:
    """A bearer as the seam reads it, before any later frame; a malformed one is its command's
    to refuse."""
    options, actor = frame.get("tensorfs"), frame.get("actor", "")
    if not isinstance(options, dict) or not isinstance(actor, str):
        return
    endpoint, token, expires = (
        options.get("endpoint"),
        options.get("token"),
        options.get("expires_unix_ms", 0),
    )
    if isinstance(endpoint, str) and isinstance(token, str) and token and isinstance(expires, int):
        bearers.note(actor, endpoint, token, expires)


#: Every construction TensorD loads is a published checkpoint's: a serve-time extra key is refused.
_CUSTODY: Literal["canonical"] = "canonical"


def _connection(
    options: TensorFSOptions | None, actor: str, bearers: weights_store.Bearers
) -> weights_store.Connection | None:
    """The request's endpoint and, when it was supplied a token, its signer's newest bearer for
    that endpoint; its private CA, if any, joins TensorFS's trusted roots for this process
    (`configure` adds a root, so setting it again is harmless)."""
    if options is None:
        return None
    if options.ca_der:
        tensorfs.configure(ca_der=options.ca_der)
    if not options.token:
        return weights_store.Connection(options.endpoint)
    bearers.offer(actor, options.endpoint, options.token, options.expires_unix_ms)
    bearer = weights_store.Bearer(bearers, actor, options.endpoint, options.token)
    return weights_store.Connection(options.endpoint, bearer)


def _replay_code(command: Invoke, request: str) -> str:
    """The code and request a weights output derives from: the attempt's operation and resolved
    request (`request`, its digest), with its file inputs and precision; without an operation,
    its run, so only its own attempts resume it."""
    if not command.operation:
        return command.request_id
    files = sorted([name, row.digest, row.length] for name, row in command.inputs.items())
    asked = {"request": request, "files": files, "bits": command.bits}
    return f"{command.operation}\0{hashlib.sha256(canonical.write(asked)).hexdigest()}"


def _show_checkpoint(exchange: Exchange, slot: str, model_id: str, revision: str) -> None:
    """A weights output's checkpoint as the run's checkpoint item (`CheckpointItem`)."""
    answer = exchange(CheckpointItem(output=slot, model_id=model_id, revision=revision))
    if not answer.ok:
        raise RuntimeFailure(
            answer.detail or "the machine refused the checkpoint item",
            code=answer.code or "runtime_failure",
        )


@dataclasses.dataclass(slots=True)
class _Slot:
    first: bool
    leaving: bool = False
    last: bool = False


class _InFlight:
    """The attempts in flight, side by side. The first in readies the plane and the last out
    drains it, each with no other attempt running. One that changes what every attempt runs on
    (a pinned kernel, a GPU group's call) runs alone, and later ones wait for it, told which
    runs they wait on."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        #: the runs in flight, by request id
        self._running: list[str] = []
        self._leaving = 0
        self._alone = False
        self._queued = 0

    @property
    def count(self) -> int:
        return len(self._running)

    @contextlib.contextmanager
    def attempt(self, alone: bool, request_id: str) -> Iterator[_Slot]:
        with self._changed:
            self._queued += alone
            request_path.wait(
                self._changed,
                lambda: not self._alone and not (self.count if alone else self._queued),
                lambda: ", ".join(f"run {running}" for running in self._running),
            )
            self._queued -= alone
            self._running.append(request_id)
            slot = _Slot(first=self.count == 1)
            self._alone = alone or slot.first
        try:
            yield slot
        finally:
            with self._changed:
                self._running.remove(request_id)
                self._leaving -= slot.leaving
                self._alone = self._alone and self.count > 0
                self._changed.notify_all()

    def ready(self) -> None:
        """The first in readied the plane: others may join it."""
        with self._changed:
            self._alone = False
            self._changed.notify_all()

    def last(self, slot: _Slot) -> bool:
        """This attempt is leaving. Whether every attempt in flight is, so that this one drains
        the plane, alone."""
        with self._changed:
            slot.leaving = True
            self._leaving += 1
            slot.last = self._leaving == self.count
            self._alone = self._alone or slot.last
            return slot.last


def _distribution_version(name: str) -> str:
    """An installed distribution's version in this environment, or ""."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return ""


if sys.platform == "win32":

    class _MemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            *(
                (name, ctypes.c_size_t)
                for name in (
                    "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage",
                    "PagefileUsage",
                    "PeakPagefileUsage",
                )
            ),
        ]

    def _rss() -> int:
        """The peak working set: what `ru_maxrss` is elsewhere."""
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.K32GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        counters = _MemoryCounters(cb=ctypes.sizeof(_MemoryCounters))
        if not kernel32.K32GetProcessMemoryInfo(
            wintypes.HANDLE(-1), ctypes.byref(counters), counters.cb
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.PeakWorkingSetSize)

    def _group() -> int:
        """A Windows executor is its own group (its Job Object)."""
        return os.getpid()

else:

    def _rss() -> int:
        # Kilobytes on Linux, bytes on macOS.
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )

    def _group() -> int:
        return os.getpgrp()


def _deadline(seconds: float | None) -> float:
    """The monotonic instant this attempt must not outlive — or NO INSTANT AT ALL.

    `None` is "does not expire", and it is deliberately not 0: a duration of zero is a real
    remaining time, so reading the two as one would hand an attempt whose deadline had just
    lapsed an unbounded one. An attempt whose caller minted no deadline has no bound to
    derive one from, and inventing one here would put a ceiling on what an attempt may be
    that the worker's own watchdog does not enforce — two clocks disagreeing about the
    same attempt (cr-009).
    """
    return math.inf if seconds is None else time.monotonic() + seconds


def adjustment_row(row: AdjustmentRow) -> dict[str, str]:
    """The reply's adjustment row: kind and source stay fields; values cross as text."""
    return {
        "field": row.field,
        "kind": row.kind,
        "requested": "" if row.requested is None else str(row.requested),
        "applied": "" if row.applied is None else str(row.applied),
        "reason": row.reason[:256],
        "source": row.source,
    }


def _say_warnings(rows: list[WarningRow], record: AuthorAttempt) -> None:
    """An attempt's warnings, each a `warn` line, and the failures the Runtime recovered from
    (`_model.recovered`): one quiet line for each kind, how many times it happened. The record
    keeps them all (`execution.safeguards`); none is an adjustment, nothing asked was changed."""
    quiet: dict[str, tuple[int, dict[str, Scalar]]] = {}
    for message, raised in rows:
        if not raised.get(RECOVERED):
            record.emit("log", message, "warn", **raised)
            continue
        times, first = quiet.get(message, (0, raised))
        quiet[message] = (times + 1, first)
    for message, (times, first) in quiet.items():
        fields: dict[str, Scalar] = {key: v for key, v in first.items() if key != RECOVERED}
        if times > 1:
            fields["times"] = times
        record.emit("log", message, "info", **fields)


def _granted_inputs(command: Invoke) -> dict[str, GrantedInput]:
    """Verified input paths in the attempt's spool."""
    return {input_id: _granted(input_id, row) for input_id, row in command.inputs.items()}


def _granted(input_id: str, file: InputFile) -> GrantedInput:
    return GrantedInput(
        input_id=input_id,
        local=file.local,
        media_type=file.media_type,
        digest=file.digest,
        length=file.length,
        order=file.order,
    )


def _serving(module: str, export: str, surface: Surface) -> _CallType:
    """A local/builtin handler's canonical wire envelope and separately declared input planes."""
    slots = frozenset(binding.param for binding in surface.model_bindings)
    payload, answer = surface.payload_type, surface.result_type
    if not all(isinstance(t, type) and issubclass(t, msgspec.Struct) for t in (payload, answer)):
        raise CapabilityError("callable types are not structured", code="child_interface")
    # Both are Struct classes: checked just above.
    request, result = cast("type[msgspec.Struct]", payload), cast("type[msgspec.Struct]", answer)
    fields = msgspec.structs.fields(request)
    # Model choices and a `Files` input travel beside the request (TensorD puts files back).
    beside = slots | ({surface.assets.parameter} if surface.assets is not None else set())
    if any(field.name in beside for field in fields):
        request = msgspec.defstruct(
            request.__name__,
            # Request parameters' defaults are immutable scalars (`_wire_default`), never factories.
            [(f.name, f.type, f.default) for f in fields if f.name not in beside],
            module=module,
            kw_only=True,
            frozen=True,
            forbid_unknown_fields=True,
        )
    choice: object = ModelChoice | None
    models = msgspec.defstruct(
        f"{export}Models",
        [(slot, choice, None) for slot in sorted(slots)],
        module=module,
        kw_only=True,
        frozen=True,
    )
    call = msgspec.defstruct(
        f"{export}Call", [("payload", request), ("models", models)], module=module, frozen=True
    )
    return _CallType(module, export, call, result, models=slots)


# --------------------------------------------------------------------------- state


@dataclasses.dataclass(frozen=True, slots=True)
class _Install:
    """A plan's install waiting for its kernel set's build (`Plan.when_ready`): the set, its build
    on this GPU, the package's install, and its construction's plan reports."""

    name: str
    ready: Callable[[], Launch | None]
    install: Callable[[Launch], None]
    reports: dict[str, Mapping[str, object]]


class _Ranks:
    """GPU 0's hold on one group attempt: once its own handler ends, every follower's answer, and
    the attempt's outcome over all of them (`settle`)."""

    def __init__(self, group: RankGroup, ranks: spmd.Ranks) -> None:
        self.group, self.ranks = group, ranks
        self.settled = False
        #: each follower's own varena record
        self.memory: list[GpuMemory] = []

    def settle(
        self, envelope: InvocationResult | None, outcome: Outcome
    ) -> tuple[InvocationResult | None, Outcome]:
        """GPU 0's handler ended with `outcome`. A failure ends every GPU's attempt (`interrupt`);
        then every follower answers. The attempt's outcome is the first GPU's, in GPU order, that
        did not just end because another did; all succeeded, their results' shapes agree."""
        self.settled = True
        group, ranks = self.group, self.ranks
        ok = outcome.terminal == "succeeded"
        # A follower's failure interrupted the group first: GPU 0's own failure is its consequence.
        followed = group.interrupted
        with contextlib.suppress(Exception):
            ranks.end(ok)
        if not ok:
            group.interrupt()
        mine = Executor._ended(outcome, group.interrupted)
        if followed and not ok:
            mine = Outcome("failed", "runtime", ENDED, outcome.message)
        try:
            frames = group.collect("run", shown=False)
        except GroupRefusal as lost:
            return None, classify(GroupRefusal(f"{lost.message}"[:1200], code="group_broken"))
        replies: list[wire.RunReply] = []
        for follower, frame in zip(group.followers, frames, strict=True):
            try:
                reply = msgspec.convert(frame, wire.RunReply)
            except msgspec.ValidationError as exc:
                group._break(f"{follower.gpu} answered its run malformed: {exc}"[:600])
                return None, classify(GroupRefusal(group.broken, code="group_broken"))
            replies.append(reply)
            rank = follower.rank
            group.working_peaks[rank] = max(
                group.working_peaks.get(rank, 0), reply.working_peak_bytes
            )
            kernel_ready.report(rank, reply.kernels)
            group.began.extend((rank, kernel) for kernel in reply.began)
            if reply.evidence is not None:
                execution_evidence.widen(group.rank_records, rank, reply.evidence)
            if reply.sol_calls:
                attention_sol.record_rank(rank, reply.sol_calls)
            if reply.memory is not None:
                self.memory.append(msgspec.convert(reply.memory, GpuMemory))
            group.rank_timing[rank] = {
                "exchange": reply.exchange,
                "steps": reply.steps,
                "stages": reply.stages,
                "crossed": reply.crossed,
            }
        answered = list(zip(group.followers, replies, strict=True))
        ranks.clear({0: ranks.sequence, **{f.rank: r.meetings for f, r in answered}})
        rows = [(0, mine)] + [
            (f.rank, Outcome(r.terminal, r.origin, r.code, r.detail))
            for f, r in answered
            if not r.ok
        ]
        failed = [(rank, row) for rank, row in rows if row.terminal != "succeeded"]
        if failed:
            rank, cause = next(((r, o) for r, o in failed if o.code != ENDED), failed[0])
            if cause.code == ENDED and rank == 0 and not ok:
                cause = outcome  # no GPU names another cause: GPU 0's own
            if rank == 0:
                return None, cause
            return None, replace(cause, message=ends(f"{group.gpu(rank)}: {cause.message}", 2048))
        theirs = spmd.signature(envelope.result) if envelope is not None else ""
        for follower, reply in answered:
            if reply.signature != theirs:
                return None, classify(
                    GpuDivergence(
                        follower.gpu,
                        "result",
                        f"{group.gpu(0)} returned {theirs[:300]}, "
                        f"{follower.gpu} {reply.signature[:300]}",
                    )
                )
        return envelope, outcome


class _CompositeResidency:
    """The placements of a many-model construction, one per model slot, as one."""

    def __init__(self, rows: Mapping[str, Placement | _CompositeResidency]) -> None:
        self.rows = dict(rows)

    def open_attempt(self) -> None:
        for row in self.rows.values():
            row.open_attempt()

    def plan(
        self, steps: Sequence[str | Collection[str]], request: MemoryRequest | None = None
    ) -> None:
        for row in self.rows.values():
            row.plan(steps, request=request)

    def release(self) -> None:
        for row in self.rows.values():
            row.release()

    @property
    def notes(self) -> dict[str, str]:
        return {f"{name}.{k}": v for name, row in self.rows.items() for k, v in row.notes.items()}

    def baked(self) -> int:
        return sum(row.baked() for row in self.rows.values())

    def document(self) -> dict[str, dict[str, object]]:
        """Each slot's placement's document as one: its notes and graphs keyed by slot."""
        docs = {name: row.document() for name, row in self.rows.items()}
        return {
            part: {
                f"{name}.{key}": value
                for name, doc in docs.items()
                for key, value in doc[part].items()
            }
            for part in ("notes", "graphs")
        }


class _Delivery(TypedDict, total=False):
    """A model's delivery facts, as a group prepare sums them (`plan.wire_document`)."""

    variant: str
    label: str
    materialization: str
    routes: dict[str, int]
    kernels: dict[str, int]


class _PrepareFacts(TypedDict, total=False):
    """The prepare facts this executor writes (`Executor.facts`) and reads back."""

    prepared_unix_ms: int
    prepare_ms: float
    fill_ms: float
    warm_ms: float
    cuda_init_ms: float
    stages: list[tuple[str, float]]
    #: (parameters on meta, parameters on a real device, the bytes those real ones hold)
    substrate_census: list[int]
    filled: int
    filled_bytes: int
    device_free_bytes: int
    device_total_bytes: int
    allocator_bytes: int
    reserved_bytes: int
    rss_bytes: int
    gpu_name: str
    torch_version: str
    cuda_version: str
    declared_scopes: dict[str, list[str]]
    layouts: dict[str, object]
    attention: object
    delivery: _Delivery


class _AttentionAnswer(TypedDict, total=False):
    """A follower's `attention` reply (`select_attention`)."""

    ok: bool
    rank: int
    hosts: dict[str, dict[str, int]]
    code: str
    detail: str


def _construction_record(prepare: Mapping[str, object]) -> Reply:
    """A prepare's run-record entry: when it ended, how long it took and its legs."""
    facts = cast("_PrepareFacts", prepare)  # this executor wrote them
    return {
        "prepared_unix_ms": int(facts.get("prepared_unix_ms", 0)),
        "prepare_ms": float(facts.get("prepare_ms", 0)),
        "fill_ms": float(facts.get("fill_ms", 0)),
        "warm_ms": float(facts.get("warm_ms", 0)),
        "legs_ms": dict(facts.get("stages") or ()),
    }


def _unbound(command: Invoke) -> dict[str, tuple[str, str]]:
    """The on-demand slots TensorD bound no checkpoint, each with why (xs-186)."""
    return dict(command.unbound)


class _OnDemand:
    """An `on_demand=` model argument: built, and its weights fetched, when the function first
    reads it. Until then the runtime's probes see no model, and a request that never reads it
    builds and fetches nothing of it."""

    def __init__(
        self,
        build: Callable[[], Model[object] | _OnDemand],
        need: Callable[[str], None] | None = None,
    ) -> None:
        self._build = build
        self._need = need
        self._model: Model[object] | _OnDemand | None = None
        self._lock = threading.Lock()

    def _cozy_need(self, request_id: str) -> None:
        """`ctx.need`: its weights asked of the machine now, for call `request_id`; its first
        read still builds it. Nothing once it is built."""
        if self._model is None and self._need is not None:
            with contextlib.suppress(SeamError):
                self._need(request_id)

    def _cozy_build(self) -> None:
        """Built now, as its first read would build it: a predicted request that reads it, loaded
        ahead (`Executor.map`, cl-1123). Nothing once it is built."""
        with self._lock:
            if self._model is None:
                self._model = self._build()

    @property
    def _cozy_residency(self) -> Residency | None:
        residency: Residency | None = getattr(self._model, "_cozy_residency", None)
        return residency

    @property
    def _cozy_active(self) -> tuple[str, tuple[str, ...]] | None:
        active: tuple[str, tuple[str, ...]] | None = getattr(self._model, "_cozy_active", None)
        return active

    def __getattr__(self, name: str) -> Any:  # type: ignore[explicit-any]  # forwards to its model
        with self._lock:
            if self._model is None:
                self._model = self._build()
        return getattr(self._model, name)


#: The runtime modules a construction imports, named ONCE so `start` can warm
#: exactly the set `_prepare_first` re-imports (cr-104). Warming a name this tuple omits
#: is a missed saving and never a wrong answer: the prepare imports what it needs either
#: way, and a warm `sys.modules` is the only difference.
_CONSTRUCTION_MODULES = (
    "cozy_runtime.author",
    "cozy_runtime.author._loader",
    "cozy_runtime.author._model",
    "cozy_runtime.internal.derive",
    "cozy_runtime.internal.encoding",
    "cozy_runtime.internal.fill",
    "cozy_runtime.internal.weights",
    "cozy_runtime.internal.resolution",
    "cozy_runtime.internal.triton_kernels",
)


class _PlanRefusal(RuntimeError):
    """A model's execution plan refused its construction."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code


def _fitted(common: Mapping[str, Scalar], fields: Mapping[str, Scalar]) -> list[dict[str, Scalar]]:
    """`fields` in as many rows as an observation's fields take (`FIELDS_CAP`), in order, each row
    `common` too; one row of `common` alone when `fields` is empty."""
    room = FIELDS_CAP - len(common)
    items = list(fields.items())
    rows = [{**common, **dict(items[at : at + room])} for at in range(0, len(items), room)]
    return rows or [dict(common)]


def _dense(kernels: Iterable[str]) -> str:
    """The dense reference the Sol kernels among `kernels` recompute rows with."""
    sparse = attention.sparse_names(kernels)
    return ", ".join(dict.fromkeys(attention.dense_identity(name) for name in sparse))


def _attention_divergence(mine: Choice, reply: Mapping[str, object]) -> str:
    """How a follower's answer to rank 0's selection differs from it; "" when it serves it."""
    if not reply.get("ok"):
        return f"{reply.get('code', '')}: {reply.get('detail', '')}"
    try:
        theirs = msgspec.convert(reply.get("choice"), Choice)
    except msgspec.ValidationError as exc:
        return f"an unreadable selection: {exc}"
    return attention.difference(mine, theirs)


def _segment(stage: str, step: int, held: attention.Applied, at_us: int = 0) -> Reply:
    """A selection a run served from step `step` of `stage` on (`execution_evidence`)."""
    return {
        "stage": stage,
        "step": step,
        "at_us": at_us or execution_evidence.now_us(),
        "observed": execution_evidence.observed(held.hosts),
        "dense": _dense(held.totals()),
    }


class Executor:
    """One epoch's mutable state. Everything here dies with the process.

    The PROCESS is one instance (`host is self`); each loaded construction is a child
    instance holding that construction's generation (`host` is the process). Process facts
    - the seam, the group, torch, the discovered package - live on the host and are copied
    into a child when it is made; generation facts live only on the child.
    """

    def __init__(
        self,
        channel: Channel,
        root: Path,
        fill_forensics_dir: str = "",
        *,
        rank: int = 0,
        world: int = 1,
        host: Executor | None = None,
        construction: str = "",
    ) -> None:
        self.channel = channel
        self.root = root
        self.host: Executor = host or self
        #: HOST ONLY: each signer's newest bearer for each endpoint, which the seam keeps
        #: current as it reads (`Mux`) and every TensorFS request asks (`weights_store.Bearer`)
        self.bearers: weights_store.Bearers = (
            host.bearers if host is not None else weights_store.Bearers()
        )
        #: HOST ONLY: the seam every thread reads through, the attempts in flight and the lock
        #: their fetch channel opens and closes under
        self.mux: Mux = (
            host.mux
            if host is not None
            else Mux(
                channel,
                functools.partial(_supplied, self.bearers),
                self._discard,
                self.release_constructions,
            )
        )
        self.in_flight: _InFlight = host.in_flight if host is not None else _InFlight()
        #: HOST ONLY: a call's lookup of its construction, a load's registration and a release's
        #: removal, each against the others (`_using`, `release_constructions`)
        self._lookup: threading.Lock = host._lookup if host is not None else threading.Lock()
        #: HOST ONLY: the construction keys a load is building or binding now (`_loads`)
        self.loading: set[str] = set()
        #: calls on this construction now, from their lookup to their end (`_using`)
        self.calls = 0
        #: the TensorFS checkpoints this generation opened, closed when it is released
        self.opened: list[Checkpoint] = []
        #: the construction key this generation was loaded under; "" on the host
        self.construction = construction
        #: HOST ONLY: every loaded construction and the active one. One memory decides where
        #: all their weights live (`internal.residency`), and the execution layer runs
        #: torch under it (`internal.execution`, imported with the device).
        self.constructions: dict[str, Executor] = {}
        self.memory: Memory | None = None
        #: HOST ONLY: Start's development GPU memory limit, the memory's budget (the card's size)
        self.gpu_memory_limit: int | None = None
        self.shared = False
        #: Each GPU's limit while it drives the display (0: none): its total less what it keeps free.
        self.display_limit: tuple[int, ...] = ()
        self.execution: ModuleType | None = None
        #: HOST ONLY: each attempt's open request, by request id (`ctx.plan` replaces its plan)
        self.requests: dict[str, MemoryRequest] = {}
        #: HOST ONLY: TensorD's lease namespace from `Start` (None: no lease, its rows alone);
        #: rank 0 forwards it in its followers' Start
        #: The machine's sealed TensorFS cache directory.
        self.store: Path | None = None
        #: HOST ONLY: the constructed slots built on first use (`on_demand=`), by the same path
        self.on_demand: frozenset[str] = frozenset()
        #: each request's on-demand models, by its id, then by parameter: their prepare facts
        #: (its run record's `on_demand`)
        self.built_on_demand: dict[str, dict[str, Reply]] = {}
        self.active = ""
        self.started = False
        #: torch, the Runtime and the package are imported (`Start.import_only`); no device yet
        self.imported = False
        #: children forked from this import-only process and not reaped yet (`fork/1`)
        self.forked: set[int] = set()
        self.package_warmed = False
        #: rank 0 only: each follower's own start ledger, in rank order
        self.follower_stages: list[list[object]] = []
        #: this generation's load reply
        self.load_reply: Reply = {}
        #: HOST ONLY: this process's start, for the execution record (wall ms and its legs)
        self.boot: Reply = {}
        #: HOST ONLY: when this executor began (unix ms), its import-only parent's start for a
        #: fork: a package set built since was built for it (`triton_kernels.sources`)
        self.since_unix_ms = time.time() * 1000
        #: HOST ONLY: this rank's pid, host ordinal, GPU uuid and arch, read once after device init
        self._identity: execution_evidence.Identity | None = None
        #: THIS process's rank in its generation's group and the group's size (cr-068). A
        #: plain executor is rank 0 of a world of 1 and forms nothing; rank 0 of a wider
        #: world spawns and drives the followers; a follower's channel is rank 0's seam.
        self.rank = int(rank)
        self.world = int(world)
        if self.world > 1:
            kernel_ready.group(self.rank, self.world)
        self.group: RankGroup | None = None
        #: the kernels that began serving as this attempt was admitted (`_grant`)
        self._granted: list[str] = []
        self.pg: torch.distributed.ProcessGroup | None = None
        #: between `join` and `form`: this follower's rank spec and the store it reached
        self._forming: tuple[RankSpec, Store] | None = None
        #: HOST ONLY: the group's handle as every installed component reads it (`CpComms`)
        self.comms: cp.CpComms | None = None
        #: rank 0 only: the measured links and route this group formed over
        self.transport: links.Transport | None = None
        #: a follower's watcher aborted its collectives; cleared when the group forms again
        self._interrupted = threading.Event()
        self._device_ready = False
        #: opens the running Start's or Load's varena request once the device is up
        self._boundary: Callable[[], None] | None = None
        #: HOST ONLY: process-lifetime execution stream, selected on every Runtime worker.
        #: Library workspaces/tensors may retain it until exit; do not destroy it at unload.
        self.execution_stream: torch.cuda.Stream | None = None
        self._startup_reported = False
        #: cr-038: the fill plane's capture directory, taken from the sealed environment
        #: snapshot at process entry and passed down — never read ambiently.
        self.fill_forensics_dir = fill_forensics_dir
        self.torch: ModuleType | None = None
        #: The BACKEND this epoch serves. Every device operation below goes through
        #: `accel` with it, so the whole process holds exactly one backend conditional and
        #: it is this line (#447). A weightless executor never reaches a device at all.
        self.device_kind = accel.host_backend_family()
        self.registry: ModelRegistry | None = None
        self.backend: Backend | None = None
        self.residency: Placement | _CompositeResidency | None = None
        self.model_executors: list[Executor] = []
        self.models: dict[str, Model[object] | _OnDemand] = {}
        #: (model, component) of every sharded root this process holds
        self.group_sharded: set[tuple[str, str]] = set()
        #: the many-model construction this per-model generation belongs to, if any
        self._group_parent: Executor | None = None
        self._group_model_key = ""
        self.surface_names: dict[str, Surface] = {}
        self.discovered: Discovered | None = None
        #: HOST ONLY: what its attempts may call (`Start.call_interfaces`), and their bindings
        self.call_interfaces: tuple[CallInterface, ...] = ()
        self._bound_calls: tuple[tuple[CallInterface, ...], CallBindings] | None = None
        self.ready = False
        self.poisoned = ""
        #: its followers were sent the load: from here a refusal leaves them mid-protocol
        self.commanded = False
        #: by model binding path: the execution plan it installed (its fused glue's identity),
        #: "" when eager
        self.planned: dict[str, str] = {}
        #: per binding path, what its execution plan reported (`Plan.report`)
        self.plan_reports: dict[str, dict[str, Mapping[str, object]]] = {}
        #: by request: an attempt's handler outcome, the stage it last reported and its record,
        #: the reason an attempt whose tail raised still answers with (`unsettled`)
        self.handled: dict[str, tuple[Outcome, str, AuthorAttempt]] = {}
        self.constructed_model_digest = ""
        #: What the runtime pinned on this generation's attention sites (cr-124). One BOOT
        #: line, not a per-attempt record: the choice is a function of device and image.
        self.attention: attention.Applied | None = None
        self.attention_defaults = attention.Snapshot(())
        #: this construction's selection, made again between requests (`_upgrade_attention`),
        #: passing over what `passed` names
        self._reselect: _Reselect | None = None
        #: kernel installs waiting for their build on every GPU (`Plan.when_ready`), by set name
        self._installs: list[_Install] = []
        #: Device facts for this prepared generation, reused for per-request pin checks.
        self.device_facts: DeviceFacts | None = None
        #: The hardware class attention selected for (`arch.klass`): the group's, in a group.
        self.attention_class = ""
        #: the model's `attention_bits`: each site's level (`attention.level`)
        self.attention_bits: int | Mapping[str, int] = 16
        #: a follower's hold of rank 0's attention selection for the current attempt
        self._attention_hold = contextlib.ExitStack()
        self._producer_hold: tuple[str, dict[str, object]] | None = None
        self.facts: Reply = {}
        #: what this generation's plan serves decoded because the device refused its leaf
        self.refused_leaves: tuple[RefusedLeaves, ...] = ()
        self.schema_digests: dict[str, str] = {}
        #: request_id -> the record `prepare_request` resolved, run by `invoke`
        self.prepared: dict[str, PreparedRequest] = {}
        #: prepared requests whose invoke has not come (`awaiting_invoke`); a refused invoke
        #: leaves its record in `prepared` for the retry, not here
        self.awaiting: set[str] = set()
        # A cancel may arrive on the seam reader while preflight is still running.
        self._prepared_lock = threading.Lock()
        #: the command order `serve` keeps, woken when a prepared request goes (`_discard`)
        self.order: _Order | None = None
        self.attempts = 0

    # ------------------------------------------------------------------ prepare

    def handle(self, command: commands.Command, forwarded: Forwarded) -> Reply:
        """Answer one decoded command (a follower's `shutdown` ends its loop before this)."""
        match command:
            case Hello():
                return self.hello()
            case Join():
                return self.join(command)
            case Form():
                return self.form(command)
            case Attention():
                return self.select_attention(command)
            case Kernels():
                return self.kernels(command)
            case Fork():
                return self.fork(command)
            case Start():
                return self.start(command)
            case Load():
                with self._loads(command.construction):
                    return self.load(command, forwarded)
            case PrepareRequest():
                with call_scope.preparing(command.request_id):
                    return self.serve_request(command)
            case Invoke():
                with self._call(command):
                    try:
                        return self._settled(self.serve_invoke(command))
                    except Exception as exc:
                        target = self.constructions.get(command.construction, self)
                        return self.unsettled(target, exc, command.request_id)
            case Map():
                return self.map(command)
            case _:
                # `cancel` is the seam's (`Mux`), and `shutdown` ends the loop.
                raise AssertionError(f"{type(command).__name__} is not answered here")

    @contextlib.contextmanager
    def _call(self, command: Invoke) -> Iterator[None]:
        """An Invoke in its own place (`call_scope`); a fault that ends this process with it is
        told in its own log."""
        with call_scope.entered(_scratch(command), command.request_id) as placed:
            try:
                yield
            except BaseException as exc:
                if placed and not isinstance(exc, Exception):
                    traceback.print_exc()
                    _TOLD.add(command.request_id)
                raise

    def hello(self) -> Reply:
        """What TensorD (`Hello`) and rank 0 (`group._Hello`) read: who this process is, its
        versions and its seal."""
        return {
            "ok": True,
            "pid": os.getpid(),
            "ppid": os.getppid(),
            "pgid": _group(),
            "runtime_version": RUNTIME_VERSION,
            "tensorfs_version": _distribution_version("tensorfs"),
            "sealed": dict(_SEALED),
            "rank": self.rank,
            "world": self.world,
            # TensorD may send `preview` (a client watches a call's previews): `author.preview`.
            "previews": 1,
            # TensorD may send `release` (idle constructions go): `release_constructions`.
            "releases": 1,
        }

    # ------------------------------------------------------------- the group (cr-068)

    def _initialize_device(self, torch: ModuleType) -> Reply | None:
        """Runtime's ONE explicit accelerator init boundary, idempotent per process.

        Under a group every rank pins its own card: rank r of a seal naming K entries is
        card r of that seal, made current before any allocation. A CUDA context that
        already exists when this runs is a refusal (`cuda_initialized_before_runtime`) -
        something else picked a device first.
        """
        owner = self.host
        if not owner._startup_reported:
            # Observe before the explicit boundary on every rank, including a
            # previously adopted context. Stderr survives even a pre-reply crash.
            print(
                "[executor] prepare startup: "
                + json.dumps(
                    prepare_diagnostics.startup_facts(
                        rank=self.rank, world=self.world, device_kind=self.device_kind
                    ),
                    sort_keys=True,
                ),
                file=sys.stderr,
                flush=True,
            )
            owner._startup_reported = True
        if self._device_ready:
            return None
        if accel.initialized(torch, self.device_kind):
            return {
                "ok": False,
                "code": "cuda_initialized_before_runtime",
                "detail": "Torch CUDA was already initialized before Runtime's explicit "
                "allocator boundary; package execution is refused",
            }
        numerical_environment.apply(torch, self.device_kind)
        contract.pin(torch)
        try:
            accel.bind_allocator(torch, self.device_kind)
            if self.device_kind == "cuda":
                # A rank takes its own GPU; a plan that constructs nothing holds them all here.
                for index in [self.rank] if self.world > 1 else range(len(_sealed_entries()) or 1):
                    varena.activate(index, shared=owner.shared)
            accel.initialize(torch, self.device_kind)
            if self.device_kind == "cuda":
                index = self.rank if self.world > 1 else 0
                torch.cuda.set_device(index)
                owner.execution_stream = accel.owned_stream(torch, index)
                # This first command entered before a stream existed. Select it now, before
                # Memory, library warm-up or any package allocation/launch can run.
                torch.cuda.set_stream(owner.execution_stream)
                kernel_ready.EXECUTION[0] = functools.partial(
                    torch.cuda.stream, owner.execution_stream
                )
                _activity.WORKER_CONTEXT = lambda: torch.cuda.stream(torch.cuda.current_stream())
            self._open_memory(torch)
        except ResidencyError as exc:
            return {"ok": False, "code": "weight_residency_unavailable", "detail": str(exc)}
        if self._boundary is not None:
            self._boundary()
        accel.first_launches(torch, self.device_kind)
        self._device_ready = True
        place(self._device())
        return None

    def _execution_context(self) -> contextlib.AbstractContextManager[object]:
        """Enter the process's CUDA stream on a command, idle or readiness worker.

        Before device initialization this is cold, preserving Hello/Fork behavior. Torch's
        stream context selects the stream's device and restores the caller's actual stream.
        """
        stream = self.host.execution_stream
        if stream is None:
            return contextlib.nullcontext()
        torch = cast("ModuleType", self.torch)  # a stream exists only once the device opened torch
        return cast("contextlib.AbstractContextManager[object]", torch.cuda.stream(stream))

    def _open_memory(self, torch: ModuleType) -> None:
        """This executor's local residency and its pure-site execution helpers."""
        from cozy_runtime.internal import execution
        from cozy_runtime.internal.residency import Memory

        host = self.host
        if host.memory is not None:
            return
        device = self._rank_device(torch)
        memory = Memory.open(device, budget_bytes=self._card_budget(device), shared=host.shared)
        if device.type == "cuda":  # steps report the device's time beside the host's
            DEVICE[:] = [execution.Steps()]
            contract.REFUSALS[0] = execution.refusals(device.index or 0)
        PLANS[:] = [host.serving]
        _split.install(execution)
        attention_ulysses.install(execution)
        host.execution = execution
        host.memory = memory

    def _rank_identity(self) -> execution_evidence.Identity:
        owner = self.host
        if owner._identity is None:
            owner._identity = execution_evidence.identity(
                cast("ModuleType", self.torch),  # imported before a request reaches here
                self.device_kind == "cuda" and accel.present(self.torch, self.device_kind),  # type: ignore[arg-type]  # torch is imported before a request reaches here
                self.rank if self.world > 1 else 0,
                _sealed_entries(),
            )
        return owner._identity

    def _execution(
        self,
        request_id: str,
        pin: str,
        choices: attention.Applied | None,
        start_us: int,
        end_us: int,
        impl: str = "",
        segments: Sequence[Mapping[str, object]] = (),
        seen: attention_ulysses.Seen | None = None,
    ) -> Reply:
        """`request_id`'s attempt's execution record: degree, every GPU, and the setup it ran on."""
        gpus = [
            execution_evidence.record(
                self._rank_identity() if self.torch is not None else {"pid": os.getpid()},
                start_us,
                end_us,
                execution_evidence.attention(
                    pin,
                    execution_evidence.observed(choices.hosts) if choices else "",
                    impl,
                    attention.evidence(seen),
                    segments,
                    choices.fallbacks if choices else (),
                    self._attention_class(),
                    attention.served_sites(choices, seen),
                ),
                self._kernel_sources(),
            )
        ]
        if self.group is not None:
            numbers = _gpu_numbers(self.world)
            for follower in self.group.followers:
                gpu = numbers[follower.rank] if follower.rank < len(numbers) else -1
                row = self.group.rank_records.get(follower.rank) or execution_evidence.record(
                    {"pid": follower.pid, "gpu": gpu}, 0, 0
                )
                gpus.append({**row, "attention": {**row["attention"], "requested": pin}})
        facts = self.facts
        transport = self.host.transport
        crossing: Reply = {}
        if transport is not None:
            from cozy_runtime.internal.parallel import ulysses

            crossing = {
                "transport": {
                    **transport.document(),
                    "exchange": ulysses.taken(),
                    "stages": spmd.taken(),
                }
            }
        if self.group is not None:
            # each follower's exchanges, step points and stalls, by its GPU (`wire.RunReply`)
            crossing["followers"] = {
                self.group.gpu(rank): timing for rank, timing in self.group.rank_timing.items()
            }
        return {
            "degree": self.world,
            "gpus": gpus,
            **crossing,
            "executor": dict(self.host.boot),
            "plan": {k: v for m in self.model_executors or [self] for k, v in m.planned.items()},
            "plan_reports": {
                k: dict(v)
                for m in self.model_executors or [self]
                for k, v in m.plan_reports.items()
            },
            "construction": _construction_record(facts),
            # Each on-demand model this request built, inside the stage that first read it; one an
            # earlier request built is that one's (cl-1103: a call answers for its own request).
            "on_demand": {
                p: _construction_record(f)
                for p, f in self.built_on_demand.pop(request_id, {}).items()
            },
        }

    def _follow_display(self, command: Invoke) -> None:
        """A display GPU's limit as its display uses it now: the machine reads it for each request
        (an older one never sends it, and the limit stays Start's)."""
        limits = tuple(command.display_limit)
        memory = self.host.memory
        if limits and memory is not None and memory.cuda:
            self.host.display_limit = limits
            memory.limit(self._card_budget(memory.device))

    def _card_budget(self, device: TorchDevice) -> int | None:
        """The development `gpu_memory_limit`, and on a GPU that drives a display its limit
        while it does (varena's limit counts the driver's own charge), the lower of the two."""
        host = self.host
        index = device.index or 0
        cuda = device.type == "cuda" and index < len(host.display_limit)
        limit = host.display_limit[index] if cuda else 0
        if not limit:
            return host.gpu_memory_limit
        budget = limit if host.gpu_memory_limit is None else min(host.gpu_memory_limit, limit)
        print(f"[memory] GPU {index} drives a display: at most {budget >> 20} MiB", file=sys.stderr)
        return budget

    def _seal_fits(self, degree: int) -> bool:
        """A group of `degree` drives one sealed GPU per process; a CPU group (gloo, the free
        end-to-end test's) any number of processes."""
        return degree <= 1 or self.device_kind != "cuda" or degree == len(_sealed_entries())

    def _kernel_sources(self) -> list[dict[str, object]]:
        """Where each package Triton set this GPU loaded came from (`triton_kernels.sources`)."""
        built = sys.modules.get("cozy_runtime.internal.triton_kernels")
        if built is None or self.torch is None or self.device_kind != "cuda":
            return []
        index = self._rank_device(self.torch).index or 0
        return cast("list[dict[str, object]]", built.sources(index, self.host.since_unix_ms))

    def _rank_device(self, torch: ModuleType) -> TorchDevice:
        device: TorchDevice
        if self.device_kind == "cuda" and accel.present(torch, self.device_kind):
            device = torch.device("cuda", self.rank if self.world > 1 else 0)
        elif self.device_kind == "mps" and accel.present(torch, self.device_kind):
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        return device

    def join(self, command: Join) -> Reply:
        """A FOLLOWER's first half of the group: rank 0's store opened and its device current.
        Its answer is the readiness every GPU gives before any enters group init (`form`)."""
        if self.rank == 0:
            return {"ok": False, "code": "not_a_follower", "detail": f"{_gpu(0)} forms the group"}
        self._forming = None
        if command.abort:
            watcher = socket.socket(fileno=self.channel.recv_descriptor())
            threading.Thread(
                target=self._watch_abort, args=(watcher,), name="group-abort", daemon=True
            ).start()
        if self.poisoned:
            return {"ok": False, "code": "poisoned_generation", "detail": self.poisoned}
        _restore_seal()
        import torch

        self.torch = torch
        if command.again:
            # Rank 0 interrupted before it asked: the watcher has aborted the old group.
            self._interrupted.wait()
            self._interrupted.clear()
            rejoined()
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
        spec = RankSpec(
            rank=self.rank,
            world=self.world,
            store=command.store,
            backend=command.backend or "nccl",
            nccl=dict(command.nccl),
        )
        if spec.backend == "nccl":
            # This rank's card becomes current HERE, through the one init boundary: the
            # NCCL communicator binds to the current device. A gloo group (the CPU stand-in
            # the suite proves rendezvous on) touches no device.
            refused = self._initialize_device(torch)
            if refused is not None:
                self.poisoned = f"join refused: {refused['code']}"
                return refused
        try:
            self._forming = (spec, ready_rank(torch, spec, _SEALED))
        except Exception as exc:
            return self._unformed(exc, "join")
        return {"ok": True, "rank": self.rank, "world": self.world, "backend": spec.backend}

    def form(self, command: Form) -> Reply:
        """A FOLLOWER's second half: every GPU said it is ready, so it enters group init."""
        forming, self._forming = self._forming, None
        if forming is None:
            return {
                "ok": False,
                "code": "group_unformed",
                "detail": f"{_gpu(self.rank)} was not joined",
            }
        spec, store = forming
        reply = {"ok": True, "rank": self.rank, "world": self.world, "backend": spec.backend}
        try:
            self.pg = form_rank(cast("ModuleType", self.torch), spec, store)  # opened at start
            if command.exchange:
                tier = self._host_tier()
                exchange, reply["check"] = copy_engine.form(
                    self.torch, self.pg, self.rank, self.world, command.exchange, tier  # type: ignore[arg-type]  # torch is imported before a request reaches here
                )
                copy_engine.install(exchange, self.pg)
        except Exception as exc:
            return self._unformed(exc, "form")
        spmd.formed()
        if self.comms is not None:
            self.comms.pg = self.pg
        return reply

    def _unformed(self, exc: Exception, step: str) -> Reply:
        if aborted():  # GPU 0 aborted a stalled formation: it forms again (`RankGroup._watch`)
            ended = f"{_gpu(self.rank)}: {step} ended by GPU 0"
            return {"ok": False, "code": ENDED, "detail": ended}
        self.poisoned = f"{step} failed: {type(exc).__name__}"
        detail = f"{_gpu(self.rank)} could not {step} the group: {type(exc).__name__}: {exc}"
        return {
            "ok": False,
            "code": "group_unformed",
            "detail": detail[:900],
            "traceback": prepare_diagnostics.exception_trace(exc),
        }

    def _group_exchange(self) -> str:
        """The exchange this group forms with beside NCCL (`links.Links.exchange`), or none."""
        if self.group is None or self.group.backend != "nccl" or self.transport is None:
            return ""
        name = self.transport.links.exchange
        return "" if name == "nccl" else name

    def _host_tier(self) -> varena.Pages | None:
        """This GPU's host tier, which a host-staged exchange's inbox comes from."""
        memory = self.host.memory
        return memory.pages if memory is not None else None

    def _formed(self, pg: torch.distributed.ProcessGroup) -> None:
        """Rank 0 maps the exchange of the group and checks its bytes (`copy_engine.form`)."""
        assert self.transport is not None
        exchange, self.transport.check = copy_engine.form(
            self.torch, pg, 0, self.world, self._group_exchange(), self._host_tier()  # type: ignore[arg-type]  # torch is imported before a request reaches here
        )
        copy_engine.install(exchange, pg)
        self.transport.route = exchange.name if exchange is not None else "nccl"

    def _formation_stalled(self, step: str, why: str) -> None:
        """A formation stalled where NCCL connects and moves its first bytes, over peer memory
        beyond NVLink: this boot's later groups form without it (`links.demote`). This process
        keeps its route; NCCL reads it once."""
        if (
            step in LINK_STEPS
            and self.transport is not None
            and self.transport.nccl.get("NCCL_P2P_LEVEL") == "SYS"
        ):
            links.demote(
                links.directory(_SEALED),
                _sealed_entries()[: self.world],
                f"a group stalled in {step} over peer memory: {why}",
            )

    def _refuse_start(self, why: str) -> bool:
        """This start's group cannot form and GPU 0's process is about to end: the start is
        refused first, so the call fails `group_unformed`, not as an executor that ended."""
        if self.started:
            return False
        refused = {"ok": False, "code": "group_unformed", "detail": why[:900], "reply": "start"}
        _send_reply(self.channel, refused)
        return True

    def _watch_abort(self, watcher: socket.socket) -> None:
        """A follower's collectives end when rank 0 says so (`RankGroup.interrupt`): its main
        thread may be inside one, where no command reaches it."""
        with watcher:
            try:
                while byte := watcher.recv(1):
                    if byte == STACKS:  # a stalled formation: this GPU's threads, for its record
                        with contextlib.suppress(OSError, ValueError):
                            sys.stderr.write(f"group_stalled: {_gpu(self.rank)}'s threads:\n")
                            sys.stderr.flush()
                            faulthandler.dump_traceback(sys.stderr, all_threads=True)
                    abort_process_group()
                    self._interrupted.set()
            finally:
                # Ended (rank 0 closed it, or the abort raised): a join waiting on it goes on.
                self._interrupted.set()

    def _group_reform(self) -> None:
        """After an attempt the group's interrupt ended (a GPU failed, ran short of memory or was
        cancelled), the group forms again for the next one; weights stay (§5.5)."""
        assert self.group is not None and self.torch is not None
        exchange = self.host._group_exchange()
        self.host.pg = self.group.form(
            self.torch,
            _SEALED,
            again=True,
            exchange=exchange,
            formed=self.host._formed if exchange else None,
        )
        spmd.formed()
        if self.host.comms is not None:
            self.host.comms.pg = self.host.pg

    def run(self, frame: Reply) -> Reply:
        """A FOLLOWER's part of GPU 0's attempt: the same handler on the same request (`spmd`)."""
        if self.rank == 0:
            return {
                "ok": False,
                "code": "not_a_follower",
                "detail": f"{_gpu(0)} takes its attempts from the machine",
            }
        try:
            asked = commands.decode(cast("dict[str, object]", frame["prepare"]))[0]
            command = commands.decode(cast("dict[str, object]", frame["invoke"]))[0]
            entropy, tag = int(cast("int", frame["entropy"])), str(frame["tag"])
            if not isinstance(asked, PrepareRequest) or not isinstance(command, Invoke):
                raise ValueError("a run carries a prepare_request and an invoke")
        except (KeyError, TypeError, ValueError, msgspec.ValidationError) as exc:
            self.poisoned = "a malformed run"
            return {"ok": False, "code": "gpu_divergence", "detail": f"{exc}"[:900]}
        target = self._target(command, attempt=False)  # GPU 0 activated it
        if isinstance(target, dict):
            return target
        with call_scope.entered(_scratch(command), command.request_id):
            return target._rank_attempt(asked, command, entropy, tag)

    def _rank_attempt(
        self, asked: PrepareRequest, command: Invoke, entropy: int, tag: str
    ) -> Reply:
        """The attempt on this follower: prepared and run as GPU 0 runs it, in a private spool,
        with no progress, publish or child calls, its saves recording only what they would
        save. Its reply is how its handler ended and its part of the record."""
        if not self.ready or self.poisoned or self.torch is None or self.discovered is None:
            code = "poisoned_generation" if self.poisoned else "executor_not_ready"
            return {"ok": False, "code": code, "detail": self.poisoned or "no generation is Ready"}
        ranks = spmd.Ranks(
            rank=self.rank,
            world=self.world,
            # A follower runs an attempt only in its formed group.
            pg=cast("torch.distributed.ProcessGroup", self.host.pg),
            device=self._rank_device(self.torch),
            tag=tag,
            gpu=_gpu,
        )
        held = attention.observed(self._attention_roots())
        hold = self.host._producer_hold
        states = hold[1] if hold is not None and hold[0] == self.construction else None
        spool = Path(tempfile.mkdtemp(prefix=f"cozy-gpu{self.rank}-"))
        started_us = execution_evidence.now_us()
        rows: list[GpuMemory] = []
        sol: dict[str, int] = {}
        served = attention_ulysses.Seen()
        envelope: InvocationResult | None = None
        outcome: Outcome | None = None
        record: AuthorAttempt | None = None
        working = 0
        exchange: dict[str, float] = {}
        from cozy_runtime.internal.parallel import ulysses

        ulysses.taken()  # what an earlier attempt left uncounted is not this one's
        spmd.taken()
        stage_memo.ENGINE.open(None, spool)
        if self.residency is not None:
            self.residency.open_attempt()
        try:
            with (
                self._request(
                    command.request_id, code_path(asked.entrypoint, asked.payload)
                ) as rows,
                attention_sol.observing(held=states) as sol,
                attention_ulysses.observing() as served,
                spmd.attempt(ranks, entropy),
            ):
                try:
                    registration = self.discovered.app.get(asked.entrypoint)
                    prepared = prepare(
                        registration,
                        asked.payload,  # type: ignore[arg-type]  # an invoke's payload is a JSON object
                        # TensorFS's own InputMetadata: it has every field prepare reads.
                        input_metadata=asked.input_metadata,  # type: ignore[arg-type]
                    )
                    envelope, outcome, record = run_prepared(
                        prepared,
                        Invocation(
                            request_id=command.request_id,
                            spool=spool,
                            deadline=_deadline(command.deadline_s),
                            device=self._device(),
                            cancel=self.host._interrupted.is_set,
                            # An on-demand proxy stands for its model (`_OnDemand.__getattr__`).
                            models=cast("Mapping[str, Model[object]]", self.models),
                            unbound=_unbound(command),
                            recipes=self.discovered.recipes,
                            trees=command.trees,
                            assets=_granted_inputs(command),
                            max_output_bytes=command.max_output_bytes,
                            writes=False,
                        ),
                    )
                except Exception as exc:
                    outcome = classify(exc)
                finally:
                    with contextlib.suppress(Exception):
                        ranks.end(outcome is not None and outcome.terminal == "succeeded")
                memory = self.host.requests.get(command.request_id)
                if outcome is not None and memory is not None:
                    memory.completed = outcome.terminal == "succeeded"
                if self.host.memory is not None:
                    working = accel.allocator_peak(self.host.memory, command.request_id)
                exchange = ulysses.taken()
        except Exception as exc:
            outcome = classify(exc)
            with contextlib.suppress(Exception):
                ranks.end(False)
        finally:
            stage_memo.ENGINE.close(lambda *_, **__: None)
            shutil.rmtree(spool, ignore_errors=True)
            # As GPU 0's last attempt out: its stream drains, then the last step's holds go.
            with contextlib.suppress(Exception):
                accel.drain(self.torch, self.device_kind)
            if self.residency is not None:
                self.residency.release()
        assert outcome is not None
        outcome = self._ended(outcome, self.host._interrupted.is_set())
        failed = outcome.terminal == "failed"
        if failed and (
            outcome.code == DEVICE_FAULT or not accel.healthy(self.torch, self.device_kind)
        ):
            self._poison(f"device fault: {outcome.message}"[:300])
        reply = wire.RunReply(
            ok=outcome.terminal == "succeeded",
            code=outcome.code,
            detail=ends(outcome.message, 900),
            terminal=outcome.terminal,
            origin=outcome.origin,
            signature=spmd.signature(envelope.result) if envelope is not None else "",
            meetings=ranks.sequence,
            sol_calls=dict(sol),
            working_peak_bytes=working,
            evidence=execution_evidence.record(
                self._rank_identity(),
                started_us,
                execution_evidence.now_us(),
                execution_evidence.attention(
                    observed=execution_evidence.observed(held.hosts),
                    impl=attention.implementations(served),
                    kernels=attention.evidence(served),
                    klass=self._attention_class(),
                    sites=attention.served_sites(held, served),
                ),
                self._kernel_sources(),
            ),
            memory=msgspec.to_builtins(rows[0]) if rows else None,
            exchange=exchange,
            crossed=spmd.taken(),
            steps={
                name: list(track.series or ())
                for name, track in (record.attribution.steps if record else {}).items()
            },
            stages={
                name: round(track.total_ms, 1)
                for name, track in (record.attribution.stages if record else {}).items()
            },
        )
        return {**msgspec.to_builtins(reply), "rank": self.rank, "poisoned": bool(self.poisoned)}

    def _poison(self, why: str) -> None:
        """This process serves nothing more; its first cause stays its cause."""
        self.poisoned = self.poisoned or why

    @staticmethod
    def _ended(outcome: Outcome, interrupted: bool) -> Outcome:
        """An aborted collective after the group's interrupt is that GPU's call ending, not
        its device failing (`spmd`)."""
        if interrupted and outcome.collective:
            return Outcome("failed", "runtime", ENDED, outcome.message)
        return outcome

    @contextlib.contextmanager
    def _ranks(self, command: Invoke, prepared: PreparedRequest) -> Iterator[_Ranks | None]:
        """GPU 0's side of a group attempt: every follower is sent the same request (`run`)
        before GPU 0's handler starts, and answers once its own ends (`_Ranks.settle`)."""
        group, asked = self.group, prepared.asked
        if group is None:
            yield None
            return
        assert isinstance(asked, PrepareRequest)
        entropy = secrets.randbits(63)
        tag = f"{entropy:016x}"
        ranks = spmd.Ranks(
            rank=0,
            world=self.world,
            # A formed group has its process group, and an attempt runs after the device is up.
            pg=cast("torch.distributed.ProcessGroup", self.host.pg),
            device=self._rank_device(cast("ModuleType", self.torch)),
            tag=tag,
            gpu=_gpu,
            # its long meeting waits are the run's stage; a follower's attempt tells nothing
            stage=request_path.told,
        )
        group.broadcast(
            {
                "cmd": "run",
                "prepare": commands.encode(asked),
                "invoke": commands.encode(command),
                "entropy": entropy,
                "tag": tag,
                "kernels": list(kernel_ready.agreed()),
            }
        )
        attempt = _Ranks(group, ranks)
        try:
            with spmd.attempt(ranks, entropy):
                yield attempt
        finally:
            if not attempt.settled:
                with contextlib.suppress(Exception):
                    attempt.settle(None, Outcome("failed", "runtime", ENDED, "GPU 0 failed"))

    def _group_refusal(self, exc: GroupRefusal, *, closing: bool = True) -> Reply:
        """A group that could not form or hold is THIS process's poison: the worker
        rebuilds the whole cgroup, never a partial group."""
        self.poisoned = f"group: {exc.code}"
        if closing and self.group is not None:
            self.group.close()
        return {"ok": False, "code": exc.code, "detail": exc.message[:900]}

    def _install_group(
        self, torch: ModuleType, model: Model[object], homes: Mapping[str, int]
    ) -> Reply | None:
        """Every GPU shards its replica's `_cp_plan` components and keeps the placeable
        components TensorD homed on its GPU (`Binding.homes`); every GPU runs the handler."""
        if self.world <= 1:
            return None
        owner = self.host
        roots = cast("Backend", self.backend).roots  # a member shards after its load
        candidates = cp.sharding_candidates(model)
        # An explicitly group-compatible auxiliary model can be replicated beside a
        # sharded model. The complete multi-model prepare still requires a sharded root.
        installed: tuple[str, ...] = ()
        if candidates or self._group_parent is None:
            if owner.comms is None:
                owner.comms = cp.CpComms(owner.pg, self.rank, self._rank_device(torch))
            try:
                installed = cp.install_context_parallel(model, degree=self.world, comms=owner.comms)
            except GroupRefusal as exc:
                return self._group_refusal(exc)
        record = model._cozy_record
        skipped = set(record.skipped) if record is not None else set()
        sharded: set[str] = set()
        for label, component in candidates:
            component_name = next((name for name, root in roots.items() if root is component), None)
            if component_name is None and label.rpartition(".")[2] in skipped:
                continue  # on meta: the binding does not select it
            if component_name is None:
                return self._group_refusal(
                    GroupRefusal("a sharded component is not a prepared root")
                )
            owner.group_sharded.add((self._group_model_key, component_name))
            sharded.add(component_name)
        hosted = {component: gpu for component, gpu in homes.items() if gpu}
        for component, gpu in hosted.items():
            if component not in roots or component in sharded or not 0 < gpu < self.world:
                return self._group_refusal(
                    GroupRefusal(f"{component} cannot be homed on GPU {gpu}", code="group_unformed")
                )
        for component_name, home in hosted.items():
            spmd.host_component(
                roots[component_name], name=component_name, home=home, rank=self.rank
            )
        if hosted:
            object.__setattr__(model, "_cozy_placement", spmd.Placement(hosted, self.rank))
        # A stage with no sharded component runs on one GPU of the group (`spmd.place`).
        object.__setattr__(model, "_cozy_group_stages", spmd.Stages(sharded, hosted, roots))
        _model.PLACE[0] = spmd.place
        self.facts["sequence_parallel"] = {
            "degree": self.world,
            "rank": self.rank,
            "components": list(installed),
            "hosted": hosted,
            "followers": list(self.group.pids()) if self.group is not None else [],
        }
        return None

    def _warm_package(self) -> str:
        """Give the package its ONE chance to pay its deferred import cost off the lock.

        A package's `__init__` is deliberately lazy, and that is right for every caller but
        this one: deferred, the cost lands inside the construction, under the device lock,
        on the far side of the vacate. A module-level `warmup()` is where a package says
        what it would rather pay early. It takes no arguments, returns nothing, and MUST
        NOT touch the device -- another tenant owns the card while this runs.
        """
        if self.package_warmed:
            return ""
        self.package_warmed = True
        module = getattr(self.discovered, "module", None)
        warm = getattr(module, "warmup", None)
        if not callable(warm):
            return ""
        try:
            warm()
        except Exception as exc:
            # A WARMUP IS AN OPTIMIZATION AND NEVER A VERDICT. Whatever it failed to do the
            # construction does again for real under the lock and refuses there with the
            # real code; poisoning the generation here would turn a missed saving into a
            # lost placement.
            return f"{type(exc).__name__}: {exc}"[:200]
        return ""

    # ------------------------------------------------------------ the process (proto-061)

    @contextlib.contextmanager
    def _device_work(self) -> Iterator[None]:
        """A Start's or a Load's device work is a request to varena, as a call is
        (`varena.request_boundary`): an allocation with no room waits for memory held outside
        this process, which varena does only inside a request. It opens once the device is up
        (at once when it already is, else from `_initialize_device`) and always closes. Idle
        work never enters it."""
        outer = self._boundary
        begun: list[int] = []

        def begin() -> None:
            if not begun and self.device_kind == "cuda":
                begun.append(self.rank if self.world > 1 else 0)
                varena.request_boundary(begun[0], begin=True)

        self._boundary = begin
        try:
            if self._device_ready:
                begin()
            yield
        finally:
            self._boundary = outer
            for index in begun:
                varena.request_boundary(index, begin=False)

    def start(self, command: Start) -> Reply:
        with self._device_work():
            return self._start(command)

    def _start(self, command: Start) -> Reply:
        """Bring EVERY rank up before any construction: seal, group, torch, package, warmup.

        Rank 0 spawns its followers first and hands them this command, so every rank's
        Torch, runtime and package imports and the package `warmup()` run in parallel; the
        group then forms over the loopback store. Nothing here moves a weight byte. A
        session with GPUs initializes them here, constructed models or not; a session
        without (`accelerator=False`), or whose environment has no Torch, imports none and
        never opens CUDA.
        Idempotent: a started process answers with what it started as.

        `import_only` (a prespawn, before the GPU grant) stops after the imports: no device
        is initialized and `self.torch` stays unset, so the process holds no device memory
        and reads as unstarted. The ordinary start that follows only initializes devices,
        warms the package and forms the group.
        """
        if self.poisoned:
            return {"ok": False, "code": "poisoned_generation", "detail": self.poisoned}
        degree = command.sequence_parallel_degree or 1
        self.host.shared = command.shared
        self.host.gpu_memory_limit = command.gpu_memory_limit
        self.host.display_limit = tuple(command.display_limit)
        # A dev machine (`dev = true` in its config.toml) audits its CUDA graphs' replays.
        graphs.AUDIT = bool(getattr(command, "dev", False))
        if pacing.configure(pace := command.display_pace) and pace is not None:
            print(
                f"[pacing] the GPU drives a display: a call pauses {pace.pause_ms} ms "
                f"after each {pace.work_ms} ms",
                file=sys.stderr,
                flush=True,
            )
        if command.memo is not None:
            stage_memo.ENGINE.configure(command.memo)
        sealed_devices = _SEALED.get("CUDA_VISIBLE_DEVICES", "")
        if command.devices != sealed_devices:
            self.poisoned = "env seal names other devices"
            return {
                "ok": False,
                "code": "env_seal_broken",
                "detail": "this executor is sealed to CUDA_VISIBLE_DEVICES="
                f"{sealed_devices!r} and the start names {command.devices!r}: "
                "an executor serves exactly its lane's devices",
            }
        expected = self.world if self.rank > 0 else max(degree, 1)
        cuda_start = (
            self.device_kind == "cuda" and bool(command.devices) and not command.import_only
        )
        if degree != expected or not self._seal_fits(degree):
            self.poisoned = "sequence-parallel degree mismatch"
            return {
                "ok": False,
                "code": "sequence_parallel_degree_mismatch",
                "detail": f"the start names {degree} GPU(s); this process drives "
                f"{_gpu(self.rank)} of a {self.world}-GPU group sealed to "
                f"{len(_sealed_entries())} device(s) ({sealed_devices!r})",
            }
        if cuda_start and importlib.util.find_spec("torch") is None:
            return {
                "ok": False,
                "code": "torch_absent",
                "detail": "CUDA Runtime startup without Torch has no qualified "
                "device adapter; no GPU work was started",
            }
        if self.started or (command.import_only and self.imported):
            return self._start_reply([], reused=True)
        _restore_seal()
        try:
            interface = package_interface.parse(
                command.package_interface.read_bytes(), str(command.package_interface)
            )
        except (OSError, ValueError, ConformanceError) as exc:
            self.poisoned = "start without a readable package interface"
            return {
                "ok": False,
                "code": "package_prepare_path_invalid",
                "detail": f"the start names no readable PackageInterface: {exc}"[:900],
            }
        # Run 6132: an environment without torch runs on the devices it was given, untouched.
        cpu_group = degree > 1 and self.device_kind != "cuda"
        device = (bool(command.devices) or cpu_group) and importlib.util.find_spec(
            "torch"
        ) is not None
        constructs = device and any(
            not slot.weights for entry in interface.entrypoints for slot in entry.models
        )
        if degree > 1 and not constructs:
            self.poisoned = "sequence-parallel construction unsupported"
            return {
                "ok": False,
                "code": "sequence_parallel_unsupported",
                "detail": "a group runs constructed models",
            }
        # A group's GPUs construct in lockstep at its load: it builds every model there.
        self.on_demand = frozenset(
            slot.path
            for entry in interface.entrypoints
            for slot in entry.models
            if slot.on_demand and degree == 1
        )
        started = time.perf_counter()
        stages: list[tuple[str, float]] = []
        _mark = [started]

        def stage(name: str) -> None:
            now = time.perf_counter()
            stages.append((name, round((now - _mark[0]) * 1000, 1)))
            _mark[0] = now

        imported = self.imported
        warmup_error = ""
        driverless = contextlib.ExitStack()
        try:
            if degree > 1 and self.rank == 0:
                self.world = degree
                kernel_ready.group(0, degree)
                if self.group is None:
                    self.group = RankGroup(
                        degree=degree,
                        backend="nccl" if self.device_kind == "cuda" else "cpu:gloo",
                        python=sys.executable,
                        root=str(self.root),
                        forward=self.channel.send,
                        devices=_sealed_entries(),
                        launch=self._follower,
                        waiting=functools.partial(_waiting, self.channel),
                        stalled=self._formation_stalled,
                        refuse=self._refuse_start,
                    )
                if not self.group.followers:
                    with _phases.phase("starting the group's GPUs"):
                        self.group.spawn()
                        self.group.dial_back(_SEALED)
                # TensorD's lease listeners admit only its tenants: it registers each follower
                # from this frame, before the follower's Start opens its memory, pairing them
                # with GPUs by position (rank 1 first).
                self.channel.send({"event": "progress", "follower_pids": list(self.group.pids())})
                self.group.start(commands.encode(command))
                stage("followers_spawned")
            if device:
                with _phases.phase("importing PyTorch"):
                    import torch

                if command.import_only:
                    driverless.enter_context(zygote.driverless(torch, len(_sealed_entries())))
                if not imported:
                    stage("torch_import")
                if not command.import_only:
                    self.torch = torch
                    try:
                        with _phases.phase("starting the GPU"):
                            refused = self._initialize_device(torch)
                    except RuntimeError as exc:
                        # No room for a context is the device's memory, not its absence: the
                        # worker starts again once a call beside it has given the room.
                        full = fault(exc) is Fault.OOM
                        next_step = "Its memory is full: end what holds it" if full else "Update its driver"
                        refused = {
                            "ok": False,
                            "code": "device_out_of_memory" if full else "accelerator_unavailable",
                            "detail": f"GPU {_SEALED.get('CUDA_VISIBLE_DEVICES')} could not be "
                            f"started: {exc}. {next_step}, or run it --on new"[:900],
                        }
                    if refused is not None:
                        self.poisoned = f"start refused: {refused['code']}"
                        return self._close_after(refused)
                    stage("cuda_init")
                if constructs and not imported:
                    with _phases.phase("importing the Runtime"):
                        for name in _CONSTRUCTION_MODULES:
                            importlib.import_module(name)
                    stage("runtime_imports")
            if self.discovered is None:
                with _phases.phase(f"importing {_package(command.application)}"):
                    self._discover_provisioned(
                        command.application, str(command.package_interface)
                    )
                stage("package_import")
            # A fork's own Start names them again; its import-only parent installed them.
            self.call_interfaces = tuple(command.call_interfaces) or self.call_interfaces
            compiles = (
                self._expect_kernels(isolated=command.import_only)
                if constructs and self.rank == 0 and not imported
                else ""
            )
            if command.import_only:
                if device and accel.initialized(torch, self.device_kind):  # type: ignore[possibly-undefined]  # imported under `if device` above
                    self.poisoned = "the package import initialized a device before its grant"
                    return self._close_after(
                        self._refusal("cuda_initialized_before_runtime", self.poisoned)
                    )
            else:
                with _phases.phase(f"warming {_package(command.application)}"):
                    warmup_error = self._warm_package()
                stage("package_warmup")
            if self.group is not None:
                with _phases.phase("starting the group's GPUs"):
                    replies = self.group.collect("start")
                stage("group_start")
                self.follower_stages = [list(reply.get("stages") or []) for reply in replies]
                for follower, reply in zip(self.group.followers, replies, strict=True):
                    if not reply.get("ok"):
                        raise GroupRefusal(
                            f"{follower.gpu} refused the start: {reply.get('code')}: "
                            f"{reply.get('detail', '')}"[:800],
                            code="group_unformed",
                        )
                if not command.import_only and cpu_group:
                    with _phases.phase("joining the group's GPUs"):
                        self.pg = self.group.form(cast("ModuleType", self.torch), _SEALED)
                        spmd.formed()
                    stage("group_form")
                elif not command.import_only:
                    with _phases.phase("measuring the links between GPUs"):
                        measured = links.measured(
                            links.directory(_SEALED),
                            _sealed_entries()[:degree],
                            functools.partial(_waiting, self.channel),
                        )
                    stage("group_links")
                    self.transport = links.Transport(
                        degree, _gpu_numbers(degree), "nccl", measured.nccl(), measured
                    )
                    exchange = self._group_exchange()
                    with _phases.phase("joining the group's GPUs"):
                        self.pg = self.group.form(
                            cast("ModuleType", self.torch),  # opened above
                            _SEALED,
                            nccl=self.transport.nccl,
                            exchange=exchange,
                            formed=self._formed if exchange else None,
                        )
                        spmd.formed()
                    stage("group_form")
        except GroupRefusal as exc:
            return self._group_refusal(exc)
        except Exception:
            self.poisoned = self.poisoned or "start raised"
            if self.group is not None:
                self.group.close()
            raise
        finally:
            driverless.close()
        self.imported = True
        self.started = not command.import_only
        took_ms = (time.perf_counter() - started) * 1000
        # A prespawned process's record keeps its import legs beside the device start's.
        self.boot = {
            "started_unix_ms": int(time.time() * 1000 - took_ms),
            "ms": round(took_ms, 1),
            "legs_ms": {**cast("dict[str, float]", self.boot.get("legs_ms", {})), **dict(stages)},
        }
        return self._start_reply(stages, warmup_error=warmup_error, compiles=compiles)

    def fork(self, command: Fork) -> Reply:
        """Fork this import-only process into an executor of `command.root` (`fork/1`).

        The child's imports are done; its device start initializes CUDA for the first time
        in its lineage. A process that is not provably single-threaded and driver-free
        refuses, and the machine spawns instead."""
        if self.rank or self.world != 1 or self.group is not None:
            return self._refusal("fork_unsupported", "only a world-one executor forks")
        if self.poisoned:
            return {"ok": False, "code": "poisoned_generation", "detail": self.poisoned}
        if not self.imported or self.started or self.constructions:
            return self._refusal(
                "fork_unready", "an executor forks after its import-only start, before a device"
            )
        moved = [n for n in zygote.LOADED if command.environment.get(n, "") != _SEALED.get(n, "")]
        if moved:
            return self._refusal(
                "fork_environment", f"{moved} were read at this process's imports and differ"
            )
        # Exited children stay zombies until now, so the machine reads their exit status.
        self.forked -= zygote.collect(self.forked)
        zygote.reap()
        reason = zygote.unsafe(sys.modules.get("torch"))
        if reason:
            return self._refusal("fork_unsafe", reason)
        started = time.perf_counter()
        pid = zygote.fork(command.environment, functools.partial(self._forked, command, started))
        self.forked.add(pid)
        return {"ok": True, "pid": pid}

    def _follower(self, module_argv: list[str], rank_fd: int) -> ChildProcess:
        """A follower rank forked from this process when its imports are done and it holds no
        thread or device (`zygote`): it starts with torch, the Runtime and the package already
        imported, which a spawned one pays again (run 6351: 6.6 s of rank 0 waiting on them).
        Otherwise it is spawned."""
        assert self.group is not None
        if not self.imported or zygote.unsafe(sys.modules.get("torch")):
            return self.group._spawn_follower(module_argv, rank_fd)
        rank, world = (int(module_argv[module_argv.index(f) + 1]) for f in ("--rank", "--world"))
        siblings = [follower.channel for follower in self.group.followers]

        def follower() -> int:
            self.channel.sock.close()
            for sibling in siblings:
                sibling.sock.close()
            stdin = os.open(os.devnull, os.O_RDONLY)
            os.dup2(stdin, 0)
            os.close(stdin)
            channel = Channel(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM, fileno=rank_fd))
            child = Executor(
                channel,
                self.root,
                fill_forensics_dir=_SEALED.get(child_env.FILL_FORENSICS_DIR, "").strip(),
                rank=rank,
                world=world,
            )
            child.imported = True
            child.discovered = self.discovered
            child.surface_names = dict(self.surface_names)
            return serve(child, channel)

        pid = zygote.fork(inherited_environment(), follower, group=False)
        gc.unfreeze()  # rank 0 serves on: its own heap is collected as before
        return spawn.Child(pid)

    def _forked(self, command: Fork, started: float) -> int:
        """In the child: an executor on its own seam, keeping this process's imports."""
        self.channel.sock.close()
        for fd, name in ((1, "stdout.log"), (2, "stderr.log")):
            log = os.open(command.root / name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            os.dup2(log, fd)
            os.close(log)
        _capture_seal()
        kernel_cache.configure(kernel_cache.from_sealed(_SEALED))
        channel = connect(str(command.socket))
        child = Executor(
            channel,
            command.root,
            fill_forensics_dir=_SEALED.get(child_env.FILL_FORENSICS_DIR, "").strip(),
        )
        child.imported = True
        child.discovered = self.discovered
        child.surface_names = dict(self.surface_names)
        legs = {
            **cast("dict[str, float]", self.boot.get("legs_ms", {})),  # the boot's legs
            "fork": round((time.perf_counter() - started) * 1000, 1),
        }
        child.boot = {**self.boot, "legs_ms": legs}
        child.since_unix_ms = self.since_unix_ms
        return serve(child, channel)

    def _start_reply(
        self,
        stages: list[tuple[str, float]],
        *,
        reused: bool = False,
        warmup_error: str = "",
        compiles: str = "",
    ) -> Reply:
        total = free = -1
        if self.torch is not None and accel.present(self.torch, self.device_kind):
            memory = accel.allocation(self.torch, self.device_kind, self.host.memory)
            total, free = memory["driver_total_bytes"], memory["driver_free_bytes"]
        return {
            "ok": True,
            "stages": stages,
            "reused": reused,
            "follower_pids": list(self.group.pids()) if self.group is not None else [],
            "follower_stages": self.follower_stages,
            "device_total_bytes": total,
            "device_free_bytes": free,
            "torch": self.torch is not None,
            "warmed": not warmup_error,
            "warmup_error": warmup_error,
            "rss_bytes": _rss(),
            **({"compiles": compiles} if compiles else {}),
            **({"kernels_absent": absent} if (absent := self._kernels_absent()) else {}),
        }

    def _kernels_absent(self) -> str:
        """Why this Runtime serves a CUDA device none of its native kernels (cl-913: the pure wheel, or kernels that
        don't load), which TensorD says on every run; empty with them, or on another device."""
        if self.device_kind != "cuda":
            return ""
        from cozy_runtime._kernels import ABSENT

        return ABSENT

    def serving(self) -> str:
        """The active construction's execution plans applied now (`Plan.report`), by name, or
        "eager": what each step records it ran (`Attribution.step`)."""
        construction = self.constructions.get(self.active, self)
        applied = {
            name
            for member in construction.model_executors or [construction]
            for reports in list(member.plan_reports.values())
            for name, report in list(reports.items())
            if report.get("applied")
        }
        return " ".join([*sorted(applied), stepcache.verdict()]).strip() or "eager"

    def _model_classes(self) -> list[type[Model[object]]]:
        """The classes the package's constructed Model slots declare, wherever they are
        defined (a library's, not only the entry module's)."""
        surfaces = getattr(self.discovered, "surfaces", ())
        slots = [s for surface in surfaces for s in surface.model_bindings if not s.weights]
        return list(dict.fromkeys(slot.model_class for slot in slots))

    def _expect_kernels(self, *, isolated: bool) -> str:
        """Start the package's kernels' compiles for each sealed card's architecture, read
        from the driver's management library: no device context, so they run beside the wait
        for the grant and the weights (h3a-087). Construction takes each build once it is
        ready. `isolated` (an import-only start, which may be forked): they start in a child."""
        sets = sorted(KERNEL_SETS)
        if not sets:
            return ""
        try:
            entries = _sealed_entries()
            if isolated:
                modules = set().union(*(KERNEL_SETS[name].modules for name in sets))
                return zygote.expect_kernels(entries, sorted(modules))
            archs = sorted({accel.device_capability(entry) for entry in entries} - {0})
            from cozy_runtime.internal import triton_kernels as built

            return "; ".join(
                f"{name} sm{arch} {built.expect(KERNEL_SETS[name], arch)}"
                for name in sets
                for arch in archs
            )
        except Exception as exc:  # an optimization, never the start's verdict
            return f"kernel compiles not started: {type(exc).__name__}: {exc}"[:300]

    def _execution_plan(
        self,
        model: Model[object],
        torch: ModuleType,
        load: _Load,
        ready: _Ready,
        reports: dict[str, Mapping[str, object]],
    ) -> str:
        """The model's own execution plan on its filled components, on this GPU: its
        identity, "" when it installs none, and what it reports into `reports`. A raise refuses
        the construction, typed."""
        if type(model).execution_plan is Model.execution_plan:
            return ""
        device = self._rank_device(torch)

        def when_ready(kernels: TritonKernels, install: Callable[[Launch], None]) -> bool:
            built = functools.partial(ready, kernels, device=device)
            here = built() is not None
            self._installs.append(_Install(kernels.name, built, install, reports))
            return here

        try:
            identity = model.execution_plan(
                Plan(
                    device, functools.partial(load, device=device), when_ready, reports.__setitem__
                )
            )
        except Exception as exc:
            code = getattr(exc, "code", "")
            raise _PlanRefusal(
                code if isinstance(code, str) and code else "execution_plan_failed",
                f"{type(model).__name__}.execution_plan: {type(exc).__name__}: {exc}",
            ) from exc
        if not isinstance(identity, str):
            raise _PlanRefusal(
                "execution_plan_failed",
                f"{type(model).__name__}.execution_plan returned {type(identity).__name__}, "
                "not its identity string",
            )
        return identity

    def _close_after(self, reply: Reply) -> Reply:
        """A refusal after followers were commanded leaves them mid-protocol: the process
        is poisoned and its group ends with it."""
        if self.host.group is not None and self.rank == 0:
            self.host.group.close()
        return reply

    def _construction_child(self, construction: str) -> Executor:
        """A new generation object for one construction, carrying the process facts."""
        child = Executor(
            self.channel,
            self.root,
            self.fill_forensics_dir,
            rank=self.rank,
            world=self.world,
            host=self.host,
            construction=construction,
        )
        child.group, child.pg = self.group, self.pg
        child.torch = self.torch
        child.device_kind = self.device_kind
        child._device_ready = self._device_ready
        child.discovered = self.discovered
        child.surface_names = dict(self.surface_names)
        return child

    def _refusal(self, code: str, detail: str) -> Reply:
        return {"ok": False, "code": code, "detail": detail}

    def load(self, command: Load, forwarded: Forwarded) -> Reply:
        """Construct and fill ONE construction under its key; a loaded key answers again.

        TensorD names the key and supplies endpoint options and memory budgets. Runtime
        constructs the model and registers weight regions with its local TensorFS plane;
        the first stage requests their GPU residency. A load refused before
        it touched the process leaves the other constructions serving; one that commanded
        followers or raised poisons the process.
        """
        if self.rank > 0:
            return self._follower_load(command, forwarded)
        if self.poisoned:
            return {"ok": False, "code": "poisoned_generation", "detail": self.poisoned}
        if not self.started:
            return self._refusal("executor_not_started", "load before start")
        key = command.construction
        if not key:
            return self._refusal("construction_key_absent", "a load names its construction")
        if not command.models:
            return self._refusal("model_binding_set_invalid", "a load names its models")
        loaded = self.constructions.get(key)
        if loaded is not None:
            if refused := loaded._bind_parameters(command):
                return refused
            return self._load_reply(key, loaded, reused=True)
        child = self._construction_child(key)
        try:
            reply = child._prepare_first(command, forwarded)
        except Exception:
            self.poisoned = self.poisoned or child.poisoned or "load raised"
            self._close_after({})
            raise
        if not reply.get("ok"):
            if not child.poisoned and not child.commanded:
                # Refused before touching the process: its other constructions keep serving.
                return {**reply, "poisoned": ""}
            self.poisoned = self.poisoned or child.poisoned or f"group: {reply.get('code')}"
            return self._close_after({**reply, "poisoned": self.poisoned})
        self._register(key, child, reply)
        return self._load_reply(key, child, reused=False)

    def _bind_parameters(self, command: Load) -> Reply | None:
        """A reuse binds aliases to the same path-ordered members."""
        members = self.model_executors or [self]
        rows = sorted(command.models, key=lambda row: row.model_binding_path)
        if len(rows) != len(members):
            return self._refusal("model_binding_set_invalid", "a reuse must bind every member")
        paths = [row.model_binding_path for row in rows]
        if len(paths) != len(set(paths)):
            return self._refusal("model_binding_set_invalid", "model paths must be unique")
        claimed = {name: member for member in members for name in member.models}
        pairs = tuple(zip(rows, members, strict=True))
        for row, member in pairs:
            name = row.model_parameter_name
            if name and claimed.setdefault(name, member) is not member:
                return self._refusal(
                    "model_binding_set_invalid", "a reuse aliases different model members"
                )
        # Every row agreed before any alias is published: later refusal is atomic.
        for row, member in pairs:
            model = next(iter(member.models.values()), None)
            name = row.model_parameter_name
            if model is None or not name:
                continue
            member.models.setdefault(name, model)
            self.models.setdefault(name, model)
        return None

    def _register(self, key: str, child: Executor, reply: Reply) -> None:
        child.load_reply = reply
        with self._lookup:
            self.constructions[key] = child
        self.discovered = child.discovered
        self.surface_names = dict(child.surface_names)
        self.torch = child.torch or self.torch
        self._device_ready = child._device_ready or self._device_ready
        self.ready = True

    def _load_reply(self, key: str, child: Executor, *, reused: bool) -> Reply:
        return {
            **child.load_reply,
            "construction": key,
            "reused": reused,
        }

    def _members(self) -> list[Executor]:
        """Every loaded model's generation in this process."""
        return [
            member
            for child in self.constructions.values()
            for member in child.model_executors or [child]
        ]

    def _follower_load(self, command: Load, forwarded: Forwarded) -> Reply:
        """Rank r's half of rank 0's load: one construction, or one model of a many-model
        construction (`model_key`), filled under rank 0's agreed plan and ceiling."""
        if self.poisoned:
            return {"ok": False, "code": "poisoned_generation", "detail": self.poisoned}
        key, model_key = command.construction, forwarded.model_key
        if not key or (model_key is None and key in self.constructions):
            self.poisoned = "GPU divergence"
            return self._refusal("gpu_divergence", f"{_gpu(0)} loaded an unnamed or loaded key")
        if model_key is None:
            child = self._construction_child(key)
            reply = child._prepare_first(command, forwarded)
            if not reply.get("ok"):
                self.poisoned = child.poisoned or f"load refused: {reply.get('code')}"
                return reply
            self._register(key, child, reply)
            return reply
        container = self.constructions.get(key)
        if container is None:
            container = self._construction_child(key)
        if any(member._group_model_key == model_key for member in container.model_executors):
            self.poisoned = "group model identity changed or was prepared twice"
            return self._refusal("gpu_divergence", self.poisoned)
        member = container._construction_child(key)
        member._group_parent = container
        container.model_executors.append(member)
        reply = member._prepare_first(command, forwarded)
        if not reply.get("ok"):
            self.poisoned = member.poisoned or f"load refused: {reply.get('code')}"
            return reply
        container.models.update(member.models)
        container.residency = _CompositeResidency(
            {
                next(iter(item.models)): item.residency
                for item in container.model_executors
                if item.residency is not None
            }
        )
        container.ready = True  # prepared roots can receive their leader's warm calls
        if key not in self.constructions:
            self._register(key, container, reply)
        return reply

    def _prepare_first(self, command: Load, forwarded: Forwarded) -> Reply:
        """Construct and fill one construction (or one model of a many-model one), its model's
        phase while it does (`constructing <parameter>`; a many-model one's are its models')."""
        models = command.models
        one = (
            len(models) == 1
            and bool(models[0].model_class)
            and not (self._group_parent is None and self._deferred(models[0]))
        )
        named = f"constructing {models[0].model_parameter_name}" if one else ""
        # The record has its legs (`on_demand`, `construction`): no row of its own.
        with (
            self._device_work(),
            _phases.phase(named, row=False) if named else contextlib.nullcontext(),
        ):
            return self._prepare(command, forwarded)

    def _prepare(self, command: Load, forwarded: Forwarded) -> Reply:
        if self.poisoned:
            return {
                "ok": False,
                "code": "poisoned_generation",
                "detail": f"this executor is poisoned ({self.poisoned}); a poisoned "
                "generation has no recovery edge to Ready — the worker replaces it",
            }
        sealed_devices = _SEALED.get("CUDA_VISIBLE_DEVICES", "")
        if command.devices != sealed_devices:
            # THE SEAL IS THE DEVICE SELECTION (cr-066). The worker names the lane it
            # sealed this process to; a prepare for any other set of devices is a prepare
            # in the wrong process, refused before Torch can pick a card.
            self.poisoned = "env seal names other devices"
            return {
                "ok": False,
                "code": "env_seal_broken",
                "detail": "this executor is sealed to CUDA_VISIBLE_DEVICES="
                f"{sealed_devices!r} and the prepare names {command.devices!r}: "
                "an executor serves exactly its lane's devices",
            }
        # THE DEGREE (cr-068): the process started at K; every load names the same K, and a
        # mismatch refuses before any weight moves. Degree 1 (or absent) is a plain
        # executor, whatever the seal's width.
        degree = command.sequence_parallel_degree or 1
        if degree != max(self.world, 1) or not self._seal_fits(degree):
            self.poisoned = "sequence-parallel degree mismatch"
            return {
                "ok": False,
                "code": "sequence_parallel_degree_mismatch",
                "detail": f"the load names {degree} GPU(s); this process drives "
                f"{_gpu(self.rank)} of a {self.world}-GPU group sealed to "
                f"{len(_sealed_entries())} device(s) ({sealed_devices!r})",
            }
        if self.rank > 0:
            # THE BROADCAST HARDWARE HALF: the degree and the devices are this rank's own
            # facts already, and a rank 0 that planned for other cards is divergence, not
            # something to fill under.
            hardware = forwarded.group
            if hardware is None or (hardware.degree, hardware.devices) != (
                self.world,
                _sealed_entries(),
            ):
                self.poisoned = "GPU divergence"
                return {
                    "ok": False,
                    "code": "gpu_divergence",
                    "detail": f"{_gpu(self.rank)} is sealed to {list(_sealed_entries())} in a "
                    f"{self.world}-GPU group; {_gpu(0)} broadcast "
                    + (
                        "no hardware plan"
                        if hardware is None
                        else f"{hardware.degree} GPUs over {list(hardware.devices)}"
                    ),
                    "rank": self.rank,
                }
        models = command.models
        if degree > 1 and len(models) == 1 and not models[0].model_class:
            self.poisoned = "sequence-parallel construction unsupported"
            return {
                "ok": False,
                "code": "sequence_parallel_unsupported",
                "detail": "a group requires a model-bearing construction",
            }
        if degree > 1 and (self.group is None if self.rank == 0 else self.pg is None):
            self.poisoned = "group unformed"
            return {
                "ok": False,
                "code": "group_unformed",
                "detail": "a group load needs a started process whose GPUs have joined",
            }
        if len(models) != 1 or (self._group_parent is None and self._deferred(models[0])):
            return self._prepare_many(command, models)
        binding = models[0]
        self._group_model_key = f"{self.construction}#{binding.model_binding_path}"
        started = time.perf_counter()
        # THE SEGMENT LEDGER (cr-102). A `prepare` that reports one total and one fill leg
        # cannot say which of construction, resolution or lease acquisition spent the
        # wall clock, and that ambiguity kept a 20s cost unattributed across three issues.
        stages: list[tuple[str, float]] = []
        _mark = [started]

        def stage(name: str) -> None:
            now = time.perf_counter()
            stages.append((name, round((now - _mark[0]) * 1000, 1)))
            _mark[0] = now

        self._stages = stages
        if not binding.model_class:
            return self._prepare_weightless(binding, started)
        _restore_seal()

        import torch  # the ONE torch import in the runtime, and it is in THIS process

        self.torch = torch
        stage("torch_import")
        # Kernel integration imports may query the CUDA device (for example,
        # Diffusers importing TorchAO's optional Triton kernels). Runtime must
        # establish the selected device before loading those modules.
        with _phases.phase("starting the GPU"):
            refused = self._initialize_device(torch)
        if refused is not None:
            self.poisoned = f"prepare refused: {refused['code']}"
            return refused
        cuda_ms = (time.perf_counter() - started) * 1000
        stage("cuda_init")
        from cozy_runtime.internal.triton_kernels import load as load_kernels
        from cozy_runtime.internal.triton_kernels import ready as kernels_ready
        from cozy_runtime.internal.weights import Backend, Placement

        stage("runtime_imports")
        _restore_seal()
        if self.device_kind == "cuda":
            # Every encoded GEMM's kernels open from here, on threads of their own, before the
            # first construction and beside its weight fill: one first asked mid-request served
            # its whole stage on a fallback while it landed (Klein's on-demand upsampler; H3's
            # nvfp4 layers through step 1 on an RTX 5090, cr-241; on two 5060 Tis, cr-261). Each
            # first ask waits for it; a group's GPUs state theirs in their load's reply. So does
            # counter noise's kernel, which a recorded step's draw needs before its capture, and
            # the fused rows' kernels, which each norm's and rotation's first call proves
            # (`execution.fused`).
            leaves.prime(torch, torch.cuda.current_device())
            philox.prime(torch.cuda.current_device())
            fused_rows.prime(torch.cuda.current_device())
            if self.world > 1:  # a group's int8 wire (`ulysses`)
                from cozy_runtime.internal.parallel import turn

                turn.prime(torch.cuda.current_device())
        if self.world > 1 and self.rank == 0:
            # THE FOLLOWERS RESOLVE BESIDE RANK 0, not after it: the load goes to every rank
            # before this one reads a header, and the plans are compared at the residence
            # agreement, before any rank reserves a destination.
            assert self.group is not None
            try:
                self.group.broadcast(
                    commands.encode(
                        command.replace(construction=self.construction),
                        Forwarded(
                            group=GroupHardware(degree=self.world, devices=_sealed_entries()),
                            model_key=forwarded.model_key,
                        ),
                    )
                )
            except GroupRefusal as exc:
                return self._group_refusal(exc)
            self.commanded = True
            stage("group_broadcast")

        if self.discovered is None:
            with _phases.phase(f"importing {_package(binding.application)}"):
                self._discover_provisioned(binding.application, binding.package_interface)
        stage("package_import")

        # The header ref identifies stored weights and metadata. Runtime opens it through
        # TensorFS in the shared store, then plans reads from its components.
        # The component SET, in the contract's own declared order. A single-component
        # binding is the same code with a one-element set: cr-008b did not add a second
        # path, it widened the one that existed. `snapshots` names ONE snapshot per
        # component, because a TensorFS read plan is complete over its header and a
        # partial read of a whole-pipeline snapshot has no representation (tfs-007).
        names = list(binding.components)
        per_component = dict.fromkeys(names, binding.snapshot)

        # --------------------------------------------------------- PLAN RESOLUTION (#549.1)
        #
        # ONE decision, made once, here, before a destination is reserved — because what a
        # generation reads decides what is resident, and that is a property of the
        # construction rather than of a request.
        #
        # This used to be TWO decisions that could not see each other: a `DeliveryChooser`
        # picking one artifact-wide RUNG, and a `Selector` picking a provider per tensor. A
        # mixed artifact reported the rung and contained the tensors, and the rung was hashed
        # into generation identity while having no execution authority at all. What is
        # resolved here is the whole plan — the exact snapshot map, every tensor's provider,
        # route and validated geometry, the device and runtime identity and the placement —
        # and its digest is what enters identity. The LABEL derives from it.
        #
        # The artifact is surveyed from its HEADER (cr-006 measured the real fp8 UNet's
        # whole per-tensor encoding plan at 400,592 B read, zero tensor bytes), so this
        # costs one header read and no load.
        # Package installation carries no pre-qualified hardware variant. Derive it from
        # the executor's device; a model lane is never a hardware claim. THE DEVICE IS
        # ORDINAL 0 BY CONSTRUCTION (cr-066): the worker sealed this process to exactly its
        # lane's devices, so there is nothing to select here and no index to carry.
        device_index = self.rank if self.world > 1 else 0
        device_facts = measure_device(torch, device_index)
        # The request this executor loads for pins a kernel: its build is imported first.
        if command.attention_pin:
            attention.reserve(command.attention_pin, device_facts)
        stage("measure_device")
        hardware_variant = device_facts.kind if device_facts.kind in ("mps", "cpu") else ""
        if not hardware_variant:
            if device_facts.kind != "cuda" or device_facts.sm <= 0:
                self.poisoned = "modeled accelerator unavailable"
                return {
                    "ok": False,
                    "code": "modeled_accelerator_unavailable",
                    "detail": "this GPU's architecture could not be read, so cozy can't choose its "
                    "kernels: update its driver, or run it --on new",
                }
            hardware_variant = f"sm{device_facts.sm}"
        reference = Variant(
            name=hardware_variant,
            store=binding.store,
            snapshot=binding.snapshot,
            snapshots=dict(per_component),
        )
        vmap = reference.snapshot_map()
        host = self.host
        # One checkpoint per header ref, through the public TensorFS API.
        opened: dict[str, Checkpoint] = {}
        for manifest in {vmap.get(name, reference.snapshot) for name in names}:
            opened[manifest] = host._checkpoint(
                manifest, _connection(command.tensorfs, command.actor, host.bearers), binding.view
            )
        self.opened = list(opened.values())
        checkpoints = {name: opened[vmap.get(name, reference.snapshot)] for name in names}
        # `names` is what the DERIVE constructed (model-code-fit D9), not what the header
        # carries: a constructed component the checkpoint lacks is the fit's own
        # `component_missing`, judged at construction with the §3 text, so the plan is
        # resolved over the rows the header does supply and nothing here refuses first.
        present = [name for name in names if checkpoints[name].has(name)]
        rows = [r for name in present for r in checkpoints[name].rows(name)]
        stage("checkpoint_headers")
        if self.device_kind == "mps":
            # One pool, every weight resident (cr-021): past the GPU's working set never fits.
            # A CPU's weights are host memory, which pages: it is never refused here.
            need, room = sum(r.stored_nbytes for r in rows), accel.unified_ceiling(torch)
            if need > room:
                return self._refusal(
                    MEMORY_EXHAUSTED,
                    f"{binding.model or reference.snapshot} keeps {need / 2**30:.1f} GiB of "
                    f"weights on the GPU, and {device_facts.name} holds {room / 2**30:.1f} GiB: "
                    "run it on a Mac with more memory, or --on new",
                )
        # NVML is queried with the sealed device (#549.9): inside the seal, card zero IS the
        # lane's card, so a multi-GPU pod's plan names the card the fill actually uses.
        runtime_identity = measure_runtime(torch, binding.release)
        # Only the schemes these rows store. Which may serve here is a rule of the card's
        # tensor cores (`selection.admit`, xs-065): no suite runs and nothing is measured.
        stored = {row.encoded.scheme for row in rows}
        providers = {s: c for s, c in launch_providers().items() if s in stored}
        model_cls = next(
            cls for cls in self._model_classes() if cls.__name__ == binding.model_class
        )
        config_checkpoint = next(
            (
                checkpoint
                for checkpoint in checkpoints.values()
                if checkpoint.id == reference.snapshot
            ),
            None,
        ) or host._checkpoint(
            reference.snapshot,
            _connection(command.tensorfs, command.actor, host.bearers),
            binding.view,
        )
        if config_checkpoint not in self.opened:
            self.opened.append(config_checkpoint)
        config_bytes = model_config.construction_config(config_checkpoint.configs())
        config_document = {} if config_bytes is None else canonical.parse_canonical(config_bytes)
        if not isinstance(config_document, dict):
            raise RuntimeError("the CozyTensors construction config is not an object")
        stage("construction_config")
        construction = ConstructionFacts(
            release=binding.release,
            model_class=f"{model_cls.__module__}:{model_cls.__qualname__}",
            components=tuple(names),
            custody=_CUSTODY,
        )
        # CONSENT IS AN INPUT TO RESOLUTION (#549.1). It used to fire at `materialize`, with
        # the plan already chosen and the package already imported; a plan whose route the
        # package cannot consent to is not a candidate, so it is never built.
        consent = str(getattr(model_cls, "__encoded_leaves__", "refuse"))
        try:
            plan = resolve(
                variant=reference,
                rows=rows,
                providers=providers,
                device=device_facts,
                runtime=runtime_identity,
                construction=construction,
                placement="all_resident",
                encoded_leaves=consent,
                dtype_name=dtype_name,
            )
        except PlanRefusal as exc:
            return {
                "ok": False,
                "code": exc.code,
                "detail": str(exc).splitlines()[0][:900],
                "plan": {"walk": msgspec.to_builtins(exc.steps)},
            }
        stage("resolve")
        mine = GroupPlan(
            degree=self.world,
            devices=_sealed_entries(),
            plan_digest=rank_invariant_digest(plan.identity()),
        )

        # The LOAD leg's liveness feed. Integral-MiB positions on the lossy lane, so the
        # worker can report measured progress for a multi-GB load without inventing a timeout.
        # `started` is published at position 0 before the first byte moves, which is what
        # makes a pre-first-unit wedge render at all.
        def position(mib: int) -> None:
            with contextlib.suppress(SeamError):
                self.channel.send(
                    {
                        "event": "progress",
                        "request_id": f"prepare:{names[0]}",
                        "kind": "load",
                        "name": names[0],
                        "value": None,
                        "position": mib,
                    }
                )

        position(0)
        host = self.host
        device = self._rank_device(torch)
        assert host.memory is not None  # opened with the device (`_open_memory`)
        backend = Backend(
            checkpoints,
            rows,
            torch=torch,
            plan=plan,
            memory=host.memory,
            device=device,
            construction=self._group_model_key,
            device_facts=device_facts,
            release=binding.release,
            custody=_CUSTODY,
        )
        stage("backend_ctor")
        artifact = Artifact(
            reference.snapshot,
            tensor_schema_of(rows),
            Config(config_document, "model.config", absent=config_bytes is None),
            assets=config_checkpoint.assets(),
            # CUSTODY is a BINDING fact: canonical refuses a serve-time extra key, local
            # tiers it (§1.1).
            custody=_CUSTODY,
            unnormalized=normalized(config_checkpoint),
        )
        adapter_graphs = [
            (checkpoint.id, checkpoint.asset(component, model_config.ADAPTERS))
            for checkpoint in {c.id: c for c in checkpoints.values()}.values()
            for component, held in checkpoint.ck.components.items()
            if model_config.ADAPTERS in held.assets
        ]
        if adapter_graphs:
            manifest, data = adapter_graphs[0]
            graph = read_adapter_graph(data)
            if any(read_adapter_graph(other) != graph for _, other in adapter_graphs[1:]):
                raise CapabilityError(
                    "one model slot selects different prepared adapter graphs",
                    code="adapter_graph_conflict",
                )
            artifact = bind_adapters(
                artifact,
                model_cls,
                data,
                lambda component, name: checkpoints[component].binding(component)(name),
                prepared_snapshot=manifest,
            )
        seen = Observations()
        registry = ModelRegistry(
            release=binding.release,
            backend=backend,
            substrate=lambda: serving_substrate(hardware_variant, seen),
        )
        try:
            backend.expect(
                {name: tuple(r.key for r in checkpoints[name].rows(name)) for name in present}
            )
            stage("expect")
            model = registry.acquire(binding.model_binding_path, model_cls, artifact)
            stage("construct_and_register")
        except ModelFitRefused as exc:
            # THE FIT VERDICT (model-code-fit §3), verbatim. Nothing was allocated: the
            # process keeps serving its other constructions.
            backend.close()
            return {
                "ok": False,
                "code": exc.code,
                "detail": (
                    f"{binding.package or binding.application} "
                    f"{binding.model_binding_path} does not fit "
                    f"{binding.model or reference.snapshot}: {exc.message}"
                )[:900],
                "fit": exc.fit,
                "state": backend.state,
            }
        except FillRefusal as exc:
            # Refused before a weight byte moved: the weights live in the plane, and nothing
            # of this construction was mapped yet.
            backend.close()
            return {"ok": False, "code": exc.code, "detail": str(exc).splitlines()[0][:900]}
        try:
            # THE MODEL'S OWN EXECUTION PLAN: its fused kernels, glue and hooks.
            reports = self.plan_reports[binding.model_binding_path] = {}
            planned = self._execution_plan(model, torch, load_kernels, kernels_ready, reports)
            self.planned[binding.model_binding_path] = planned
            # Runtime's cuts and block names after the plan: its substitutions stand, and cuts
            # land only on what stays Diffusers (v13: H3's glue refused modules they had wrapped).
            backend.install_execution()
            roots = backend.roots
            stage("execution_plan")
            # EACH SITE'S KERNEL FROM THE GROUP'S FAMILY CELL AT THE MODEL'S ATTENTION LEVEL,
            # PINNED POST-FILL (cr-124), before any warm step (`attention.select`).
            entries = _sealed_entries()
            sms = [accel.device_capability(entry) for entry in entries]
            group_row = (
                arch.common(
                    replace(arch.row(sm), half_accumulate=accel.half_accumulate(entry))
                    for sm, entry in zip(sms, entries, strict=True)
                )
                if self.world > 1 and sms and all(sms)
                else None
            )
            self._reselect = functools.partial(
                attention.select,
                device_facts,
                roots,
                degree=self.world,
                bits=type(model).__attention_bits__,
                row=group_row,
            )
            applied = self._reselect()
            self.device_facts = device_facts
            self.attention_class = arch.klass(group_row or attention.device_row(device_facts))
            self.attention_bits = type(model).__attention_bits__
            stage("attention_pin")
        except (attention.AttentionRefusal, _PlanRefusal) as exc:
            backend.poison(())
            self.poisoned = f"execution plan refused: {exc.code}"
            return {"ok": False, "code": exc.code, "detail": str(exc)[:900]}
        self.backend = backend
        self.registry = registry
        # Keep aliases accepted while an on-demand member was still a proxy (h3a-018).
        named = (binding.model_parameter_name,) if binding.model_parameter_name else ()
        aliases = dict.fromkeys((*named, *self.models))
        self.models = dict.fromkeys(aliases, model)
        # THE COMPONENT-USE CONTRACT'S RUNTIME BODY: from here on a declared scope is a
        # shared `use` of its components, and each block binds its weights while it runs.
        self.residency = Placement(host.memory, backend)
        object.__setattr__(model, "_cozy_residency", self.residency)
        # Its components' calls replay CUDA graphs once recorded (`graphs`), unless uncaptured.
        graphs.install(self.torch, model, {name: m.module for name, m in backend.models.items()})
        stage_memo.install(
            model,
            torch=torch,
            headers={
                name: {
                    "components": {name: checkpoints[name].table(name)},
                    "configs": checkpoints[name].configs(),
                }
                for name in present
            },
            assets={
                "assets": config_checkpoint.asset_digests(),
                "configs": config_checkpoint.configs(),
            },
            plan_rows=({**row.identity(), "component": row.component} for row in plan.tensors),
            adapters=(),
            roots=roots,
            device=device_facts,
            world=self.world,
            sealed=_SEALED,
            plan=planned or None,
        )
        record = registry.generations()[0].record
        self.plan = plan
        self.refused_leaves = plan.refused_leaves()
        for group in self.refused_leaves:
            print(
                f"[executor] {group.component}: {group.tensors} {group.lane} tensor(s) serve "
                f"decoded, leaf {group.leaf} refused on {device_facts.predicate}: {group.reason}",
                file=sys.stderr,
                flush=True,
            )
        self.attention = applied
        constructed_preimage = canonical.write(
            {
                "plan_digest": plan.digest(),
                "execution_plan": planned,
            }
        )
        self.constructed_model_digest = (
            "sha256:"
            + hashlib.sha256(
                b"cozy.runtime.constructed-generation\0" + constructed_preimage
            ).hexdigest()
        )
        if self.group is not None:
            kernel_ready.settle()
            # THE FOLLOWERS BUILT THE SAME PLAN, or the group is not a group.
            try:
                replies = self.group.collect("load")
            except GroupRefusal as exc:
                return self._group_refusal(exc)
            for follower, reply in zip(self.group.followers, replies, strict=True):
                kernel_ready.report(follower.rank, reply.get("kernels") or {})
                if not reply.get("ok"):
                    code = str(reply.get("code") or "group_unformed")
                    return self._group_refusal(
                        GroupRefusal(
                            f"{follower.gpu} refused the prepare: {code}: "
                            f"{reply.get('detail', '')}"[:800],
                            code=code if code in _GROUP_CODES else "group_unformed",
                        )
                    )
                theirs = dict(reply.get("facts") or {})
                try:  # THE FOLLOWERS RESOLVED THE SAME PLAN (cr-068)
                    GroupPlan.read(theirs.get("group_plan") or {}).assert_agrees(
                        mine, rank=follower.rank
                    )
                except (GpuDivergence, msgspec.ValidationError) as exc:
                    return self._group_refusal(
                        exc
                        if isinstance(exc, GpuDivergence)
                        else GpuDivergence(follower.gpu, "group_plan", str(exc))
                    )
                if theirs.get("filled_bytes") != record.filled_bytes:
                    return self._group_refusal(
                        GpuDivergence(
                            follower.gpu,
                            "filled_bytes",
                            f"{_gpu(0)} built {record.filled_bytes!r}, {follower.gpu} built "
                            f"{theirs.get('filled_bytes')!r}",
                        )
                    )
            refused = self._agree_attention()
            if refused is not None:
                return refused
        self.facts = {}
        refused = self._install_group(torch, model, binding.homes)
        if refused is None and self.rank == 0:
            # The execution plan's kernels already built for every GPU install now, before
            # the first request, on every GPU (`_install_ready_kernels`).
            refused = self._install_ready_kernels()
        if refused is not None:
            return refused
        stage("install")
        applied = self.attention  # the group may have selected again (`_agree_attention`)
        if attention.sparse_names(applied.totals()):
            frozen = attention._baked_in(dict(backend.roots))
            if frozen:
                backend.poison(())
                self.poisoned = "attention refused: attention_kernel_frozen"
                return {
                    "ok": False,
                    "code": "attention_kernel_frozen",
                    "detail": f"Sol requires eager execution: {frozen}",
                }
        self.attention_defaults = attention.snapshot(dict(backend.roots))
        group_facts = dict(self.facts)
        memory = accel.allocation(torch, self.device_kind, self.host.memory)
        self.ready = True
        self.facts = {
            **group_facts,
            "cuda_init_ms": round(cuda_ms, 2),
            "prepare_ms": round((time.perf_counter() - started) * 1000, 2),
            "prepared_unix_ms": int(time.time() * 1000),
            # THE SEGMENT LEDGER (cr-102), in execution order.
            "stages": list(stages)
            + [(f"construct.{name}", ms) for name, ms in record.stage_ms]
            + [(f"register.{name}", ms) for name, ms in backend.legs],
            "substrate_census": list(record.weightless),
            "execution_plan": planned,
            "filled": record.filled,
            "filled_bytes": record.filled_bytes,
            **({"group_plan": mine.document()} if self.rank else {}),
            "device_free_bytes": memory["driver_free_bytes"],
            "device_total_bytes": memory["driver_total_bytes"],
            "allocator_bytes": memory["allocated_bytes"],
            "reserved_bytes": memory["reserved_bytes"],
            "rss_bytes": _rss(),
            "gpu_name": accel.device_identity(torch, self.device_kind)["name"],
            "device_driver": device_facts.driver,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda or "",
            # THE CONFESSION (§1.1): the extras this bind dropped ride the bind result.
            "custody": _CUSTODY,
            "declared_scopes": {
                method: list(names) for method, names in sorted(component_use(model_cls).items())
            },
            "ignored_extra_keys": list(record.ignored_extras),
            "ignored_extra_warnings": list(record.ignored_warnings),
            # built components the binding does not select: left on meta
            "skipped_components": list(record.skipped),
            "fit": record.fit,
            "plan": plan.seam_document(),
            "delivery": plan.wire_document(),
            "attention": applied.document() if applied is not None else None,
        }
        return {
            "ok": True,
            "ready": True,
            "constructed_model_digest": self.constructed_model_digest,
            "entrypoints": sorted(self.surface_names),
            "facts": self.facts,
        }

    def _deferred(self, binding: Binding) -> bool:
        """Whether this model is built on first use (`on_demand=`)."""
        return self.world == 1 and binding.model_binding_path in self.host.on_demand

    def _prepare_many(self, command: Load, rows: list[Binding]) -> Reply:
        """Prepare one complete bounded multi-model callable in this device process; an
        on-demand model is built when the function first reads it (`_build_on_demand`)."""
        if not 1 <= len(rows) <= 16:
            return {
                "ok": False,
                "code": "model_binding_set_invalid",
                "detail": "models must be an array of 1 through 16 binding rows with budgets",
            }
        # The machine sends a function's slots in its declaration order; one order is ours.
        rows = sorted(rows, key=lambda row: row.model_binding_path)
        paths = [row.model_binding_path for row in rows]
        parameters = [row.model_parameter_name for row in rows]
        if (
            not all(paths)
            or len(paths) != len(set(paths))
            or not all(parameters)
            or len(parameters) != len(set(parameters))
        ):
            return {
                "ok": False,
                "code": "model_binding_set_invalid",
                "detail": "model paths and parameters must be named and unique",
            }

        children: list[tuple[str, Executor, Reply]] = []
        for binding in rows:
            parameter = binding.model_parameter_name
            child = self._construction_child(self.construction)
            child._group_parent = self
            # The command with one model in place of its set: everything the machine said
            # about the load holds for each model.
            load = command.replace(
                construction=self.construction,
                models=[binding],
                sequence_parallel_degree=max(self.world, 1),
            )
            if self._deferred(binding):
                # Built inside the attempt that reads it.
                build = functools.partial(self._build_on_demand, child, load)
                child.models = {
                    parameter: _OnDemand(build, functools.partial(self._needing, load))
                }
                children.append((parameter, child, {}))
                continue
            # A group's followers are told which model of the set this is.
            model_key = f"{self.construction}#{binding.model_binding_path}"
            reply = child._prepare_first(
                load, Forwarded(model_key=model_key if self.world > 1 else None)
            )
            if not reply.get("ok"):
                self.poisoned = child.poisoned or (
                    f"model {parameter} refused: {reply.get('code', 'unknown')}"
                )
                return {**reply, "model_parameter": parameter}
            self._device_ready = child._device_ready
            self.discovered = child.discovered
            self.surface_names = dict(child.surface_names)
            children.append((parameter, child, reply))

        if self.world > 1 and not any(
            name[0].startswith(self.construction + "#") for name in self.host.group_sharded
        ):
            return self._group_refusal(GroupRefusal("the model set contains no sharded component"))
        built = [(parameter, child, reply) for parameter, child, reply in children if reply]
        if self.discovered is None:
            self._discover_provisioned(rows[0].application, rows[0].package_interface)
        self.model_executors = [child for _, child, _ in children]
        self.torch = built[-1][1].torch if built else self.torch
        self.models = {}
        for parameter, child, _ in children:
            if parameter not in child.models or set(child.models) & set(self.models):
                self.poisoned = "model binding parameter mismatch"
                return {
                    "ok": False,
                    "code": "model_binding_set_invalid",
                    "detail": f"prepared model object did not bind parameter {parameter!r}",
                }
            self.models.update(child.models)
        residencies = {
            parameter: child.residency
            for parameter, child, _ in children
            if child.residency is not None
        }
        self.residency = _CompositeResidency(residencies)

        constructed = [
            {"parameter": parameter, "digest": str(reply["constructed_model_digest"])}
            for parameter, _, reply in built
        ]
        self.constructed_model_digest = (
            "sha256:"
            + hashlib.sha256(
                b"cozy.runtime.constructed-generation-set\0" + canonical.write(constructed)
            ).hexdigest()
        )

        facts_rows = [
            (parameter, cast("_PrepareFacts", reply["facts"]))  # each child's prepare reply
            for parameter, _, reply in built
        ]
        last: _PrepareFacts = facts_rows[-1][1] if facts_rows else {}
        scopes = {
            f"{parameter}.{method}": [f"{parameter}/{component}" for component in components]
            for parameter, facts in facts_rows
            for method, components in (facts.get("declared_scopes") or {}).items()
        }
        layouts = {
            f"{parameter}/{component}": layout
            for parameter, facts in facts_rows
            for component, layout in (facts.get("layouts") or {}).items()
        }
        # WHAT EACH MODEL PINNED, MERGED (cr-124). A group prepare has one boot note, so a
        # per-model `attention` fact would simply be dropped and the placement would report
        # no kernel at all — the one fact the boot line exists to carry.
        attention_fact = attention.merge(
            {parameter: facts.get("attention") or {} for parameter, facts in facts_rows}
        )
        routes: dict[str, int] = {}
        kernels: dict[str, int] = {}
        deliveries = {parameter: facts.get("delivery") or {} for parameter, facts in facts_rows}
        for delivery in deliveries.values():
            for name, count in (delivery.get("routes") or {}).items():
                routes[str(name)] = routes.get(str(name), 0) + int(count)
            for name, count in (delivery.get("kernels") or {}).items():
                kernels[str(name)] = kernels.get(str(name), 0) + int(count)
        materializations = {row.get("materialization", "") for row in deliveries.values()}
        summary = {
            "variant": ", ".join(
                f"{parameter}={row.get('variant', '')}" for parameter, row in deliveries.items()
            ),
            "label": ", ".join(
                f"{parameter}: {row.get('label', '')}" for parameter, row in deliveries.items()
            ),
            # This is a summary over independently resolved models, never a new rung.
            "models": deliveries,
            "delivery": "float" if routes.get("decoded_float") else "native",
            "materialization": (
                "staged_decode"
                if "staged_decode" in materializations
                else "aot_decode"
                if "aot_decode" in materializations
                else ""
            ),
            "routes": routes,
            "kernels": kernels,
        }
        self.facts = {
            "cuda_init_ms": sum(float(facts.get("cuda_init_ms", 0)) for _, facts in facts_rows),
            "prepare_ms": sum(float(facts.get("prepare_ms", 0)) for _, facts in facts_rows),
            "prepared_unix_ms": int(time.time() * 1000),
            # THE SEGMENT LEDGER AND THE SUBSTRATE CENSUS, FOR A MANY-MODEL PREPARE TOO
            # (cr-130). cr-102 added both to `_prepare_first` and nowhere else, so a
            # placement with two or more models reported one summed `prepare_ms` and no
            # legs at all -- exactly the unattributable total cr-102 exists to end, kept
            # alive on the path where it is hardest to reason about because there are now
            # several constructions inside the one number. The legs carry their model's
            # parameter name, because "which model spent it" is the first question.
            "stages": [
                (f"{parameter}.{name}", ms)
                for parameter, facts in facts_rows
                for name, ms in (facts.get("stages") or ())
            ],
            # Summed elementwise: (parameters on meta, parameters on a real device, the
            # bytes those real ones hold). One model allocating its weights on the host is
            # the alarm whether or not its siblings behaved.
            "substrate_census": [
                sum(int((facts.get("substrate_census") or (0, 0, 0))[i]) for _, facts in facts_rows)
                for i in range(3)
            ],
            "filled": sum(int(facts.get("filled", 0)) for _, facts in facts_rows),
            "filled_bytes": sum(int(facts.get("filled_bytes", 0)) for _, facts in facts_rows),
            "device_free_bytes": int(last.get("device_free_bytes", -1)),
            "device_total_bytes": int(last.get("device_total_bytes", -1)),
            "allocator_bytes": int(last.get("allocator_bytes", -1)),
            "reserved_bytes": int(last.get("reserved_bytes", -1)),
            "layouts": layouts,
            "declared_scopes": scopes,
            "rss_bytes": max(
                (int(facts.get("rss_bytes", 0)) for _, facts in facts_rows), default=0
            ),
            "attention": attention_fact,
            "gpu_name": str(last.get("gpu_name", "")),
            "torch_version": str(last.get("torch_version", "")),
            "cuda_version": str(last.get("cuda_version", "")),
            "custody": "joint",
            "delivery": summary,
            "models": {parameter: facts for parameter, facts in facts_rows},
        }
        self.ready = True
        return {
            "ok": True,
            "ready": True,
            "constructed_model_digest": self.constructed_model_digest,
            "entrypoints": sorted(self.surface_names),
            "facts": self.facts,
        }

    def _build_on_demand(self, member: Executor, load: Load) -> Model[object] | _OnDemand:
        """An on-demand model's first read: the load its construction deferred, run in the
        attempt that reads it; a pass that never uses it builds none of it."""
        parameter = load.models[0].model_parameter_name
        self._needing(load)
        try:
            reply = member._prepare_first(load, Forwarded())
        except Exception:
            self.poisoned = self.poisoned or member.poisoned or f"model {parameter} raised"
            raise
        if not reply.get("ok"):
            self.poisoned = self.poisoned or member.poisoned
            detail = f"model {parameter} refused: {reply.get('detail', '')}"
            raise RuntimeFailure(detail[:900], code=str(reply.get("code") or "runtime_failure"))
        member.load_reply = reply
        context = CURRENT.get()
        request_id = context.request_id if context is not None else ""
        self.built_on_demand.setdefault(request_id, {})[parameter] = member.facts
        self.torch = self.torch or member.torch
        if member.residency is not None:
            # An on-demand member's parent serves the many-model composite (`_load_group`).
            cast("_CompositeResidency", self.residency).rows[parameter] = member.residency
        return member.models[parameter]

    def _needing(self, load: Load, request_id: str | None = None) -> None:
        """`load`'s models from TensorD, which fetches what of them isn't on disk before every other download and answers once
        it has (cl-966): the build then reads them from disk. A machine before it answers unavailable, and the build fetches
        them itself as before. For call `request_id`, else the one running here."""
        context = CURRENT.get()
        request_id = request_id or (context.request_id if context is not None else None)
        if request_id is None:
            return
        for binding in load.models:
            self._ask(ModelNeed(manifest=binding.snapshot, components=list(binding.components)), request_id)

    def _need_now(self, request_id: str, parameter: str) -> None:
        """`ctx.need`: a model this call builds at its first read, asked of TensorD now on a thread of its own, so what of
        it isn't on disk comes first in every download while the call goes on (cl-1103)."""
        model = self.models.get(parameter)
        if isinstance(model, _OnDemand):
            threading.Thread(
                target=model._cozy_need, args=(request_id,), name="model-need", daemon=True
            ).start()

    def _discover_provisioned(self, application: str, path: str) -> None:
        """Import the installed release and bind its PackageInterface (at `path`). No elapsed-time
        limit: the worker or machine ends an import only on its measured lack of progress, and a
        slow first import on a busy host is still an import."""
        if not application or not path:
            raise RuntimeError("executor requires the canonical installed release identity")
        # An import-only zygote seals too: its forks inherit the seal and never import again.
        if (torch := sys.modules.get("torch")) is not None:
            contract.seal(torch, application)
        recipes = package_interface.parse(Path(path).read_bytes(), path).recipes
        discovered = discover_installed(application, recipes=recipes)
        if torch is not None and (moved := contract.restore_flags(torch)):
            # A library's import moved them (a package's own write is refused at describe).
            print(
                f"[executor] put back numerics flags moved while importing "
                f"{application}: {', '.join(moved)}",
                file=sys.stderr,
                flush=True,
            )
        self.discovered = discovered
        self.surface_names = {surface.name: surface for surface in discovered.surfaces}

    def _prepare_weightless(self, binding: Binding, started: float) -> Reply:
        """A binding that declares NO MODEL: discover the release, be ready, import nothing.

        The whole cold path below is a fill, and there is nothing to fill. Returning here is
        what makes a weightless package servable at all — and it is the ONLY thing a
        cardless runner can ever pass, because everything past this line imports torch
        (cl-013). There is no construction, so there is no construction identity: the
        digests are empty and say so rather than naming a build that never happened.
        """
        if self.discovered is None:
            self._discover_provisioned(binding.application, binding.package_interface)
        self.ready = True
        self.facts = {
            "cuda_init_ms": 0.0,
            "prepare_ms": round((time.perf_counter() - started) * 1000, 2),
            "fill_ms": 0.0,
            "filled": 0,
            "filled_bytes": 0,
            "device_free_bytes": -1,
            "device_total_bytes": -1,
            "allocator_bytes": -1,
            "reserved_bytes": -1,
            "resident": {},
            "parked": [],
            "declared_scopes": {},
            "rss_bytes": _rss(),
            "weightless": True,
            "custody": _CUSTODY,
            "ignored_extra_keys": [],
        }
        return {
            "ok": True,
            "ready": True,
            "weightless": True,
            "constructed_model_digest": "",
            "entrypoints": sorted(self.surface_names),
            "facts": self.facts,
        }

    # ------------------------------------------------------------------ invoke

    def _target(
        self, command: PrepareRequest | Invoke, *, attempt: bool
    ) -> Executor | Reply:
        """The construction a request or attempt runs on: the one it names. An attempt's is the
        active one from then on (`serving`); nothing moves."""
        key = command.construction
        child = self.constructions.get(key)
        if child is None:
            return {
                "ok": False,
                "code": "construction_not_loaded" if self.constructions else "executor_not_ready",
                "detail": f"no loaded construction {key!r} in this executor",
            }
        if attempt:
            self.active = key
        return child

    def _discard(self, request_id: str) -> None:
        """A request cancelled before its invoke (waiting for admission): what its prepare
        retained goes, so the executor returns to the pool holding nothing of it."""
        for construction in (self, *self.constructions.values()):
            with construction._prepared_lock:
                construction.prepared.pop(request_id, None)
                construction.awaiting.discard(request_id)
        IDLE_WAITED.pop(request_id, None)
        IDLE_STAGE.pop(request_id, None)
        if self.order is not None:
            self.order.wake()  # an idle period may open now (`awaiting_invoke`)

    def _release_programs(self, constructions: Iterable[Executor] | None = None) -> None:
        """Every slot's decoders, graphs and holds go: what pins weight pages besides a call."""
        for child in self.constructions.values() if constructions is None else constructions:
            for member in [m for m in child.model_executors or [child] if m.backend is not None]:
                if member.residency is not None:
                    member.residency.release()
                for model in cast("Backend", member.backend).models.values():  # filtered above
                    for _, release in graphs.DECODERS:
                        release(model.module)
                    # cast: a backend exists only once torch opened
                    graphs.retire(cast("ModuleType", self.torch), model.module)

    def awaiting_invoke(self) -> bool:
        """A prepared request waits for its invoke, which comes next (TensorD's lookahead or its
        dispatch): no idle period opens before it, so its first call never waits for idle work
        to reach a boundary. Each goes with its invoke, its cancel (`_discard`), the trim
        (`PREPARED_HELD`) or this executor, never with a clock."""
        for construction in (self, *self.constructions.values()):
            with construction._prepared_lock:
                if construction.awaiting:
                    return True
        return False

    def release_constructions(self, keys: list[str]) -> None:
        """TensorD's `release`, on the seam's reading thread: each named construction no call
        uses (one prepared on it, or running from its lookup on: `_using`) and no load is building
        (`_loads`) leaves `constructions` now, before any later frame is queued, so a `load` of it
        after builds it anew. What they hold goes on a thread of their own (`_unload`), ordered as
        a call is (`_Order`): beside the calls running, before any later load or map (which never
        meets the one torn down), with idle work waiting for it. A call reads only its own
        construction's models (`Backend._owner` refuses another's), so a release takes nothing a
        loaded construction reads."""
        if self.world > 1:
            print(
                f"[executor] release of {', '.join(keys)} ignored: a GPU group keeps its "
                "constructions",
                file=sys.stderr,
                flush=True,
            )
            return
        with self._lookup:
            loaded = self.constructions
            free: dict[str, Executor] = {}
            for key in dict.fromkeys(keys):
                child = loaded.get(key)
                why = (
                    "a load of it is running"
                    if key in self.loading
                    else "not loaded"
                    if child is None
                    else child._in_use()
                )
                if why or child is None:
                    print(f"[executor] construction {key} kept: {why}", file=sys.stderr, flush=True)
                    continue
                free[key] = child
            if not free:
                return
            # A new map: calls iterating the old one beside this are undisturbed.
            self.constructions = {k: c for k, c in loaded.items() if k not in free}
        gone = list(free.values())
        order = self.order
        turn: contextlib.AbstractContextManager[None] = (
            order.turn(order.ticket(False, "release"))
            if order is not None
            else contextlib.nullcontext()
        )
        threading.Thread(
            target=contextvars.Context().run,
            args=(self._unloading, gone, turn),
            name="release",
            daemon=True,
        ).start()

    def _in_use(self) -> str:
        """Why a release keeps this construction: calls on it, running or prepared."""
        with self._prepared_lock:
            prepared = len(self.awaiting)
        if self.calls or prepared:
            return f"{self.calls} call(s) running on it, {prepared} prepared"
        return ""

    def _unloading(
        self, gone: list[Executor], turn: contextlib.AbstractContextManager[None]
    ) -> None:
        """The released constructions' teardown, in its turn. On a GPU its stream drains first,
        as a map to RAM does."""
        with turn, self._execution_context():
            if self.torch is not None:
                accel.drain(self.torch, self.device_kind)
            while gone:
                gone.pop(0)._unload()
            gc.collect()  # what package code kept of them, in cycles

    def _unload(self) -> None:
        """This released construction's models leave the memory (their regions, host pages and
        graphs) and the checkpoints it opened close: nothing of it holds a model in the store or
        a chunk file open any more."""
        members = self.model_executors or [self]
        held = sum(sum(m.backend.sizes().values()) for m in members if m.backend is not None)
        closed, failed = 0, False
        for member in members:
            try:
                if member.residency is not None:
                    member.residency.release()
                if member.backend is not None:
                    member.backend.close()
            except Exception:
                traceback.print_exc()
                failed = True  # a model still in use: its checkpoints stay open
            else:
                for checkpoint in member.opened:
                    checkpoint.ck.close()
                closed += len(member.opened)
        print(
            f"[executor] released construction {self.construction}: {held / 2**30:.2f} GiB of "
            f"weights, {closed} checkpoint(s) closed"
            + (" (its teardown failed, above)" if failed else ""),
            file=sys.stderr,
            flush=True,
        )

    @contextlib.contextmanager
    def _loads(self, key: str) -> Iterator[None]:
        """A load of `key` runs: a release keeps it (`release_constructions`)."""
        with self._lookup:
            self.loading.add(key)
        try:
            yield
        finally:
            with self._lookup:
                self.loading.discard(key)

    @contextlib.contextmanager
    def _using(
        self, command: PrepareRequest | Invoke, *, attempt: bool
    ) -> Iterator[Executor | Reply]:
        """`_target`, which no release takes while this request or attempt runs on it."""
        with self._lookup:
            target = self._target(command, attempt=attempt)
            if not isinstance(target, dict):
                target.calls += 1
        try:
            yield target
        finally:
            if not isinstance(target, dict):
                with self._lookup:
                    target.calls -= 1

    def serve_request(self, command: PrepareRequest) -> Reply:
        with self._using(command, attempt=False) as target:
            if isinstance(target, dict):
                return target
            return target.prepare_request(command)

    def serve_invoke(self, command: Invoke) -> Reply:
        with self._using(command, attempt=True) as target:
            for construction in (self, *self.constructions.values()):  # its invoke came
                with construction._prepared_lock:
                    construction.awaiting.discard(command.request_id)
            if isinstance(target, dict):
                return target
            return self._attempt(target, command)

    def _attempt(self, target: Executor, command: Invoke) -> Reply:
        requested = _attention_pin(command.attention_kernel, command.bits)
        alone = self.world > 1 or bool(requested and target._attention_reaches(requested))
        with self.in_flight.attempt(alone, command.request_id) as slot, request_path.serving():
            # Admitted only now: an attempt before it may have poisoned the generation. Its
            # record is taken once nothing can refuse it, so a refused call may come again.
            refused = target._unadmitted(command) or self._grant(target, first=slot.first)
            if not alone:
                self.in_flight.ready()
            if refused is not None:
                return refused
            with target._prepared_lock:
                prepared = target.prepared.pop(command.request_id, None)
            if prepared is None:  # trimmed by a prepare meanwhile
                return target._unadmitted(command) or {}
            # Dev-only (`cozy run --attention-capture`).
            capture = command.attention_capture
            sites: Sequence[tuple[str, str, object, int]] = ()
            if capture:
                try:
                    attention_capture.parse(capture)
                except ValueError as exc:
                    return {"ok": False, "code": "attention_capture_invalid", "detail": str(exc)}
                sites = [
                    (c, path, m, attention.level(member.attention_bits, c, path))
                    for member in target.model_executors or [target]
                    if member.backend is not None
                    for c, path, m, _ in attention._attention_records(member._attention_roots())
                ]
            with attention_capture.capturing(capture, command.request_id, sites):
                reply = target.invoke(command, prepared, slot)
        self.attempts += 1
        self.poisoned = self.poisoned or target.poisoned
        reply["poisoned"] = self.poisoned
        return reply

    def _grant(self, target: Executor, *, first: bool) -> Frame | None:
        """The kernels that became ready, installed while no call is in a scope (a group none
        of whose GPUs may serve otherwise refuses); the first attempt in also opens the
        residency's attempt."""
        turn = object()
        target._granted = kernel_ready.boundary()
        with SCOPES.held(turn):
            target._upgrade_attention(turn)
            refused = target._install_ready_kernels()
            if refused is not None:
                return {**refused, "poisoned": target.poisoned}
            if first and target.residency is not None:
                target.residency.open_attempt()
        return None

    def prepare_request(self, command: PrepareRequest) -> Reply:
        """Resolve ONE request through the kernel's pre-admission half, and retain it.

        The worker calls this BEFORE it prices a plan, so the normalized features and
        the preflight digests it journals into the AttemptPlan are the exact ones the
        handler then runs on. The resolved payload is an author-typed object and cannot
        cross the seam, so it stays here under the request id and only its digests travel;
        `invoke` runs the record this produced and never resolves a second time.

        No device is touched and no handler is entered, so a refusal here leaves a Ready
        executor exactly as it found it — it is a PRE-ENTRY refusal in the strongest sense,
        arriving before the attempt is even accepted.
        """
        canceled = {
            "ok": False,
            "code": "cancelled",
            "terminal": "canceled",
            "origin": "request",
            "detail": "request preparation was canceled before entry",
        }
        if self.host.mux.cancelled(command.request_id):
            return canceled
        if not self.ready:
            return {
                "ok": False,
                "code": "executor_not_ready",
                "detail": "a request prepared against a non-Ready executor",
            }
        if self.poisoned:
            return {"ok": False, "code": "poisoned_generation", "detail": self.poisoned}
        if (why := varena.poisoned()) is not None:
            _retire(f"native fault before entry: {why}")
        if self.surface_names.get(command.entrypoint) is None:
            return {
                "ok": False,
                "code": "unknown_entrypoint",
                "detail": f"{command.entrypoint!r} is not an entrypoint of this release",
            }
        # Started: `start` discovered the release before any invoke.
        registration = cast("Discovered", self.discovered).app.get(command.entrypoint)
        pin = _attention_pin(command.attention_kernel, command.bits)
        waits = Attribution()
        if pin and self._attention_reaches(pin):
            held = kernel_compile.held.set(
                functools.partial(_held, self.host.mux, command.request_id, waits)
            )
            try:
                self._attention_plan(pin)
            except attention.AttentionRefusal as exc:
                return {
                    "ok": False,
                    "code": exc.code,
                    "detail": str(exc)[:900],
                    "origin": "request",
                }
            except kernel_compile.Canceled as exc:
                return {
                    "ok": False,
                    "code": "cancelled",
                    "terminal": "canceled",
                    "detail": str(exc),
                    "origin": "request",
                }
            finally:
                kernel_compile.held.reset(held)
        try:
            prepared = prepare(
                registration,
                command.payload,  # type: ignore[arg-type]  # an invoke's payload is a JSON object
                input_metadata={
                    path: InputMetadata(
                        file.input_id, file.media_type, file.digest, file.length, file.order
                    )
                    for path, file in command.input_metadata.items()
                },
            )
        except Exception as exc:
            outcome = classify(exc)
            return {
                "ok": False,
                "code": outcome.code,
                "detail": ends(outcome.message, 1024),
                "terminal": outcome.terminal,
                "origin": outcome.origin,
                "fields": list(outcome.fields),
            }
        with self._prepared_lock:
            # Mux records the cancel before calling _discard under this same lock. A
            # cancel before this check refuses publication; one after it removes the row.
            if self.host.mux.cancelled(command.request_id):
                return canceled
            if not self.ready or self.poisoned:
                # mypy keeps the earlier check's narrowing; another thread may have changed it.
                return {  # type: ignore[unreachable]
                    "ok": False,
                    "code": "poisoned_generation" if self.poisoned else "executor_not_ready",
                    "detail": self.poisoned or "executor stopped during request preparation",
                }
            self.prepared[command.request_id] = replace(
                prepared,
                stages=waits.stages,
                asked=command if self.world > 1 else None,
                work=code_path(command.entrypoint, command.payload),
            )
            self.awaiting.add(command.request_id)
            # A prepared request never dispatched must not survive for the generation.
            for stale in list(self.prepared)[: -PREPARED_HELD or None]:
                self.prepared.pop(stale, None)
                self.awaiting.discard(stale)
        return {
            "ok": True,
            "features": dict(prepared.features.values),
            "adjustments": [adjustment_row(row) for row in prepared.overlay.rows],
            **prepared.digests(),
        }

    def _unadmitted(self, command: Invoke) -> Frame | None:
        """Why this construction cannot run `command` now; None when it can."""
        if not self.ready:
            return {
                "ok": False,
                "code": "executor_not_ready",
                "detail": "an online attempt against a non-Ready executor: the directive "
                "prepares the executor first — serving never accepts-then-cold-loads",
            }
        if self.poisoned:
            return {"ok": False, "code": "poisoned_generation", "detail": self.poisoned}
        if (why := varena.poisoned()) is not None:
            _retire(f"native fault before entry: {why}")
        if self.surface_names.get(command.entrypoint) is None:
            return {
                "ok": False,
                "code": "unknown_entrypoint",
                "detail": f"{command.entrypoint!r} is not an entrypoint of this release",
            }
        with self._prepared_lock:
            missing = command.request_id not in self.prepared
        if missing:
            return {
                "ok": False,
                "code": "prepared_request_absent",
                "detail": f"nothing was prepared for {command.request_id!r}: an attempt "
                "runs the record its plan was priced against, and this executor holds none "
                "(a fresh epoch holds nothing at all)",
            }
        return None

    def invoke(self, command: Invoke, prepared: PreparedRequest, slot: _Slot) -> Reply:
        """ONE attempt through the author kernel, with the §3.4 freeze point held."""
        surface = self.surface_names[command.entrypoint]
        requested = _attention_pin(command.attention_kernel, command.bits)
        # A pin is the run's: a call holding no site in its scope runs its own selection,
        # and the worker reports a run none of whose calls applied it. A pinned attempt runs
        # alone; another changes no site, so calls beside it see only upgrades.
        pin = requested if requested and self._attention_reaches(requested) else ""
        swap = None
        if pin:
            try:
                swap = self._attention_plan(pin)
            except attention.AttentionRefusal as exc:
                return {
                    "ok": False,
                    "code": exc.code,
                    "detail": str(exc)[:900],
                    "origin": "request",
                }
            finally:
                self._restore_attention()
        self._follow_display(command)
        spool = Path(command.spool)
        deadline = _deadline(command.deadline_s)
        torch = self.torch
        if self.group is not None:
            self.group.working_peaks.clear()
            self.group.rank_records.clear()
            self.group.rank_timing.clear()

        # The lossy lane, carrying BOTH kinds of live record. A progress frame is not
        # retained anywhere: its `position` is the monotone unit count the worker's
        # silence detector reads, and that is all it is for. A RETAINED observation rides the
        # same lane so the worker holds a copy BEFORE this process can die — a ring that
        # only crosses in the reply crosses never when the process is killed, which is the
        # exact case triage exists for. A seam refusal there is dropped live output, the ONE
        # loss this lane may incur.
        progress = self._progress_sink(command.request_id)
        own = self.host.memory
        allocated_at_start = (
            accel.allocated(torch, self.device_kind, own) if torch is not None else 0
        )
        lease_acquired = time.perf_counter()
        started_wall = time.time()
        started_us = execution_evidence.now_us()
        served_attention: attention.Applied | None = None
        sol_counts: dict[str, int] = {}
        sol_rank_counts: dict[int, dict[str, int]] = {}
        sol_kernels: list[dict[str, Scalar]] = []
        served_impls = attention_ulysses.Seen()
        # A kernel that finishes compiling mid-run serves from the next step or stage on
        # (`_upgrade_attention`): each selection the run served and from which step.
        segments: list[Reply] = []
        later: list[attention.Applied] = []
        #: each kernel that became ready mid-run, and the step from which it served; in a
        #: group, on which GPU
        here: dict[str, str | int] = {} if self.group is None else {"gpu": self.group.gpu(0)}
        point = [{"stage": "", "step": 0, **here}]  # the last boundary
        swapped = [(name, point[0]) for name in self._granted]
        steps: dict[str, int] = {}
        stage = [""]  # the last stage this attempt itself reported
        handler = threading.get_ident()

        def followed() -> None:
            """What each follower began serving since the last boundary, at it."""
            if self.group is not None:
                began, self.group.began = self.group.began, []
                gpu = self.group.gpu
                swapped.extend((kernel, {**point[0], "gpu": gpu(rank)}) for rank, kernel in began)

        def boundary(frame: ProgressFrame | Observation) -> None:
            progress(frame)
            if isinstance(frame, ProgressFrame) and frame.call_request is None and frame.stage:
                stage[0] = frame.stage
            if not isinstance(frame, ProgressFrame) or threading.get_ident() != handler:
                return
            followed()
            if frame.position is not None:
                steps[frame.stage] = frame.position
            at = point[0] = {"stage": frame.stage, "step": steps.get(frame.stage, 0), **here}
            # A group's kernels change between attempts (its followers took this attempt's set with
            # its `run`) and at its sharded calls' meetings (`spmd.install_call_check`), never at
            # a boundary of GPU 0's alone: GPU 0 decides nothing new here.
            agreed = kernel_ready.agreed() if self.group is not None else None
            swapped.extend((name, at) for name in kernel_ready.boundary(agreed))
            if pin or served_attention is None or self.group is not None:
                return  # an override, or a group's agreed selection, holds for every step
            if not segments:
                segments.append(_segment("", 0, served_attention, started_us))
            if not self._upgrade_attention(CURRENT.get()):
                return
            later.append(self._attention_selection(attention.observed(self._attention_roots())))
            row = _segment(frame.stage, steps.get(frame.stage, 0), later[-1])
            if row["observed"] != segments[-1]["observed"] or row["dense"] != segments[-1]["dense"]:
                segments.append(row)

        record: AuthorAttempt | None = None
        # Weights grants are the attempt's own: its sources and outputs end with it.
        sources: dict[str, RawWeights[Model[object]]] = {
            name: RawWeights(manifest) for name, manifest in command.sources.items()
        }
        exchange = self._exchange(command.request_id)
        connection = _connection(command.tensorfs, command.actor, self.bearers)
        output_store = _call_store(command) or self._store()
        weight_outputs = (
            weights_store.Outputs(
                output_store,
                request_id=command.request_id,
                actor=command.actor,
                code=_replay_code(command, prepared.overlay.digest),
                bounds=command.weights,
                show=functools.partial(_show_checkpoint, exchange),
            )
            if command.weights
            else None
        )
        stage_memo.ENGINE.open(exchange, spool)
        warnings: list[WarningRow] = []
        blocking: dict[str, tuple[float, int]] = {}
        own_memory: list[GpuMemory] = []
        rank_memory: list[GpuMemory] = []
        try:
            with (
                WARNINGS.attempt() as warnings,
                request_path.serving() as blocking,
                self._request(command.request_id, prepared.work) as own_memory,
                attention.override(self._attention_snapshot(), self._attention_roots(), swap, pin)
                if pin
                else contextlib.nullcontext(
                    attention.observed(self._attention_roots())
                ) as served_attention,
                self._ranks_attention(pin, served_attention),
                attention_sol.observing(ranks=sol_rank_counts, kernels=sol_kernels) as sol_counts,
                attention_ulysses.observing() as served_impls,
                self._ranks(command, prepared) as group_attempt,
            ):
                if removed := attention.retired(command.attention_kernel):
                    said = f"attention kernel {removed} is gone: the normal choice runs"
                    WARNINGS.append((said, {"code": "attention_kernel_removed"}))
                served_attention = self._attention_selection(served_attention)
                envelope, outcome, record = run_prepared(
                    prepared,
                    Invocation(
                        request_id=command.request_id,
                        spool=spool,
                        deadline=deadline,
                        device=self._device(),
                        # A group's attempt also stops once another GPU's ended it (`_Ranks`).
                        cancel=lambda: (
                            self.host.mux.cancelled(command.request_id)
                            or (self.group is not None and self.group.interrupted)
                        ),
                        # An on-demand proxy stands for its model (`_OnDemand.__getattr__`).
                        models=cast("Mapping[str, Model[object]]", self.models),
                        unbound=_unbound(command),
                        need=functools.partial(self._need_now, command.request_id),
                        recipes=cast("Discovered", self.discovered).recipes,  # started
                        progress=boundary,
                        # cr-012: the inputs the WORKER already fetched, verified and spooled.
                        # Every value is a path inside this attempt's own spool: this process is
                        # `sandbox.refuse_network` rejects ungranted network access.
                        # Input bytes arrive only through the worker grant.
                        # That fence is Python-level (cr-042) — it bounds a buggy package, not a
                        # hostile one, and there is no netns or seccomp under it.
                        trees=command.trees,
                        assets=_granted_inputs(command),
                        max_output_bytes=command.max_output_bytes,
                        sources=sources,
                        weights_bytes=weights_store.read_into,
                        weights_values=functools.partial(read_values_into, self.torch),
                        # TensorD admits these source refs in the sealed model store.
                        # The call's store override owns its outputs.
                        tensorfs_source=(
                            functools.partial(
                                weights_store.open_checkpoint,
                                self._store(),
                                connection=connection,
                            )
                            if sources
                            else None
                        ),
                        tensorfs_output=(
                            weight_outputs.open if weight_outputs is not None else None
                        ),
                        tensorfs_adopt=(
                            weight_outputs.adopt if weight_outputs is not None else None
                        ),
                        publish=exchange,
                        calls=self.host._call_broker(command.request_id, self.host.call_interfaces),
                        previewing=functools.partial(self.host.mux.previewing, command.request_id),
                        preview=self._preview_sink(command.request_id),
                        text=self._text_sink(command.request_id),
                    ),
                )
                if group_attempt is not None:
                    envelope, outcome = group_attempt.settle(envelope, outcome)
                    rank_memory = group_attempt.memory
                if (memory := self.host.requests.get(command.request_id)) is not None:
                    # A call that ran out of memory: what its memory learns from.
                    memory.failed = outcome.code in CAPACITY_CODES
                    memory.completed = outcome.terminal == "succeeded"
        except Exception as exc:
            envelope, outcome = None, classify(exc)
            unwind(exc)
            if record is None:
                record = AuthorAttempt(command.request_id, spool, 0, sink=progress)
        assert record is not None
        if self.group is not None and self.group.interrupted and not self.group.broken:
            try:
                self._group_reform()
            except Exception as exc:
                self.poisoned = f"group: could not form again: {type(exc).__name__}: {exc}"[:300]
        self.handled[command.request_id] = (outcome, stage[0], record)
        # A failure the device raised (CUDA's or NCCL's own error, not capacity), or one that
        # left it faulted: this process serves nothing more, so it is poisoned and the machine
        # ends it, freeing everything (12167 and 12293 ran on a faulted one and failed again).
        failed = outcome.terminal == "failed" and torch is not None
        if (
            failed
            and torch is not None  # `failed` already holds it; this narrows it
            and (outcome.code == DEVICE_FAULT or not accel.healthy(torch, self.device_kind))
        ):
            self._poison(f"device fault: {outcome.message}"[:300])
        if self.rank == 0:
            for member in self.model_executors or [self]:
                self._emit_gemm(record, member)
                self._emit_lora(record, member)
                self._emit_compute(record, member)
            self._emit_fused(record)
            for feature, instead in accel.unavailable(self.device_kind) if self.models else ():
                record.emit(
                    "log", f"{feature} unavailable on {self.device_kind}", "info", instead=instead
                )
            _say_warnings([*warnings, *tools.warnings()], record)
            on = IDLE_STAGE.pop(command.request_id, (0.0, ""))[1]
            if (waited := IDLE_WAITED.pop(command.request_id, 0.0)) >= 1:
                record.emit("confession", "idle.waited", _IDLE_WORK, ms=round(waited, 1), on=on)
                if waited >= IDLE_BLOCKING_MS:
                    blocking[_IDLE_WORK] = (waited, 1)
            for work, (ms, times) in blocking.items():
                took = {"ms": round(ms, 1), "times": times}
                record.emit("confession", "request_path.blocking", work, **took)
                record.emit("log", f"{work} blocked the request", "info", work=work, **took)
            followed()
            for name, where in swapped:
                record.emit("confession", "kernel.ready", name, **where)
            members = self.model_executors or [self]
            facts = next((m.device_facts for m in members if m.device_facts), None)
            if facts is not None and (unnamed := arch.inherited(facts.sm, facts.name)):
                record.emit("log", unnamed, "info")
        stage_memo.ENGINE.close(record.emit)
        if later:
            # The override put back the run's first selection; the construction keeps its last.
            self._restore_attention()
            for held in later:
                served_attention = served_attention.joined(held) if served_attention else held
        if served_attention is not None:
            self._emit_attention(record, served_attention, "attention.selected")
            sparse_kernels = attention.sparse_names(served_attention.totals())
            if sparse_kernels:
                sparse_name = "+".join(sparse_kernels)
                # The counts that happened, in as many rows as an observation's fields take.
                common: dict[str, Scalar] = {
                    "rank": 0,
                    "world": self.world,
                    "dense_reference": _dense(sparse_kernels),
                }
                for row in _fitted(common, {kind: n for kind, n in sol_counts.items() if n}):
                    record.emit("confession", "attention.sol.calls", sparse_name, **row)
                for rank, counts in sorted(sol_rank_counts.items()):
                    common = {"rank": rank, "world": self.world}
                    for row in _fitted(common, {kind: n for kind, n in counts.items() if n}):
                        record.emit("confession", "attention.sol.calls", sparse_name, **row)
            # Where this request's Sol kernel came from (h3a-087): loaded from the machine
            # store, waited for behind a builder, or compiled here, and how long each took.
            for row in sol_kernels:
                fields = dict(row)
                record.emit(
                    "confession", "attention.sol.kernel", fields.pop("source"), rank=0, **fields
                )
            for failure in attention.failures(served_attention.totals(), sol_kernels):
                # A fallback served: recovered, so said quietly (the slow-run alarm speaks).
                record.emit("log", "attention kernel failed, a fallback served", "info", **failure)
        # Nothing was swapped, so the restore left the sites exactly as the entry walk read them.
        restored = (
            served_attention
            if swap is None and not pin and served_attention is not None and not later
            else attention.observed(self._attention_roots())
        )
        self._emit_attention(record, restored, "attention.restored")
        # The last attempt out drains the device, with none running.
        last = self.host.in_flight.last(slot)
        varena = [*own_memory, *rank_memory]
        used = {"varena": msgspec.to_builtins(varena)} if varena else None
        handler_ms = (time.perf_counter() - lease_acquired) * 1000
        if self.group is not None and self.group.broken and not self.poisoned:
            # A FOLLOWER DIED OR DIVERGED UNDER THIS ATTEMPT (cr-068): the group is one
            # executor, so this process is poisoned with it and the worker rebuilds all K.
            self.poisoned = f"group: {self.group.broken}"[:200]

        # §3.4 step 2: the handler's own stream drains BEFORE the device lease releases, so
        # everything the tail touches is immutable. Only the compute stream: the plane's
        # copy streams may still be prefetching the next pass, and that is not the
        # handler's state. The allocator keeps its segments for the next attempt; an idle
        # tenant gives room by a budget cut, never by a per-request cache flush. A
        # WEIGHTLESS generation holds no stream, so its quiescence is structural.
        d2h_started = time.perf_counter()
        if torch is not None and last:
            accel.drain(torch, self.device_kind)
        if self.residency is not None and last:
            self.residency.release()  # the last step's holds
        d2h_ms = (time.perf_counter() - d2h_started) * 1000
        released_us = execution_evidence.now_us()
        # Stock Torch's peak is absolute and process-wide. Overlapping attempts share it;
        # never add the request-start allocation again or present it as exclusive ownership.
        arena = (own_memory[0].torch_peak or 0) if own_memory else 0
        live = accel.allocated(torch, self.device_kind, own) if torch is not None else 0
        peak_vram = max(arena, live) if self.device_kind == "cuda" else live
        peak_reserved = accel.reserved(torch, self.device_kind, own) if torch is not None else 0
        residency_document = self.residency.document() if self.residency else {}
        working_peak = max(peak_vram - allocated_at_start, 0)
        if self.group is not None:
            working_peak = max(working_peak, *self.group.working_peaks.values(), 0)
        # step 3: the lease releases here, and nothing after this line touches the device.
        # DEVICE RELEASE IS THIS REPLY (cr-079): the handler registered its outputs as raw
        # host frames, so `device_lease_ms` is device time and the encode is the worker's.
        lease_ms = (time.perf_counter() - lease_acquired) * 1000
        # An attempt leaving others running has its outputs on the host; theirs are theirs.
        quiescent = self._quiescent() if torch is not None and last else True
        self.attempts += 1
        result_ref, outputs, oversize = _serialize_result(envelope, spool)
        # A failed request frees everything it allocated and never poisons the executor: bytes
        # package state still holds show as `leftover` (memory-varena §5.7).
        terminal = {
            "terminal": outcome.terminal,
            "origin": outcome.origin,
            "code": outcome.code,
            "message": ends(outcome.message, 2048),
            "fields": list(outcome.fields),
            "traceback": outcome.traceback,
        }
        # The BOUNDED observation tail and the O(1) time attribution cross the seam on every
        # path, success or fault. A failed attempt's log tail is the one triage most needs,
        # and cr-011 hoisted the record out of `invoke` precisely so it survives the failure.
        del self.handled[command.request_id]
        safeguards = graphs.safeguards(warnings)
        return {
            "ok": True,
            "residency": residency_document,
            "observations": record.ring.rows(),
            "observation_caps": record.ring.caps(),
            "attribution": record.attribution.document(),
            "position": record.position,
            "outcome": terminal,
            "execution_observation": self._execution_observation(served_attention),
            # A pin is applied where its kernel served; one that fell back everywhere is not.
            "attention_applied": bool(pin)
            and attention._pin_parts(pin)[1]
            in (served_attention.totals() if served_attention else {}),
            "execution": {
                **self._execution(
                    command.request_id,
                    requested,
                    served_attention,
                    started_us,
                    released_us,
                    attention.implementations(served_impls),
                    segments if len(segments) > 1 else (),
                    served_impls,
                ),
                "safeguards": safeguards,
                # When this reply was built, and (`_send_reply`) when it went on the seam: a
                # request's time after its observations splits into this process's and the host's.
                "reply_built_unix_ms": round(time.time() * 1000, 1),
            },
            "quiescent": quiescent,
            **_env_document(),
            "poisoned": self.poisoned,
            "outputs": outputs,
            # cr-079: the host frames the saves REGISTERED. No codec ran in this process;
            # the worker's post thread encodes them after the device is released.
            "frames": [frame.row() for frame in record.frames.values()],
            "max_output_bytes": record.max_output_bytes,
            "result_ref": result_ref,
            "result_schema_digest": self._result_schema_digest(surface),
            "adjustments": [
                *(adjustment_row(row) for row in (envelope.adjustments if envelope else ())),
            ],
            "ignored": list(record.ignored),
            "oversize_result_bytes": oversize,
            "memory": used,
            "metrics": {
                "handler_ms": round(handler_ms, 3),
                "device_lease_ms": round(lease_ms, 3),
                "d2h_wait_ms": round(d2h_ms, 3),
                "peak_vram_bytes": peak_vram,
                "peak_reserved_bytes": peak_reserved,
                "activation_peak_bytes": working_peak,
                "allocated_at_start_bytes": allocated_at_start,
                "working_peak_vram_bytes": working_peak,
                "shape_cell": shape_cell(prepared.features.values),
                "rss_at_end_bytes": _rss(),
                "started_unix": started_wall,
                "gpu_count": self.world if torch is not None else 0,
            },
        }

    # ------------------------------------------------------- the per-request attention pin

    def _attention_snapshot(self) -> attention.Snapshot:
        defaults = [executor.attention_defaults for executor in self.model_executors or [self]]
        return attention.Snapshot(
            tuple(choice for held in defaults for choice in held.choices),
            next((held.dense for held in defaults if held.dense is not None), None),
        )

    def _restore_attention(self) -> None:
        self._attention_snapshot().restore()

    def _prefix(self) -> str:
        """A qualified request names its model even when it is the only one; component-only pins
        still match through attention._matches."""
        return "+".join(sorted(self.models)) + "/" if self.models else ""

    def _attention_roots(self) -> Reply:
        roots: Reply = {}
        executors = self.model_executors or [self]
        for executor in executors:
            if executor.backend is None:
                continue
            for name, root in executor.backend.roots.items():
                roots[executor._prefix() + name] = root
        return roots

    @staticmethod
    def _emit_lora(record: AuthorAttempt, member: Executor) -> None:
        """`gemm.lora`: per component with LoRA'd linears, how this attempt served them: baked
        (`how` fused or eager) or per step until the bake kernels are ready. A `gemm.` name, so
        TensorD keeps it in the run's measurements beside `gemm.selected`."""
        if member.backend is None:
            return
        prefix = member._prefix()
        for component, bakes in sorted(member.backend.bakes.items()):
            if bakes.bakes:
                record.emit(
                    "confession", "gemm.lora", bakes.serving, how=bakes.how or "",
                    component=prefix + component, linears=len(bakes.bakes),
                )  # fmt: skip

    @staticmethod
    def _emit_fused(record: AuthorAttempt) -> None:
        """`kernel.fused_rows`: each law's first-call checks this attempt ran (`execution.fused`):
        per kind (norm or rotation) and law, the sites the kernel serves after theirs and those left
        as written with the first reason, the worst difference seen as a share of rounding's
        allowance (1 or less is the same computation), the values compared and the checks' time.
        Its value: `left` where any was, `recalled` where every site took a verdict kept before
        (no comparison ran), else `served`. A `kernel.` name, so TensorD keeps it in the run's
        measurements."""
        from cozy_runtime.internal.execution import fused

        for kind, law, check in fused.taken():
            said = "left" if check.left else "recalled" if check.recalled == check.served else "served"
            record.emit(
                "confession", "kernel.fused_rows", said,
                kind=kind, law=law, served=check.served, left=check.left,
                worst=round(check.worst, 4), values=check.values, ms=round(check.ms, 1),
                why=check.why,
            )  # fmt: skip

    @staticmethod
    def _emit_compute(record: AuthorAttempt, member: Executor) -> None:
        """A CPU executor computes every component in float32, whatever lane its weights are
        stored in (`weights._float32`): said beside the served lane, so a 16-bit lane is not read
        as 16-bit compute (BiRefNet's "served fp16" on a CI runner, cr-247)."""
        prefix = member._prefix()
        widened = member.backend.widened if member.backend is not None else {}
        for component, stored in sorted(widened.items()):
            if stored:
                weights = "/".join({"f16": "fp16"}.get(d, d) for d in stored)
                said = f"served {weights} weights; computes in float32 on cpu"
                record.emit("log", said, "info", component=prefix + component, weights=weights)

    @staticmethod
    def _emit_gemm(record: AuthorAttempt, member: Executor) -> None:
        """`gemm.selected`: per component and leaf provider, the kernel its installed leaves serve
        now (read once a run, never per call). `gemm.fallback`: each that serves below what its
        lane wanted, and why, also said as a warning line (a machine before TensorD keeps
        `gemm.*` drops the fact)."""

        def fallback(value: str, **fields: Scalar) -> None:
            record.emit("confession", "gemm.fallback", value, **fields)
            record.emit("log", "a GEMM served below its lane", "info", kernel=value, **fields)

        prefix = member._prefix()
        counted = member.backend.gemm_sites if member.backend is not None else {}
        index = member.device_facts.index if member.device_facts is not None else 0
        sm = member.device_facts.sm if member.device_facts is not None else 0
        missing = int8_linear.unavailable()
        native = {"int8": int8_linear.OP, "fp8": fp8_linear.OP, "w4a8": w4a8_linear.OP}
        for (component, leaf), sites in sorted(counted.items()):
            kernel, form = serving(leaf, index), FORMATS[leaf]
            fields: dict[str, Scalar] = {"component": prefix + component, "sites": sites}
            record.emit("confession", "gemm.selected", kernel, format=form, leaf=leaf, **fields)
            wanted = native.get(form, kernel)
            reason = prebuilt.lost(form, sm) or (missing[0].reason if missing else "")
            reason = reason or (w4a8_linear.why(index) if form == "w4a8" else "")
            if reason and kernel != wanted:
                fallback(kernel, wanted=wanted, served=kernel, reason=reason, **fields)
        for group in member.refused_leaves:
            fallback(
                "torch.linear",
                component=prefix + group.component,
                wanted=FORMATS.get(group.leaf, group.lane),
                served={"bfloat16": "bf16", "float16": "fp16"}.get(group.dtype, group.dtype),
                reason=group.reason,
                sites=group.tensors,
            )

    def _attention_selection(self, observed: attention.Applied) -> attention.Applied:
        """Attach preparation reasons only to the choices this request actually holds.

        A scoped pin can replace one component while other components still fall back.
        A later successful compile does not erase a reason from an earlier run segment.
        """
        scope, pin = attention._pin_parts(observed.pin)
        fallbacks: list[execution_evidence.AttentionFallback] = []
        for executor in self.model_executors or [self]:
            if executor.attention is None:
                continue
            for row in executor.attention.fallbacks:
                component = executor._prefix() + row["component"]
                if pin and attention._matches(component, scope):
                    continue
                if row["selected"] in observed.hosts.get(component, {}):
                    fallbacks.append({**row, "component": component})
        return replace(observed, fallbacks=observed.fallbacks + tuple(fallbacks))

    def _attention_reaches(self, pin: str) -> bool:
        try:
            return attention.reaches(self._attention_roots(), pin)
        except attention.AttentionRefusal:
            return True  # a malformed pin refuses where it is planned

    def _attention_class(self) -> str:
        """The hardware class this process's constructions selected attention for."""
        found = (e.attention_class for e in self.model_executors or [self] if e.attention_class)
        return next(found, "")

    def _attention_device(self, pin: str) -> DeviceFacts:
        device = next(
            (e.device_facts for e in (self.model_executors or [self]) if e.device_facts), None
        )
        if device is None:
            raise attention.AttentionRefusal(
                "attention_kernel_unsupported",
                f"{pin} was pinned on a construction that reached no device",
            )
        return device

    def _attention_plan(self, pin: str) -> attention.Swap | None:
        """This rank's swap for one request's pin, admitted by every site, the device and
        the group degree; none when a compiled construction already holds exactly it."""
        roots = self._attention_roots()
        if attention._baked_in(roots) and attention._is_selected(
            self._attention_snapshot(), roots, pin
        ):
            return None
        return attention.plan(self._attention_device(pin), roots, pin, self.world)

    def _install_ready_kernels(self) -> Frame | None:
        """THE EXECUTION PLAN'S INSTALLS (`Plan.when_ready`), each once its kernels are built
        for every GPU of its construction: at the end of preparation and between requests, on
        every GPU at the same boundary, never waiting for a compile. Rank 0 decides and
        installs first; each follower then installs what rank 0 did (`kernels`). One that
        raises on rank 0 is dropped and its construction serves as it was; one only a
        follower cannot install leaves a divergent group, refused."""
        for executor in self.model_executors or [self]:
            launches, _ = executor._built()
            if not launches:
                continue
            if executor.group is None:
                executor._install(launches)
                continue
            refused = executor._install_in_group(launches)
            if refused is not None:
                return refused
        return None

    def _built(self, sets: Collection[str] | None = None) -> tuple[dict[str, Launch], list[str]]:
        """This GPU's waiting installs (of `sets`, else all) whose kernels are built here, by
        set name, and the sets whose build ended without them, dropped for good."""
        launches: dict[str, Launch] = {}
        failed: list[str] = []
        for row in self._installs:
            name = row.name
            if (sets is not None and name not in sets) or name in launches or name in failed:
                continue
            try:
                launch = row.ready()
            except Exception as exc:  # an upgrade is never worth a failed run
                self._refuse_install(name, "kernels_failed", f"its build failed: {exc}")
                failed.append(name)
                continue
            if launch is not None:
                launches[name] = launch
        self._drop(failed)
        return launches, failed

    def _install(self, launches: Mapping[str, Launch]) -> list[str]:
        """Every waiting install of these built sets, now: the sets whose installs all ran. One
        that raises is dropped with its set's others, and the construction serves as it was.
        Graphs record the new paths again (`LANDED`)."""
        failed: set[str] = set()
        for row in self._installs:
            if row.name in launches and row.name not in failed:
                try:
                    row.install(launches[row.name])
                except Exception as exc:  # an upgrade is never worth a failed run
                    self._refuse_install(row.name, "install_refused", f"its install raised: {exc}")
                    failed.add(row.name)
        self._drop(launches)
        LANDED[0] += bool(launches)
        return sorted(set(launches) - failed)

    def _drop(self, sets: Collection[str]) -> None:
        self._installs = [row for row in self._installs if row.name not in sets]

    def _refuse_install(self, name: str, code: str, detail: str) -> None:
        """A deferred install of set `name` that will never run: said in the log and in its
        construction's plan reports under the set's name (where a package reports its deferral,
        so the report never stays "deferred")."""
        print(f"[kernels] {name}: {detail}"[:600], file=sys.stderr)
        for row in self._installs:
            if row.name == name:
                row.reports[name] = {"applied": False, "code": code, "reason": detail[:300]}

    def _install_in_group(self, launches: dict[str, Launch]) -> Frame | None:
        """Rank 0's half: each follower names which of these sets it has built (one whose
        build failed there is dropped here too), rank 0 installs the sets every GPU has, and
        then each follower installs what rank 0 installed."""
        group = self.group
        assert group is not None
        asked = functools.partial(
            Kernels, construction=self.construction, model_key=self._group_model_key
        )
        try:
            replies = group.call(commands.encode(asked(sets=tuple(sorted(launches)))))
            for follower, reply in zip(group.followers, replies, strict=True):
                if not reply.get("ok"):
                    raise GpuDivergence(follower.gpu, "kernels", str(reply.get("detail")))
                missing = set(launches) - set(reply.get("built") or ())
                for name in sorted(set(reply.get("failed") or ()) & missing):
                    self._refuse_install(
                        name,
                        "kernels_failed",
                        f"{follower.gpu} has no build of it; the group serves without it",
                    )
                    self._drop((name,))
                launches = {n: launch for n, launch in launches.items() if n not in missing}
            installed = self._install(launches) if launches else []
            if not installed:
                return None
            command = asked(sets=tuple(installed), install=True)
            replies = group.call(commands.encode(command))
            for follower, reply in zip(group.followers, replies, strict=True):
                if not reply.get("ok"):
                    raise GpuDivergence(
                        follower.gpu,
                        "kernels",
                        f"{_gpu(0)} installed {installed}: {reply.get('detail')}"[:800],
                    )
        except GroupRefusal as exc:
            return self._group_refusal(exc)
        return None

    def kernels(self, command: Kernels) -> Frame:
        """A follower's half of `_install_in_group`: which of rank 0's built sets this GPU has
        built (and which failed here, for good), or install those rank 0 installed."""
        target = self._follower_target(command.construction, command.model_key)
        if target is None:
            return {"ok": False, "code": "gpu_divergence", "detail": "no such construction"}
        launches, failed = target._built(command.sets)
        if not command.install:
            return {"ok": True, "rank": self.rank, "built": sorted(launches), "failed": failed}
        missing = sorted(set(command.sets) - set(target._install(launches)))
        if missing:
            detail = f"{_gpu(self.rank)} installed none of {missing}"
            return {"ok": False, "code": "gpu_divergence", "detail": detail, "rank": self.rank}
        return {"ok": True, "rank": self.rank}

    def _follower_target(self, construction: str, model_key: str | None) -> Executor | None:
        """The generation rank 0 names on this follower: its construction, or one model of a
        many-model construction."""
        container = self.constructions.get(construction)
        members = (container.model_executors or [container]) if container is not None else []
        target = next((m for m in members if m._group_model_key == model_key), None)
        return None if self.rank == 0 else target

    def _upgrade_attention(self, call: object = None) -> bool:
        """A RUN WITHOUT AN OVERRIDE NEVER WAITS FOR A COMPILE OR A SELF-CHECK: at each step or
        stage boundary of one, and between requests, a kernel the selection passed over while it
        opened (`kernel_ready`: built and checked off the request) is ready, so the construction
        selects again and serves it from the next step on (a run
        may mix kernels, owner ruling 2026-10-09); a group's followers take rank 0's kernels
        once no call holds them. Where a selection or a follower cannot, the prepared one
        stays and is not tried again. Sites every call reads change only while no other call is
        in a scope (`SCOPES`, entered as `call`). Whether any construction selected again."""
        due = [
            executor
            for executor in self.model_executors or [self]
            if executor.attention is not None
            and executor._reselect is not None
            and executor.device_facts is not None
            and executor.attention.waiting
            and attention.compiled(executor.attention.waiting, executor.device_facts)
        ]
        if not due:
            return False
        with SCOPES.held(object() if call is None else call):
            # Another call may have selected again while this one waited for its turn.
            due = [e for e in due if e.attention is not None and e.attention.waiting]
            return any([self._reselect_attention(executor) for executor in due])

    @staticmethod
    def _reselect_attention(executor: Executor) -> bool:
        applied, again = executor.attention, executor._reselect
        assert applied is not None and again is not None
        try:
            fresh = again()
        except Exception as exc:  # an upgrade is never worth a failed run
            print(f"[attention] selecting again refused: {exc}"[:600], file=sys.stderr, flush=True)
            executor.attention_defaults.restore()
            executor.attention = replace(applied, waiting=())
            return False
        executor.attention = fresh
        if executor.group is not None and executor._agree_attention(poison=False):
            # Every GPU back on the prepared selection; one that cannot take it back
            # leaves a divergent group, refused.
            executor.attention_defaults.restore()
            executor.attention = applied
            executor._agree_attention()
            executor.attention = replace(applied, waiting=())
            return False
        assert executor.backend is not None
        executor.attention_defaults = attention.snapshot(dict(executor.backend.roots))
        return True

    def _agree_attention(self, *, poison: bool = True) -> Reply | None:
        """THE GROUP SERVES ONE SELECTION, WHOLE, THAT EVERY GPU HAS READY: each site's kernel
        and Sol's dense reference. Every follower installs rank 0's through the
        `attention.install` rank 0 selected with, never waiting for a build, and answers what
        it then serves. A kernel a follower lacks, rank 0 selects again without, and one still
        compiling there waits for a later boundary (`_upgrade_attention`), as kernel sets do
        (`_install_ready_kernels`). A follower that serves anything else refuses the group
        instead of serving a mixed selection. Not `poison`: an upgrade a follower did not take
        is refused for this group alone, which stays whole."""
        assert self.group is not None and self.backend is not None and self.attention is not None
        passed: dict[str, str] = {}
        later: set[str] = set()
        while True:
            mine = attention.chosen(self.backend.roots)
            try:
                self.group.broadcast(
                    commands.encode(
                        Attention(
                            construction=self.construction,
                            model_key=self._group_model_key,
                            adopt=mine,
                            serving=request_path.in_flight(),
                            kernels=kernel_ready.agreed(),
                        )
                    )
                )
                replies = self.group.collect("attention")
                for follower, reply in zip(self.group.followers, replies, strict=True):
                    self.group.began.extend((follower.rank, k) for k in reply.get("began") or ())
            except GroupRefusal as exc:
                return self._group_refusal(exc)
            lacking = {
                (name, follower.gpu, code)
                for follower, reply in zip(self.group.followers, replies, strict=True)
                for name, code in dict(reply.get("lacking") or {}).items()
            }
            if not {name for name, _, _ in lacking} - set(passed):
                break
            passed.update({name: f"{gpu}: {code}" for name, gpu, code in lacking})
            later.update(n for n, _, code in lacking if code == "attention_kernel_compiling")
            assert self._reselect is not None
            try:
                self.attention = self._reselect(passed=passed)
            except attention.AttentionRefusal as exc:
                replies = [{"ok": False, "code": exc.code, "detail": str(exc)}] * len(replies)
                break
        if later:
            waiting = tuple(sorted({*self.attention.waiting, *later}))
            self.attention = replace(self.attention, waiting=waiting)
        for follower, reply in zip(self.group.followers, replies, strict=True):
            why = _attention_divergence(mine, reply)
            if why:
                if not poison:
                    return {"ok": False, "code": "gpu_divergence", "detail": why}
                return self._group_refusal(
                    GpuDivergence(follower.gpu, "attention", f"{_gpu(0)} serves otherwise: {why}")
                )
        return None

    def _adopt_attention(self, command: Attention, choice: Choice) -> Reply:
        """A follower's half of `_agree_attention`: rank 0's whole selection installed here as
        this construction's prepared one, and what this GPU then serves."""
        target = self._follower_target(command.construction, command.model_key)
        if target is None or target.backend is None or target.device_facts is None:
            return {"ok": False, "code": "gpu_divergence", "detail": "no such construction"}
        roots = target.backend.roots
        held = attention.chosen(roots)
        try:
            applied = attention.install(
                [], roots, degree=self.world, device=target.device_facts, choice=choice
            )
        except attention.AttentionRefusal as exc:
            lacking = exc.kernels if isinstance(exc, attention.Lacking) else {}
            detail = str(exc)[:900]
            return {
                "ok": False,
                "code": exc.code,
                "detail": detail,
                "rank": self.rank,
                "lacking": lacking,
            }
        took = attention.difference(choice, held)
        if took:
            print(
                f"[attention] {_gpu(self.rank)} took {_gpu(0)}'s selection: {took}",
                file=sys.stderr,
                flush=True,
            )
        target.attention_defaults = attention.snapshot(roots)
        if target.attention is not None:
            target.attention = replace(target.attention, hosts=applied.hosts)
        serves = attention.chosen(roots)
        return {"ok": True, "rank": self.rank, "choice": msgspec.to_builtins(serves)}

    def select_attention(self, command: Attention) -> Reply:
        """A FOLLOWER restores its prepared selection and, given rank 0's `pin` for the next
        attempt (empty is the prepared one), holds it and answers what its sites now hold."""
        if command.adopt is not UNSET:
            began = kernel_ready.boundary(command.kernels)
            with request_path.serving() if command.serving else contextlib.nullcontext():
                return {**self._adopt_attention(command, command.adopt), "began": began}
        self._attention_hold.close()
        self._producer_hold = None
        if command.pin is UNSET:
            return {"ok": True, "rank": self.rank}
        target = self.constructions.get(command.construction)
        if self.rank == 0 or target is None:
            return {"ok": False, "code": "gpu_divergence", "detail": "no such construction"}
        pin = command.pin
        try:
            swap = target._attention_plan(pin) if pin else None
            held = self._attention_hold.enter_context(
                attention.override(
                    target._attention_snapshot(), target._attention_roots(), swap, pin
                )
            )
        except attention.AttentionRefusal as exc:
            return {"ok": False, "code": exc.code, "detail": str(exc)[:900], "rank": self.rank}
        # One attempt's producer states live across its calls; the restore or the
        # next selection closes them.
        store: dict[str, object] = {}
        self._attention_hold.callback(close_producer_states, store)
        self._producer_hold = (command.construction, store)
        return {"ok": True, "rank": self.rank, "hosts": held.hosts}

    def _followers_attention(self, pin: str | UnsetType = UNSET) -> list[_AttentionAnswer]:
        assert self.group is not None
        self.group.broadcast(commands.encode(Attention(construction=self.construction, pin=pin)))
        replies = self.group.collect("attention")
        for reply in (reply for reply in replies if not reply.get("ok")):
            detail = f"{_gpu(int(reply.get('rank', -1)))}: {reply.get('detail', '')}"[:900]
            raise InvalidRequest(detail, code=str(reply.get("code")))
        return cast("list[_AttentionAnswer]", replies)  # `select_attention`'s

    @contextlib.contextmanager
    def _ranks_attention(self, pin: str, applied: attention.Applied) -> Iterator[None]:
        """Every follower serves this attempt's selection and restores its prepared one
        after. Diffusers reads a processor's backend and parallel config on every call, so a
        group swaps per attempt as one process does; rank 0 refuses what a rank does not hold.
        """
        if self.group is None:
            yield
            return
        try:
            held = {r["rank"]: r["hosts"] for r in self._followers_attention(pin=pin)}
            if diverged := sorted(r for r, hosts in held.items() if hosts != applied.hosts):
                gpus = ", ".join(_gpu(rank) for rank in diverged)
                detail = f"{gpus} do not hold {_gpu(0)}'s {applied.hosts}"[:900]
                raise InvalidRequest(detail, code="attention_gpu_divergence")
            yield
        finally:
            # A broken group is rebuilt whole: no follower is left to restore, and a refusal
            # here would replace the failure that broke it.
            if not self.group.broken:
                self._followers_attention()

    @staticmethod
    def _emit_attention(record: AuthorAttempt, choices: attention.Applied, name: str) -> None:
        for kernel, artifact in (choices.artifacts or {}).items():
            # A sparse kernel's names its dense and prefix kernels' too (`dense_*`, `prefix_*`).
            for fitted in _fitted({"selection": name}, artifact):
                record.emit("confession", "attention.artifact", kernel, **fitted)
        for component, kernels in choices.hosts.items():
            for kernel, sites in kernels.items():
                record.emit(
                    "confession",
                    name,
                    kernel,
                    component=component,
                    sites=sites,
                    pin=choices.pin,
                    dense_reference=_dense((kernel,)),
                )

        if name == "attention.selected":
            for row in choices.fallbacks:
                record.emit("confession", "attention.fallback", row["selected"], **row)

    def _execution_observation(self, choices: attention.Applied | None = None) -> Reply:
        # Observed generation facts; image and boot identity are added by the worker.
        # Optional kernel/lane fields stay absent until their execution is observed.
        return {
            "runtime_version": RUNTIME_VERSION,
            "accelerator": str(self.facts.get("gpu_name") or "CPU"),
            "cuda": str(self.facts.get("cuda_version") or ""),
            "driver": str(self.facts.get("device_driver") or ""),
            "execution_lane": "",  # no generic eager/compiled observation exists yet
            "execution_contract_digest": "",
            "kernel_symbol": ",".join(sorted(choices.totals())) if choices is not None else "",
        }

    def _call_broker(self, request_id: str, rows: tuple[CallInterface, ...]) -> _Broker | None:
        """This attempt's broker over `rows`, bound once per executor (a served package's
        attempts share its Start's rows)."""
        if not rows:
            return None
        if self._bound_calls is None or self._bound_calls[0] is not rows:
            self._bound_calls = (rows, self._call_bindings(rows))
        exchange = self._exchange(request_id)
        return _Broker(
            request_id,
            self._bound_calls[1],
            exchange,
            lambda: self._child_events(request_id),
        )

    def _call_bindings(self, rows: tuple[CallInterface, ...]) -> CallBindings:
        if len(rows) > 256:
            raise CapabilityError(
                "call interface inventory exceeds its bound", code="child_interface"
            )
        bindings: dict[tuple[str, str], _CallType] = {}
        installed: set[tuple[str, str]] = set()
        own = effect_interfaces.bindings()
        for row in rows:
            module, export = row.module, row.export
            if row.builtin:
                if row.builtin != "operations":
                    raise CapabilityError("unknown Runtime builtin", code="child_interface")
                builtin_operations.validate_binding(module, export)
                freeze(builtin_operations_app)
                builtin = builtin_operations_app.get(export).surface
                bindings[(module, export)] = _serving(module, export, builtin)
            elif row.self_call:
                assert self.discovered is not None
                own_surface = next(
                    (
                        surface
                        for surface in self.discovered.surfaces
                        if surface.fn.__module__ == module and surface.fn.__name__ == export
                    ),
                    None,
                )
                if own_surface is None:
                    raise CapabilityError(
                        "self call is not a registered App export", code="child_interface"
                    )
                bindings[(module, export)] = _serving(module, export, own_surface)
            else:
                # Another package is admitted by identity; callers use generated references.
                installed.add((module, export))
        for export in own:
            key = (effect_interfaces.MODULE, export)
            bindings.setdefault(key, effect_interfaces.unserved(export))
        return CallBindings(bindings, installed)

    def _store(self) -> Path:
        host = self.host
        if host.store is None:
            host.store = Path(
                _SEALED.get(child_env.TENSORFS_HOME) or weights_store.DEFAULT_HOME
            ).expanduser()
        return host.store

    def _checkpoint(
        self,
        ref: str,
        connection: weights_store.Connection | None = None,
        view: View | None = None,
    ) -> Checkpoint:
        """`ref` from the store, or from the bytes TensorD sent when it is a view (`view`)."""
        with store_refusals(f"opening {ref[:23]}"):
            if view is not None:
                header = base64.b64decode(view.header)
                own = tuple(base64.b64decode(part) for part in view.own)
                return Checkpoint(weights_store.open_view(self._store(), header, own, connection))
            return Checkpoint(weights_store.open_checkpoint(self._store(), ref, connection))

    def _child_events(self, request_id: str) -> Nudges:
        """The worker's nudges for this attempt's calls: a socket, a pipe on Windows."""
        answer, descriptor = self._ask(ChildEvents(), request_id)
        if not answer.ok or descriptor is None:
            raise RuntimeFailure(
                answer.detail or "the machine refused this attempt's call events",
                code=answer.code or "child_events_refused",
            )
        if sys.platform == "win32":
            return winpipe.Pipe(descriptor)
        nudges = socket.socket(fileno=descriptor)
        nudges.setblocking(True)
        return nudges

    def _exchange(self, request_id: str) -> Exchange:
        """One call's durable exchange, naming it from whatever thread its code runs on."""
        return lambda request: self._ask(request, request_id)[0]

    def _ask(self, request: Request, request_id: str) -> tuple[Answer, int | None]:
        """One durable mid-attempt exchange for the call `request_id`: blocks until TensorD
        answers. Its answer, and the descriptor that follows a `child_events` one. A separate lane
        from progress: a durable fact is never shed."""
        body = json.loads(request.json())
        channel, kind = self.channel, body["kind"]
        handoff = isinstance(request, ChildEvents)
        received: list[int] = []

        def receive(frame: Frame) -> None:
            if frame.get("descriptor") is True:
                if not handoff:
                    channel.close()
                    raise SeamError("seam_descriptor", "unexpected capability in control reply")
                received.append(channel.recv_descriptor())
            elif handoff and frame.get("ok") is True:
                raise SeamError("seam_descriptor", "successful reply omitted its capability")
            if frame.pop("descriptors", 0) or frame.get("lease") is True:
                channel.close()
                raise SeamError("seam_descriptor", "unexpected descriptors in a reply")

        frame = self.host.mux.ask(
            {"event": "request", "request_id": request_id} | body,
            receive=receive,
        )
        try:
            answer = decode_answer(msgspec.json.encode(frame))
        except Malformed as exc:
            raise SeamError("seam_answer_malformed", f"{kind}: {exc}") from exc
        return answer, received[0] if received else None

    def _progress_sink(self, request_id: str) -> Callable[[ProgressFrame | Observation], None]:
        """The lossy lane's sink for one attempt — the same one `invoke` installs."""

        def progress(frame: ProgressFrame | Observation) -> None:
            with contextlib.suppress(SeamError):
                if isinstance(frame, ProgressFrame):
                    self.channel.send(
                        {
                            "event": "progress",
                            "request_id": request_id,
                            "kind": "progress",
                            "stage": frame.stage,
                            "stage_fraction": frame.stage_fraction,
                            "position": frame.position,
                            "total": frame.total,
                            "advance": frame.advance,
                            "step_ms": frame.step_ms,
                            "call_request": frame.call_request,
                            "call_attempt": frame.call_attempt,
                            "unit": frame.unit,
                        }
                    )
                else:
                    self.channel.send(
                        {
                            "event": "progress",
                            "request_id": request_id,
                            "kind": frame.kind,
                            "name": frame.name,
                            "value": frame.value,
                            "fields": dict(frame.fields),
                            "seq": frame.seq,
                            "at_unix_ms": frame.at_unix_ms,
                        }
                    )

        return progress

    def _preview_sink(self, request_id: str) -> Callable[[PreviewFrame], None]:
        """The lossy lane's previews for one attempt: each one's bytes, base64, with its step."""

        def preview(frame: PreviewFrame) -> None:
            with contextlib.suppress(SeamError):
                self.channel.send(
                    {
                        "event": "progress",
                        "request_id": request_id,
                        "kind": "preview",
                        "preview": {
                            "position": frame.position,
                            "total": frame.total,
                            "media_type": frame.media_type,
                            "width": frame.width,
                            "height": frame.height,
                            "frames": frame.frames,
                            "data": base64.b64encode(frame.data).decode(),
                        },
                    }
                )

        return preview

    def _text_sink(self, request_id: str) -> Callable[[str, int, str], None]:
        """The lossy lane's words for one attempt: each text output's delta as it is made, which
        TensorD appends to what it holds of that output and passes on (`response.output_text.delta`)."""

        def text(output: str, index: int, delta: str) -> None:
            with contextlib.suppress(SeamError):
                self.channel.send(
                    {
                        "event": "progress",
                        "request_id": request_id,
                        "kind": "text",
                        "text": {"output": output, "index": index, "delta": delta},
                    }
                )

        return text

    def _result_schema_digest(self, surface: Surface) -> str:
        """The identity of the DECLARED annotated result surface — never of the value.

        A digest over the value document would change with every request and would fence
        nothing; the RecordOwner needs to know which CONTRACT the bytes satisfy.
        """
        cached = self.schema_digests.get(surface.name)
        if cached is None:
            cached = self.schema_digests[surface.name] = canonical.digest(
                schema.render(surface.result_type, decoded_bounds=True)
            )
        return cached

    def _device(self) -> Device:
        """This executor's device as `author.device()` names it: its rank's GPU (`cuda:0`
        alone; the worker sealed this process to its lane, cr-066), MPS, or the CPU where none
        is present. No torch in this process means no device to name (cl-013)."""
        if self.torch is None:
            return Device()
        placed = self._rank_device(self.torch)
        return Device(cast("DeviceType", placed.type), placed.index)  # torch names cuda/cpu/mps

    @contextlib.contextmanager
    def _request(self, request_id: str, work: str) -> Iterator[list[GpuMemory]]:
        """The request's residency scopes and pure cuts, for the function `work`. Tensor ownership
        determines lifetime; its recorded allocator figures are process-wide, not exact per-request
        allocations."""
        host, rows = self.host, list[GpuMemory]()
        if host.memory is None or host.execution is None:
            yield rows
            return
        request: MemoryRequest | None = None
        cuda = host.memory.cuda
        device = host.memory.device.index if cuda else None
        peak: int | None = None
        try:
            with (
                host.memory.request(request_id, work=work) as request,
                host.execution.serving(request),
            ):
                host.requests[request_id] = request
                try:
                    yield rows
                finally:
                    del host.requests[request_id]
                    peak = accel.allocator_peak(host.memory, request_id)  # read while open
        finally:
            if request is not None:
                gpu = _gpu_numbers(self.world)[self.rank] if cuda else -1
                rows.append(host.execution.record(request, gpu, device, self._store(), peak))

    def _quiescent(self) -> bool:
        """No author computation may still mutate GPU or output state when a terminal is
        recorded. The execution stream includes every explicitly joined consumer."""
        return accel.streams_idle(self.torch, self.device_kind, stream=self.host.execution_stream)  # type: ignore[arg-type]  # torch is imported before a request reaches here

    def map(self, command: Map) -> Reply:
        """TensorD's warming: one loaded construction's models at `command.level`, on every GPU
        of a group; the on-demand ones `command.build` names built first, as a call's first read
        of each would build them (cl-1123: a predicted request's, so its first step builds
        nothing), and its LoRAs merged ahead (`Backend.merge_ahead`): a call that comes meanwhile
        waits for this command, as for any process-wide one, and merges nothing again. A
        TensorFS whose `Map` names none builds none."""
        if self.poisoned:
            return {"ok": False, "code": "poisoned_generation", "detail": self.poisoned}
        child = self.constructions.get(command.construction)
        if child is None:
            return self._refusal(
                "construction_not_loaded", f"{command.construction!r} is not loaded"
            )
        group = self.group if self.rank == 0 else None
        try:
            if group is not None:
                group.broadcast(commands.encode(command))
            for parameter in getattr(command, "build", ()):
                if isinstance(proxy := child.models.get(parameter), _OnDemand):
                    proxy._cozy_build()
            if self.memory is not None:
                members = [m for m in child.model_executors or [child] if m.backend is not None]
                # Its LoRAs merged first, at any level, the merged pages to disk (cl-1318).
                for member in members:
                    for merged in cast("Backend", member.backend).merge_ahead():
                        merged["level"] = command.level
                        print(f"[merge] ahead {json.dumps(merged)}", file=sys.stderr, flush=True)
                if command.level == "ram":
                    if self.memory.pages is not None:
                        self.memory.pages.flush()  # what it merged reaches the disk before its pages go
                    # Map is ordered after every preceding invocation. Join its remaining
                    # consumer streams before retiring owners and returning allocator storage.
                    accel.drain(self.torch, self.device_kind)  # type: ignore[arg-type]  # torch is imported before a request reaches here
                    # Every slot's decoders, graphs and holds go before any model leaves: a
                    # language model's engine retains its drafter's weights too, and Klein's
                    # drafter slot maps before its upsampler, so an idle Klein refused every
                    # offload and a running call beside it ran out of memory (0.36.0 gate).
                    self._release_programs([child])
                for member in members:
                    for model in cast("Backend", member.backend).models.values():  # filtered
                        self.memory.load(model.module, command.level)
                if command.level == "ram":
                    self.memory.release_host()
            for reply in group.collect("map") if group is not None else ():
                if not reply.get("ok"):
                    raise GroupRefusal(
                        f"a follower refused to map: {reply.get('code')}: "
                        f"{reply.get('detail', '')}"[:600],
                        code="group_broken",
                    )
        except GroupRefusal as exc:
            return self._group_refusal(exc, closing=False)
        return {"ok": True}

    def process_incarnations(self) -> list[Reply]:
        """The actual rank births, including a follower that vanished before this probe."""
        ranks = [(self.rank, os.getpid())]
        if self.group is not None:
            ranks.extend((follower.rank, follower.pid) for follower in self.group.followers)
        rows: list[Reply] = []
        for rank, pid in ranks:
            row: Reply = {"rank": rank, "pid": pid, "started_ticks": None}
            with contextlib.suppress(OSError, proctree.ProcessTreeUnsupported):
                row["started_ticks"] = proctree.process_identity(pid).started_ticks
            rows.append(row)
        return rows

    def _device_figures(self) -> dict[str, int]:
        """The card as its allocator and driver see it now. A process with no card (a CPU
        executor, a gloo rank) has none; readers take absent as unknown."""
        if self.torch is None or self.device_kind == "mps":
            return {}
        if not accel.present(self.torch, self.device_kind):
            return {}
        memory = accel.allocation(self.torch, self.device_kind, self.host.memory)
        return {
            "device_free_bytes": memory["driver_free_bytes"],
            "device_total_bytes": memory["driver_total_bytes"],
            "allocator_bytes": memory["allocated_bytes"],
            "reserved_bytes": memory["reserved_bytes"],
        }

    def unsettled(self, target: Executor, exc: Exception, request_id: str) -> Reply:
        """An attempt that raised outside its handler. A CUDA fault is sticky, so the tail's
        first sync raises it again: the process cannot serve another attempt, and the reply
        names the handler's own failure (else this one) and the stage it happened in. Memory
        is capacity: it ends the attempt, never the process, and its facts go with it."""
        later = classify(exc)
        first, stage, record = target.handled.pop(request_id, None) or (later, "", None)
        first = first if first.terminal == "failed" else later
        where = f" in {stage}" if stage else ""
        message = first.message + where
        capacity, quiet = later.code in CAPACITY_CODES, False
        if capacity:
            with contextlib.suppress(Exception):  # a sticky fault raises here: then it is one
                # Calls still in flight own the work the streams still hold.
                quiet = (
                    self._quiescent()
                    if self.torch is not None and not self.in_flight.count
                    else True
                )
        if not quiet:
            self.poisoned = target.poisoned = (
                self.poisoned or target.poisoned or f"{first.code}{where}: {first.message}"[:300]
            )
        return {
            "ok": True,
            "outcome": {
                "terminal": "failed",
                "origin": first.origin,
                "code": first.code,
                "message": ends(message, 2048),
                "fields": list(first.fields),
                "traceback": first.traceback or later.traceback,
            },
            "observations": record.ring.rows() if record is not None else [],
            "quiescent": quiet,
            "poisoned": self.poisoned,
            "outputs": [],
            "frames": [],
        }

    def _settled(self, reply: Reply) -> Reply:
        """An attempt's reply carries the device's after-state, so the worker closes its ledger
        without another round trip; residency and RSS are already in the reply."""
        reply["after"] = {**self._device_figures(), "processes": self.process_incarnations()}
        return reply


#: Telemetry the worker reads as optional: what a reply loses when an author's key reads as
#: a credential (`tel.log(..., token=1)`) and the seam refuses the frame.
_TELEMETRY = ("observations", "execution", "attribution")


def _send_reply(channel: Channel, reply: Reply) -> None:
    """Put ONE reply on the seam. Telemetry never costs a reply its outcome."""
    if isinstance(execution := reply.get("execution"), dict):
        execution["reply_sent_unix_ms"] = round(time.time() * 1000, 1)
    try:
        channel.send(reply)
    except SeamError as exc:
        if exc.code != "credential_at_seam" or not any(key in reply for key in _TELEMETRY):
            raise
        dropped = {f"dropped_{key}_for_credential": 1 for key in _TELEMETRY if key in reply}
        for key in _TELEMETRY:
            reply.pop(key, None)
        caps = cast("dict[str, int]", reply.get("observation_caps") or {})  # dropped-row counts
        reply["observation_caps"] = {**caps, **dropped}
        channel.send(reply)


def _serialize_result(
    envelope: InvocationResult | None, spool: Path
) -> tuple[Reply | None, list[Reply], int]:
    """Serialize the typed result EXACTLY ONCE, before its types are lost.

    msgspec encodes the whole annotated result struct — nested structs, lists and all — in
    one pass, so nothing is stringified on the way out and a nested typed value survives as
    a typed value. Files are the one thing that cannot go on the wire as themselves: the
    hook replaces each with its MANIFEST ROW (`asset_ref`, kind, media type — and digest and
    size once encoded; a frame the post phase still owes carries neither, cr-079), which is
    exactly what `File.row()` already publishes and carries no local path.

    Output identity comes from the result's own FIELD PATH (`image`, `pair.thumb`,
    `frames.0`) — a stable name the RecordOwner can grant against. It is never a list index
    into the grant: two outputs arriving in a different order must still land in their own
    destinations, and position cannot express that.

    Returns `(result_ref, outputs, oversize_bytes)`. The BYTES land in the attempt spool the
    worker brokers and only their digest and length ride the reply. `oversize_bytes` is
    non-zero when the canonical result exceeds the 4 MiB inline door, which cr-007 REFUSES
    rather than papering over with a receipt for bytes nobody wrote.
    """
    if envelope is None:
        return None, [], 0

    def hook(value: object) -> object:
        if isinstance(value, (File, Tree)):
            row = value.row()
            return {"asset_ref": row.pop("ref"), **row}
        if isinstance(value, References):
            return value.wire()
        raise TypeError(f"{type(value).__name__} has no wire spelling in a result")

    document = json.loads(msgspec.json.encode(envelope.result, enc_hook=hook))
    assert isinstance(document, dict)
    outputs = sorted(_assets_at(document, ""), key=lambda row: str(row["output_id"]))
    data = canonical.write_application(document)
    if len(data) > INLINE_RESULT_MAX:
        return None, [], len(data)
    (spool / RESULT_DOCUMENT).write_bytes(data)
    return (
        {"digest": "sha256:" + hashlib.sha256(data).hexdigest(), "length": len(data)},
        outputs,
        0,
    )


def _assets_at(node: object, path: str) -> list[Reply]:
    """Every file node in the serialized result, with the field path that names it."""
    found: list[Reply] = []
    if isinstance(node, dict):
        if "asset_ref" in node:
            return [{"output_id": path, **node}]
        for key, value in node.items():
            found += _assets_at(value, f"{path}.{key}" if path else str(key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            found += _assets_at(value, f"{path}.{index}" if path else str(index))
    return found


# --------------------------------------------------------------------------- main

#: What a follower rank answers. It has no worker: rank 0 is its whole control plane.
_FOLLOWER_COMMANDS = frozenset(
    {
        "hello",
        "start",
        "join",
        "form",
        "load",
        "map",
        "run",
        "attention",
        "kernels",
        "shutdown",
    }
)


def answer(executor: Executor, frame: Frame) -> Frame | None:
    """One command's reply as this GPU's process answers it; None is `shutdown`."""
    name = str(frame.get("cmd", ""))
    if executor.rank > 0 and name not in _FOLLOWER_COMMANDS:
        return {
            "ok": False,
            "code": "follower_command_unsupported",
            "detail": f"{_gpu(executor.rank)} answers {sorted(_FOLLOWER_COMMANDS)}, not {name!r}",
        }
    if name == "run":
        # A follower's part of GPU 0's attempt, with the kernels the group serves from it.
        with request_path.serving():
            # The frame's kernels are names, as rank 0 sent them.
            began = kernel_ready.boundary(cast("Iterable[str]", frame.get("kernels") or ()))
            reply = executor.run(frame)
        return {**reply, "kernels": kernel_ready.pending(), "began": began}
    if name not in commands.NAMES:
        return {"ok": False, "code": "unknown_command", "detail": name}
    if name == "hello" and "transport_challenge" in frame:
        challenge = frame["transport_challenge"]
        if not isinstance(challenge, str) or len(challenge) != 64 or any(c not in "0123456789abcdef" for c in challenge):
            raise SeamError("seam_descriptor", "invalid inherited transport challenge")
        return {**executor.hello(), "transport_challenge": challenge}
    command, forwarded = commands.decode(frame)
    if isinstance(command, Shutdown):
        return None
    reply = executor.handle(command, forwarded)
    if name == "load" and executor.rank:  # what it opened loading: the group may serve it at once
        kernel_ready.settle()
        reply["kernels"] = kernel_ready.pending()
    return reply


#: The commands whose refusals carry the raising traceback to the worker.
_TRACED_COMMANDS = frozenset({"start", "load", "join", "form"})

#: A follower's refusal codes rank 0 relays as-is; any other refusal is the group not
#: forming, named with the follower's own detail.
_GROUP_CODES = frozenset({"gpu_divergence", "context_parallel_unavailable", "group_broken"})


def _remember_distributions() -> None:
    """Diffusers and Transformers each map every package to its distribution at import by
    walking every installed file's RECORD (~0.3 s apiece in the H3 environment, run 1516). A
    sealed installation cannot change under a live executor, so the second walk reads the
    first; each caller still gets its own copy."""
    walk = functools.cache(importlib.metadata.packages_distributions)
    importlib.metadata.packages_distributions = lambda: {k: list(v) for k, v in walk().items()}


def main(argv: list[str] | None = None) -> int:
    faulthandler.enable(all_threads=True)
    crash.install()  # ahead of faulthandler: native stacks beside its Python ones (cr-275)
    if hasattr(signal, "SIGUSR1"):  # every thread's Python stack to stderr, the process lives on
        faulthandler.register(signal.SIGUSR1, all_threads=True, chain=False)
    parser = argparse.ArgumentParser(description="cozy-runtime device executor")
    transport = parser.add_mutually_exclusive_group()
    transport.add_argument("--socket", default="")
    transport.add_argument("--socket-fd", type=int, default=-1)
    parser.add_argument("--transport-capabilities", action="store_true")
    parser.add_argument("--root", default="")
    # A FOLLOWER RANK (cr-068): the same program, told its rank, its world, the inherited
    # seam fd to rank 0 and rank 0's pid. It never has a worker socket of its own.
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--rank-fd", type=int, default=-1)
    parser.add_argument("--leader", type=int, default=0)
    args = parser.parse_args(argv)
    if args.transport_capabilities:
        # Semantic feature probe, carrying no model, project or authored invocation bytes.
        print(json.dumps({"inherited_local_stream": sys.platform == "linux", "transport_challenge": True}))
        return 0
    if not args.root:
        parser.error("--root is required")
    if args.rank > 0:
        if args.rank_fd < 0 or args.world <= args.rank or not args.leader:
            parser.error("a follower rank needs --rank-fd, --world > rank and --leader")
        if os.getppid() != args.leader:
            # pdeathsig was armed before exec and covers FUTURE deaths only; an already
            # orphaned follower never becomes a rank.
            return int(Exit.structural)
    elif not args.socket and args.socket_fd < 3:
        parser.error("rank 0 requires --socket or an inherited --socket-fd >= 3")
    if not proctree.PARENT_DEATH_SURVIVES_EXEC:
        # The trampoline's exec ended its guard (darwin): this process watches its parent.
        expected = os.getppid()
        proctree.arm_parent_death()
        if os.getppid() != expected:
            return int(Exit.structural)

    # Before any package is imported: whatever keeps `sys.stdout` or `sys.stderr` keeps the router.
    call_scope.install()
    _capture_seal()
    _remember_distributions()
    declared_recipes.install(run_recipe)
    kernel_cache.configure(kernel_cache.from_sealed(_SEALED))
    # cr-042: the executor's ONE network fence, installed BEFORE the seam dials so the
    # AF_UNIX exemption is exercised on every boot rather than asserted. It refuses
    # Python-level egress from package code; it is not a kernel bound and
    # `sandbox.refuse_network` says exactly which adversary that leaves.
    sandbox.refuse_network(
        "a package can't use the network while it runs: take what it needs as an input file",
        allow_unix_seam=True,
        also=contract.AUDITED,
        judge=contract.audit,
    )
    if args.rank == 0 and args.socket_fd >= 3:
        # The native worker pins this reviewed descriptor across exec. Pair credentials name
        # its creating parent, not the child: validate that creator and let the worker prove
        # the exact spawned Birth through Hello on the unforgeable inherited endpoint.
        inherited = socket.socket(fileno=args.socket_fd)
        if inherited.family != socket.AF_UNIX or inherited.type != socket.SOCK_STREAM:
            raise SeamError("seam_descriptor", "the inherited worker channel is not a local stream")
        if sys.platform != "linux" or not hasattr(socket, "SO_PEERCRED"):
            raise SeamError("seam_transport_unsupported", "inherited project transport requires Linux")
        import struct
        peer, uid, _ = struct.unpack("3i", inherited.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
        if peer != os.getppid() or uid != os.geteuid():
            raise SeamError("seam_descriptor", "the inherited worker channel has another creator")
        channel = Channel(inherited)
    else:
        channel = connect(args.socket) if args.rank == 0 else Channel(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM, fileno=args.rank_fd))
    executor = Executor(
        channel,
        Path(args.root),
        fill_forensics_dir=_SEALED.get(child_env.FILL_FORENSICS_DIR, "").strip(),
        rank=args.rank,
        world=args.world,
    )
    return serve(executor, channel)


def _compiling(channel: Channel, state: kernel_compile.State) -> None:
    """A wait on a compiling kernel, told to the machine as the waiting call's stage."""
    _waiting(channel, f"waiting for {state.kernel} compile", state.progress)


def _waiting(channel: Channel, what: str, fraction: float | None = None) -> None:
    """A wait, told to the machine as the waiting call's stage ("": the executor's, outside
    every call)."""
    with contextlib.suppress(SeamError):
        channel.send(
            {
                "event": "progress",
                "request_id": _CALL.get(),
                "kind": "progress",
                "stage": what,
                "stage_fraction": fraction,
                "advance": 0,
            }
        )


#: Commands of one call: served on the executor's pool, side by side with other calls.
_CALL_COMMANDS = frozenset({"prepare_request", "invoke"})
#: The idle holder's name, as a command waiting for it is told.
_IDLE_WORK = "idle work"
#: A call's wait for idle work to give the order back at least this long is request-path
#: blocking (the release gate fails it): idle work yields at its next op with two ops left on
#: the device, or after one store window's read or one page's registration.
IDLE_BLOCKING_MS = 100.0
#: call -> ms its commands waited for idle work, until its run's record takes it (`_Order.turn`);
#: on a follower "", until its request's end hands it to rank 0's record
IDLE_WAITED: dict[str, float] = {}
#: call -> the idle work its longest wait was on (`_Order.stage`), for its record
IDLE_STAGE: dict[str, tuple[float, str]] = {}


class _Order:
    """Commands in the order they came: a call's run side by side, and a process-wide one
    alone, after every command before it and before every command after it. One waiting for
    its turn is told what it waits on. Idle work holds it as a process-wide command does (`idle`),
    and every call's wait for it goes into the call's record (`IDLE_WAITED`): the one place each
    kind of idle work is measured."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        #: ticket -> whether it runs alone and what it is, until its command is answered
        self._open: dict[int, tuple[bool, str]] = {}
        self._next = 0
        #: commands answered so far: an idle period follows each (`idle`)
        self.answered = 0
        #: the idle holder's ticket while it holds the order, and when each command since came
        self._idle: int | None = None
        #: what the idle holder does now (`stage`), and each command's arrival and the work then
        self._stage = _IDLE_WORK
        self._arrived: dict[int, tuple[float, str]] = {}
        #: ticket -> ms it waited for the idle holder, and on what
        self._waited: dict[int, tuple[float, str]] = {}
        self._noted()

    def _noted(self) -> None:
        """What this process answers now, for a fatal signal's record (`crash.note`). The lock is
        held."""
        tickets = self._open.items()
        crash.note(", ".join(self._stage if t == self._idle else what for t, (_, what) in tickets))

    def ticket(self, alone: bool, what: str) -> int:
        with self._changed:
            self._next += 1
            self._open[self._next] = (alone, what)
            if self._idle is not None:
                self._arrived[self._next] = (time.perf_counter(), self._stage)
            self._noted()
            return self._next

    def stage(self, what: str) -> None:
        """The idle holder moves on to `what`: a command arriving now waits on it."""
        with self._changed:
            self._stage = what
            self._noted()

    def first(self, ticket: int) -> bool:
        with self._changed:
            return min(self._open) == ticket

    @contextlib.contextmanager
    def turn(self, ticket: int) -> Iterator[None]:
        with self._changed:
            alone = self._open[ticket][0]
            request_path.wait(
                self._changed,
                lambda: (
                    min(self._open) == ticket
                    if alone
                    else not any(a for t, (a, _) in self._open.items() if t < ticket)
                ),
                lambda: next(
                    (what for t, (a, what) in self._open.items() if t < ticket and (alone or a)),
                    "",
                ),
            )
            waited, on = self._waited.pop(ticket, (0.0, ""))
        if waited:  # a follower's commands are in no call: its request's end takes them ("")
            call = _CALL.get()
            IDLE_WAITED[call] = IDLE_WAITED.get(call, 0.0) + waited
            if waited > IDLE_STAGE.get(call, (0.0, ""))[0]:
                IDLE_STAGE[call] = (waited, on)
        try:
            yield
        finally:
            with self._changed:
                del self._open[ticket]
                self.answered += 1
                self._noted()
                self._changed.notify_all()

    @contextlib.contextmanager
    def idle(self, answered: int, ready: Callable[[], bool]) -> Iterator[int]:
        """Once no command is open, one was answered since `answered` and `ready()`: the order
        held as a process-wide command holds it, so a command arriving waits for the holder to
        give it back (`waiting`). Yields the answered count."""
        with self._changed:
            self._changed.wait_for(lambda: not self._open and self.answered != answered and ready())
            self._next += 1
            ticket, answered = self._next, self.answered
            self._open[ticket] = (True, _IDLE_WORK)
            self._idle = ticket
            self._noted()
        try:
            yield answered
        finally:
            with self._changed:
                del self._open[ticket]
                self._idle = None
                self._noted()
                now = time.perf_counter()
                for came, (at, on) in self._arrived.items():
                    self._waited[came] = ((now - at) * 1e3, on)
                self._arrived.clear()
                self._stage = _IDLE_WORK
                self._changed.notify_all()

    def holders(self) -> list[str]:
        """What holds or waits for the command order now."""
        with self._changed:
            return [what for _, what in self._open.values()]

    def waiting(self) -> bool:
        """A command arrived beside the idle holder."""
        return len(self._open) > 1

    def wake(self) -> None:
        """Something an idle period waits on changed outside a command (`Executor._discard`)."""
        with self._changed:
            self._changed.notify_all()


def _retire(why: str) -> NoReturn:
    """A fault no request caused ends this process at once. The next request finds the executor
    gone before it entered and goes to a fresh one (TensorD's `run_on`)."""
    print(why[:300], file=sys.stderr, flush=True)
    os._exit(1)


def _idle(executor: Executor, order: _Order) -> None:
    """Graphs record and host pages pin off the request path (`graphs.capture_idle`,
    `Memory.pin_idle`): after a command is answered, while no other is open and no follower's
    request is: its request spans rank 0's commands, and an idle period between them registered
    and read host pages inside the call. One arriving makes
    either yield at its next op or stored part, and its wait goes into its call's record
    (`IDLE_WAITED`). A device fault there retires this process at once (`_retire`)."""
    answered = 0

    def pins() -> bool:
        return executor.host.memory is not None and executor.host.memory.host_pending()

    def ready() -> bool:
        return (bool(graphs.IDLE.jobs) or pins()) and not executor.awaiting_invoke()

    while not executor.poisoned:  # a faulted device takes no idle work: the machine ends it
        with order.idle(answered, ready) as answered, executor._execution_context():
            if executor.poisoned:
                return  # type: ignore[unreachable]  # another thread may poison it in the loop
            try:
                order.stage("idle graph capture")
                graphs.capture_idle(order.waiting)
                if (memory := executor.host.memory) is not None and memory.host_pending():
                    order.stage("idle host page pin")
                    memory.pin_idle(order.waiting)
            except Exception as exc:
                traceback.print_exc()
                if fault(exc) in (Fault.STICKY, Fault.DEVICE):
                    _retire(f"device fault at idle: {exc}")
                row: WarningRow = (
                    "idle work failed: graphs or host pages stay unbuilt",
                    {"reason": type(exc).__name__},
                )
                if row not in WARNINGS:
                    WARNINGS.append(row)


def serve(executor: Executor, channel: Channel) -> int:
    """Answer commands until the machine shuts this executor down or its seam ends. This thread
    keeps reading, so a `cancel` sent during a long command (a Load streaming its
    weights) is taken at once: after the device Start every command runs on the pool in its
    turn. Before it the process stays single-threaded and forkable: Start and Fork run here,
    as does any other command that is first and not a call's."""
    kernel_compile.waiting = functools.partial(_compiling, channel)
    request_path.told = functools.partial(_waiting, channel)
    _phases.command = functools.partial(_command_teller, channel)
    # Runtime-owned workers, none before the first is needed.
    pool = ThreadPoolExecutor(CALLS_IN_FLIGHT, "call", initializer=_call_thread)
    order = executor.order = _Order()
    idle = False
    while True:
        if not idle and executor.started:
            # After the device Start: a live thread in an import-only executor refuses its forks.
            threading.Thread(
                target=_idle, args=(executor, order), name="graphs-idle", daemon=True
            ).start()
            idle = True
        try:
            frame = executor.mux.command()
        except SeamError:
            return int(Exit.unavailable)
        if frame is None:
            return int(Exit.ok)
        name = str(frame.get("cmd", ""))
        if executor.rank > 0:  # a follower answers its GPU 0, one command at a time
            with order.turn(order.ticket(True, name)):  # an idle period follows, outside a request
                reply = _reply(executor, frame)
            if reply is None:
                return _shut(executor, channel)
            _send_reply(channel, reply)
            continue
        call = name in _CALL_COMMANDS
        ticket = order.ticket(not call, f"run {frame.get('request_id', '')}" if call else name)
        if executor.started or call or not order.first(ticket):
            pool.submit(contextvars.Context().run, _serve, executor, frame, order.turn(ticket))
            continue
        with order.turn(ticket):
            reply = _reply(executor, frame)
        if reply is None:
            return _shut(executor, channel)
        _send_reply(channel, reply)


def _call_thread() -> None:
    """A call pool thread, named `call_<n>` in the kernel too: TensorD's hang watch tells the call's
    own threads from the rest by it (cl-977)."""
    _watchers.native_name(threading.current_thread().name)
    crash.arm()


def _shut(executor: Executor, channel: Channel) -> int:
    with executor._execution_context():
        if executor.host.execution_stream is not None:
            accel.drain(executor.torch, executor.device_kind)  # type: ignore[arg-type]  # torch is imported before a request reaches here
        if executor.group is not None:
            executor.group.close()
    channel.send({"reply": "shutdown", "ok": True})
    return int(Exit.ok)


def _serve(executor: Executor, frame: Frame, turn: contextlib.AbstractContextManager[None]) -> None:
    """One command on a pool worker, in its turn. A BaseException, or a reply the seam would
    not take, ends the process, as either did when commands ran on the main thread; so does a
    `shutdown` that waited here for the calls before it, once answered."""
    call = str(frame.get("request_id", "")) if frame.get("cmd") in _CALL_COMMANDS | {"map"} else ""
    try:
        _CALL.set(call)  # its wait for its turn is told as its own
        with turn:
            reply = _reply(executor, frame)
            if reply is None:
                code = _shut(executor, executor.channel)
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(code)
            if frame.get("cmd") in {"invoke", "map"} and call:
                executor.mux.forget(call)
            _send_reply(executor.channel, {**reply, "request_id": call} if call else reply)
    except BaseException as exc:
        if call in _TOLD:  # its traceback is in its own log (`Executor._call`)
            print(f"call {call} ended this executor: {type(exc).__name__}", file=sys.stderr)
        else:
            traceback.print_exc()
        sys.stderr.flush()
        os._exit(exc.code if isinstance(exc, SystemExit) and isinstance(exc.code, int) else 1)


def _reply(executor: Executor, frame: Frame) -> Frame | None:
    """One command's reply, its faults included; None is `shutdown`."""
    name = str(frame.get("cmd", ""))
    if executor.group is not None and executor.group.broken and not executor.poisoned:
        # A FOLLOWER DIED BETWEEN COMMANDS (cr-068): the group is one executor, so this
        # process is poisoned before it answers anything, and the worker's next
        # command reads `poisoned_generation` and rebuilds the whole cgroup.
        executor.poisoned = f"group: {executor.group.broken}"[:200]
    tells = executor.rank == 0 and (
        executor.started or (name == "start" and not frame.get("import_only"))
    )
    told = _TELLS.set(tells)
    try:
        with executor._execution_context():
            reply = answer(executor, frame)
        if reply is None:
            return None
    except (msgspec.ValidationError, Malformed) as exc:
        reply = {"ok": False, "code": "command_malformed", "detail": str(exc)[:1024]}
    except Exception as exc:  # the executor reports its own faults; it never hides one
        outcome: Outcome = classify(exc)
        reply = {
            "ok": False,
            "code": outcome.code,
            "detail": f"{type(exc).__name__}: {exc}"[:1024],
            "terminal": outcome.terminal,
            "origin": outcome.origin,
        }
        if name in _TRACED_COMMANDS:
            reply["traceback"] = prepare_diagnostics.exception_trace(exc)
    finally:
        _TELLS.reset(told)
    reply["reply"] = name
    return reply


if __name__ == "__main__":
    raise SystemExit(main())
