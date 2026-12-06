"""CUDA graphs of whole components over retained virtual addresses.

Kernel choice is shipped. Runtime prepares memory, captures process-local addresses and
replays; it neither times competing paths nor compiles kernels. A component's region is its
root call; nothing inside a root is a region, so a streamed component runs as written. A root
has one graph per signature: the path its call takes, keyed by its inputs' layout, the values
of the attributes its package declares steer its forward (`Model.__graph_keys__`), its modules'
classes and hooks, the LoRA overlays its hooks arm, the plain context variables a package set,
and the Runtime's choices (the kernels serving, `LANDED`; the attention layout's band). A
graph also holds the module attributes its capture read (`_reading`): it replays only while
each still has the value it had, so one path may keep a few graphs, one per such state. A
signature's first call runs as written and measures its working memory (`_first`); its next
records in the call (`_capture_call`) when its pool fits beside its loop's weights
(`_over_card`) and the request's capture work stays within its share (`_Budget`): the graph
replays once on that call's inputs, the call runs as written and serves, and the graph is kept
when the two match bit for bit (outputs, the inputs it writes and the state it writes outside
the call); every later call replays. Every path records, whatever it would save: a
device-bound call replays as fast as it runs. What the capture reads outside its inputs, pool
and weights (`observe`) must still be there at each replay, or the graph goes and the call
records again. Recording changes no state of the model, and records the call as written: a
library that asks whether the stream is capturing hears no (`_CAPTURE_CHECKS`), and a value the
call reads from the device is answered with the one its call as written read, which each replay
checks again (`observe.reads`, `_Recording.values`). An idle period records a short
signature its call could not (no room, a kernel building, its request's share spent), under
its call's context (`capture_idle`), as the backup.
Every graph has its own static buffers in its region's capture pool (`domain`), opened only for
a capture that may keep it. A cached binding owns virtual addresses only; its physical lease
covers preparation through output copies, and a completion event orders reuse across streams.
"""

from __future__ import annotations

import contextvars
import enum
import functools
import gc
import itertools
import math
import sys
import threading
import time
import types
import weakref
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, cast

import tensorfs.varena.torch as vt
from tensorfs import varena

from cozy_runtime.accel import lora, stepcache
from cozy_runtime.accel.attention import (
    AttentionLayout,
    AttentionProducer,
    active_attention_layout,
    attention_scope,
    producer_sites,
)
from cozy_runtime.author import _request_path as request_path
from cozy_runtime.author._context import CURRENT
from cozy_runtime.author._context import device as placed_device
from cozy_runtime.author._errors import (
    CAPTURE_ERRORS,
    Fault,
    OutputError,
    fault,
    is_capacity,
    unwind,
)
from cozy_runtime.author._model import LANDED, PLACED, WARNINGS, Building, Yielded, recovered
from cozy_runtime.graphs import domain, observe
from cozy_runtime.internal import attention_ulysses, kernel_ready
from cozy_runtime.internal.accel import StaleBinding

if TYPE_CHECKING:
    from types import ModuleType
    from typing import Protocol

    from tensorfs.varena._facts import WorkingStats
    from torch import Tensor
    from torch import device as TorchDevice
    from torch import dtype as TorchDtype
    from torch.cuda import CUDAGraph, Event, Stream
    from torch.nn import Module
    from torch.utils._pytree import TreeSpec

    from cozy_runtime.author._model import Residency, WarningRow
    from cozy_runtime.internal.attention_ulysses import Seen
    from cozy_runtime.internal.residency import Binding, Memory, Placeholder

    class _Call(Protocol):
        """A root's own `__call__`, unbound: the module, then its arguments as written."""

        def __call__(self, module: Module, /, *args: object, **kwargs: object) -> object: ...

    class _Op(Protocol):
        """A torch function a mode intercepts: any operands."""

        def __call__(self, *args: object, **kwargs: object) -> object: ...

    #: a placed component's residency and its name (`PLACED`)
    type _Placed = tuple[Residency, str]
    #: a root call's arguments, as `tree_flatten((args, kwargs))` reads them
    type _Arguments = tuple[tuple[object, ...], dict[str, object]]
    #: a counter snapshot's eager or replayed timing (`_Timing.counts`)
    type _Counts = tuple[int, int, float, float, float]

BYPASS: contextvars.ContextVar[bool] = contextvars.ContextVar("cozy_graphs_bypass", default=False)
#: A dev machine's (`dev = true` in its config.toml, sent in the executor's `Start`): its replays
#: are audited.
AUDIT = False
#: Under `AUDIT`, every this-many-th replay of a region also runs as written from the same state
#: and the two are compared (`_Audit`): a graph that drifts from its call after its one check goes
_AUDIT = 16
#: Set while a region warms up its capture: the regions under it run as written.
_WARMING = contextvars.ContextVar("cozy_graphs_warming", default=False)
#: Library functions that ask whether the stream is capturing, and then run another program than
#: the call as written: while a capture runs a call's Python they answer as the call would
#: (`_as_written`). Transformers' `is_tracing()` counts a capturing stream as tracing, and its
#: masks then always build the causal mask that the call as written skips for SDPA's `is_causal`
#: kernel (`masking_utils._ignore_causal_mask_sdpa`): Anima's text encoder replayed 2.85%
#: (relative L2) from its call (cr-300).
_CAPTURE_CHECKS = (("transformers.utils.import_utils", "is_cuda_stream_capturing"),)
#: Set on a thread while its capture runs a call's Python (`_build`)
_AS_WRITTEN = contextvars.ContextVar("cozy_graphs_as_written", default=False)
#: The idle period recording on this thread (`capture_idle`): each region boundary checks it.
_IDLE: contextvars.ContextVar[_Idle | None] = contextvars.ContextVar("cozy_graphs_idle")
#: an idle job's cleanup (its model's state put back): ops there never yield
_SETTLING: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "cozy_graphs_settling", default=False
)
_PLAIN = (type(None), bool, int, float, str)
#: graph owners beside the regions (the LM engine's decode steps), each its (snapshot, release)
#: of a component root, registered by its module when a package imports it: a Runtime serving no
#: LM never imports Transformers for them (v7: 2.8 s of executor imports)
DECODERS: list[
    tuple[
        Callable[[Module], tuple[dict[str, object], list[domain.Pool], domain.Domain | None]],
        Callable[[Module], None],
    ]
] = []
_SAID: set[str] = set()
#: the isolated request used for idle warm-up and capture observations
IDLE_REQUEST = "graphs-idle"
#: what a run's record counts (`execution.safeguards`): each a recovered failure (`recovered`), said
#: once quietly, never a warning
SAFEGUARDS = {
    "capture_refused": "a CUDA graph was refused at capture",
    "replay_mismatch": "a CUDA graph differed from eager and was discarded",
    "scratch_declined": "a CUDA graph's pool stays mapped while idle",
    "no_room": "a kept CUDA graph had no room and ran eagerly",
}


def say(key: str, line: str) -> None:
    if key not in _SAID:
        _SAID.add(key)
        print(line, file=sys.stderr)


def safeguard(code: str, why: str) -> None:
    """One for this attempt's record, or the next attempt's when raised at idle."""
    WARNINGS.append(recovered(SAFEGUARDS[code], code=code, why=why.splitlines()[0][:600]))


def no_room(device: int, what: str, need: int, error: BaseException) -> str:
    """Why there was no room (varena refused it, or an allocation failed), for the record."""
    room = vt.room(device)

    def gib(n: int) -> str:
        return f"{n / (1 << 30):.1f} GiB"

    need = need or getattr(error, "requested_bytes", 0)
    stats = vt.stats(device)
    pools, cache = stats.get("pools_bytes", 0), stats.get("cache_mapped_bytes", 0)
    return (
        f"{what} {f'needs {gib(need)}' if need else 'found no room'} beside "
        f"{gib(room['working_live'])} live and {gib(room['pinned'])} of weights in use, of "
        f"{gib(room['capacity'])}; {gib(room['weights_resident'] - room['pinned'])} of other "
        f"weights, {gib(pools)} of graph pools, {gib(cache)} of cache, {gib(room['free'])} free "
        f"({error})"
    )


def safeguards(warnings: list[WarningRow]) -> dict[str, list[str]]:
    """An attempt's reasons, by `SAFEGUARDS` code."""
    found: dict[str, list[str]] = {}
    for _, fields in warnings:
        if fields.get("code") in SAFEGUARDS:
            found.setdefault(cast("str", fields["code"]), []).append(str(fields["why"]))
    return found


class Finite:
    """Latents checked in passing: a step's sums go to pinned host memory as they are made, behind
    an event, and the next step reads them there, so the host is at most a step ahead and waits on
    no step it just sent, only on the copy of the one before. A non-finite step fails the call a
    step later at worst; `last` reads the last step's. A sum holds no tensor of latents' size and
    carries any NaN or infinity to its end. A native loop's reads are unordered with its steps,
    which only write finite values over finite ones. A tensor not finite on entry is not latents
    yet (SDXL's `image`, which `after` fills): its entry sum is read with the first step's."""

    #: the last step's queued sums
    sums: tuple[Tensor, Event | None] | None

    def __init__(self, torch: ModuleType, tensors: tuple[Tensor, ...] = ()) -> None:
        self.torch = torch
        self.tensors = tuple(t for t in tensors if t.is_floating_point())
        self.entry, self.sums = self._queue(self.tensors), None
        self.kept: tuple[bool, ...] | None = None

    def _queue(self, tensors: tuple[Tensor, ...]) -> tuple[Tensor, Event | None] | None:
        """Their sums, on the host once the event says so (None off CUDA: read at once)."""
        if not tensors:
            return None
        torch = self.torch
        sums = torch.stack([tensor.sum(dtype=torch.float32) for tensor in tensors])
        if not sums.is_cuda:
            return sums, None
        host = torch.empty(sums.shape, dtype=torch.float32, pin_memory=True)
        host.copy_(sums, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        return host, event

    @staticmethod
    def _read(queued: tuple[Tensor, Event | None] | None) -> list[float]:
        if queued is None:
            return []
        values, event = queued
        if event is not None:
            event.synchronize()
        return cast("list[float]", values.tolist())  # cast: a 1-D float32 tensor's

    def _sound(self, queued: tuple[Tensor, Event | None] | None, latents: bool = True) -> bool:
        found = self._read(queued)
        if latents:
            if self.kept is None:
                self.kept = tuple(math.isfinite(value) for value in self._read(self.entry))
            found = [value for value, kept in zip(found, self.kept, strict=False) if kept]
        return all(math.isfinite(value) for value in found)

    def step(self, tensors: tuple[Tensor, ...] | None = None) -> bool:
        """Queues the sums of what this step wrote; whether the step before's were finite."""
        queued, self.sums = self.sums, self._queue(self.tensors if tensors is None else tensors)
        return self._sound(queued, latents=tensors is None)

    def last(self) -> bool:
        """After the last step's completion."""
        return self._sound(self.sums) and self._sound(self._queue(self.tensors))


def _same_shaped(
    torch: ModuleType, args: tuple[object, ...], kwargs: dict[str, object], result: object
) -> tuple[Tensor, ...]:
    """A root's float inputs and outputs of one shape: a denoiser's latents and what it returns of
    them. Both: a quantized forward turns NaN into integers, so NaN latents can return finite."""

    def floats(value: object) -> list[Tensor]:
        leaves = torch.utils._pytree.tree_leaves(value)
        return [v for v in leaves if isinstance(v, torch.Tensor) and v.is_floating_point() and v.dim()]

    inputs, outputs = floats((args, kwargs)), floats(result)
    shared = {tuple(t.shape) for t in inputs} & {tuple(t.shape) for t in outputs}
    return tuple(tensor for tensor in (*inputs, *outputs) if tuple(tensor.shape) in shared)


@contextmanager
def _measured(device: int) -> Iterator[list[int]]:
    """The working peak varena charged what runs inside, once it ran: none where another
    observation owns the device."""
    peak: list[int] = []
    try:
        token = vt.phase_enter(device, None, mode="preparation")
    except vt.PhaseOverlapError:
        yield peak
        return
    ran = False
    try:
        yield peak
        ran = True
    finally:
        record = vt.phase_leave(device, token, completed=ran)
    if ran and record.get("peak_bytes") is not None:
        peak.append(int(record["peak_bytes"]))


def close_pool(pool: domain.Pool, device: int) -> None:
    """A pool none of its owner's graphs use any more, told varena (`vt.pool_close`): its pages
    go at the next reclaim."""
    vt.pool_close(pool.handle, device)


def _as_written() -> None:
    """Each loaded library's capture check (`_CAPTURE_CHECKS`) answers False on a thread whose
    capture runs a call's Python, and as before everywhere else. Torch's and the Runtime's own
    checks still see the capture: theirs keep a recording possible (no kernel load, no sync)."""
    for name, attribute in _CAPTURE_CHECKS:
        library = sys.modules.get(name)
        check = getattr(library, attribute, None)
        if check is None or getattr(check, "_cozy_as_written", False):
            continue

        def answered(check: Callable[[], bool] = check) -> bool:
            return not _AS_WRITTEN.get() and check()

        answered._cozy_as_written = True  # type: ignore[attr-defined]  # marks it installed
        setattr(library, attribute, answered)


class _Diverged(Exception):
    """A replay read a value from the device other than its capture's: the call as written takes
    another path for these inputs."""


@request_path.forbid("cuda graph capture")
def capture(
    torch: ModuleType,
    step: Callable[[], object],
    pool: domain.Pool,
    owner: domain.Domain,
    reserve: int,
    *,
    alone: bool,
    fits: Callable[[int], str] | None = None,
    keep_graph: bool = False,
    on_retry: Callable[[], None] | None = None,
) -> tuple[CUDAGraph | None, str]:
    """Record a pure computation into Varena's capture pool, `reserve` bytes of it prepared first:
    refused there (`varena.Exhausted`), nothing is captured. `fits(bytes)` says why a pool of that
    size can't sit beside its graph's weights ("" when it can): asked of each attempt's reserve
    before it is prepared and of the pool it mapped after, it ends the capture (`_OverCard`), so
    a graph never takes the room its weights need (Paul: the graph rung only when the measured
    weights and pool fit, never forcing paging).

    `reserve` is a guess from an eager pass's peak, which sizes no layout in one run: the capture
    packs the same blocks there, and a small block left in the hole two freed large ones made has
    the next large one find no run (cr-285: a 16 MiB `repeat_kv` at a 2,048-token window). A
    capture that runs short in its pool records again with room for the block it lacked too
    (`vt.pool_short`), until it fits or that room is refused: it never ends short while the card
    has room. `alone`: the pool holds none of its owner's graphs, so a new one takes the short
    one's place. `pool.prepared` is what the last attempt was prepared with. An allocation the
    capture finds no room for outside its pool fails it, as a device fault does.

    Bindings and outputs remain caller-owned; `step` runs again after a short attempt.
    `keep_graph`: the graph keeps its `cudaGraph_t` for a launcher (`domain.cuda_graph`).
    """
    from cozy_runtime.internal.execution.catch import CURRENT as REQUEST

    mapped = -1  # the pool's bytes before this attempt
    while True:
        pool.prepared = reserve
        if fits is not None and (why := fits(reserve)):
            raise _OverCard(why)
        try:
            total = vt.prepare_pool(pool.handle, reserve, owner.device)
            pool.mapped = total
            if fits is not None and (why := fits(total)):
                raise _OverCard(why)
        except BaseException:
            vt.cancel_preparation(pool.handle, owner.device)
            raise
        refused = vt.ooms(owner.device)
        try:
            return _capture(torch, step, pool, owner, reserve, keep_graph)
        except Exception as exc:
            short = 0
            if is_capacity(exc) and not isinstance(exc, varena.Exhausted):
                short = vt.pool_short(pool.handle, owner.device)
            if not short:
                raise
            unwind(exc)  # its tensors leave the pool before it is prepared again
            if on_retry is not None:
                on_retry()
        if (request := REQUEST.get()) is not None:  # answered here, for the contract's count
            request.regrown += vt.ooms(owner.device) - refused
        if alone:
            close_pool(pool, owner.device)
            pool.handle = torch.cuda.graph_pool_handle()
        elif total == mapped:  # no new run, so the same room: past every run the pool has
            reserve = total
        reserve, mapped = reserve + short, total


def _capture(
    torch: ModuleType,
    step: Callable[[], object],
    pool: domain.Pool,
    owner: domain.Domain,
    reserve: int,
    keep_graph: bool = False,
) -> tuple[CUDAGraph | None, str]:
    """One capture into `pool`, prepared with `reserve`."""
    graph = domain.cuda_graph(keep_graph=keep_graph)
    current: Stream = torch.cuda.current_stream()
    # cast: an initialized domain's streams and events (`Domain.initialize`), as each capture's
    stream, work = cast("Stream", owner.control), cast("Stream", owner.stream)
    stream.wait_stream(current)
    stream.wait_stream(work)
    failure: BaseException | None = None
    try:
        with (
            kernel_ready.recording(),
            torch.utils._python_dispatch._disable_current_modes(),
            vt.graph(graph, pool=pool.handle, stream=stream, reserve_bytes=reserve, primed=(work,)),
        ):
            cast("Event", owner.fork).record(stream)
            work.wait_event(cast("Event", owner.fork))
            with torch.cuda.stream(work):
                try:
                    step()
                finally:
                    cast("Event", owner.join).record(work)
                    stream.wait_event(cast("Event", owner.join))
    except Exception as exc:
        failure = exc
    current.wait_stream(stream)
    current.wait_stream(work)
    if failure is not None:
        vt.cancel_preparation(pool.handle, owner.device)
        try:
            graph.reset()
        except Exception as cleanup:
            if fault(failure) in (Fault.STICKY, Fault.DEVICE):
                failure.add_note(f"discarding its failed capture also failed: {cleanup}")
                raise failure from None
            error = torch.AcceleratorError(
                f"failed capture could not be discarded safely: {cleanup}"
            )
            error.error_code = 999
            raise error from failure
    if isinstance(failure, Building | Yielded | observe.HostRead | _CaptureEscape) or (
        failure is not None and is_capacity(failure)
    ):
        raise failure
    if failure is not None:
        if fault(failure) in (Fault.STICKY, Fault.DEVICE):
            if getattr(failure, "error_code", None) not in CAPTURE_ERRORS:
                raise failure
        why = f"{type(failure).__name__}: {failure}".splitlines()[0][:300]
        unwind(failure)  # release any capture-pool locals held by its traceback frames
        return None, why
    owner.graphs.add(graph)
    return graph, ""


class _Recording:
    """One signature's graph and its static buffers. A replay copies the caller's inputs into
    its static inputs and its static outputs into caller-owned tensors (`output`), so nothing
    of the graph's own memory leaves it."""

    graph: CUDAGraph | None
    pool: domain.Pool | None
    inputs: list[Tensor | None]
    outputs: object

    def __init__(
        self,
        torch: ModuleType,
        graph: CUDAGraph,
        pool: domain.Pool,
        inputs: list[Tensor | None],
        outputs: object,
        layout: object,
        served: Seen,
        owner: domain.Domain,
        observed: observe.Observed,
    ) -> None:
        self.torch, self.graph, self.pool, self.owner = torch, graph, pool, owner
        self.inputs, self.outputs, self.layout = inputs, outputs, layout
        #: what showed memory pressure while it was recorded in its call (`_pressure`): an idle
        #: period records it again on resident weights and keeps the faster replay
        self.pressured = ""
        self.served = [(b, i) for b, impls in served.items() for i in impls]
        self.refused = dict(served.refused)
        self.bands = [(site, band, b) for (site, band), held in served.bands.items() for b in held]
        #: the storages outside the call it reads (`observe`): each must live for it to replay
        self.foreign = observed.foreign
        #: the Bindings of the overlays whose factors it adds per call, held with its own
        #: weights at each replay (`_lease`)
        self.overlays: tuple[Binding, ...] = ()
        #: the retained states it reads, each with the address it read it at: pinned there for
        #: each replay (`_pinned`), or the graph goes
        self.retained: list[tuple[weakref.ref[object], int]] = [
            (weakref.ref(state), int(getattr(state, "ptr", 0)))
            for state in observed.retained.values()
        ]
        #: the static inputs it writes, copied back to the caller's tensors after each replay
        self.arg_writes = sorted(observed.arg_writes)
        #: the foreign views it writes, held only until its check ends (`_capture_call`)
        self.writes = list(observed.writes.values())
        #: each value its capture read from the device: the tensor in its pool, and the value
        #: its call as written read there. A replay that reads another runs as written
        self.values = list(zip(observed.read, observed.answers or (), strict=False))
        #: its capture's host choices, set beside its call's as written when a replay differs
        #: (`_explain`): the ops it ran, the kernels landed, the split levels it took
        self.ops = observed.ops
        self.landed = LANDED[0]
        self.levels = _levels()
        #: its region's attempt count at its last replay: the least recent goes first (`_admit`)
        self.used = 0
        #: the module attributes its capture read (`_reading`): (module, name, value, plain), each
        #: module held weakly: a copy its call made (`rows`' window of a leaf) holds bound weight
        #: views, whose pins would otherwise last as long as the graph (var-030 §9)
        self.reads: tuple[tuple[weakref.ref[Module], str, object, bool], ...] = ()
        #: the region generation its read guards last held at
        self.guarded = -1
        #: its replays in a row that found weights gone and refilled them (`_REFILLS`)
        self.refilled = 0
        #: bytes the last replay copied in and out
        self.copied = 0
        self.done: Event | None = None
        self.stream: Stream | None = None
        self.fenced = True
        # Nothing reads a pool between replays, so the core may take its pages back when idle.
        held = [t for t in inputs if t is not None]
        held += [t for t in torch.utils._pytree.tree_leaves(outputs) if isinstance(t, torch.Tensor)]
        held += [read for read, _ in self.values]
        # An output a forward returns as a view (a reshape, a slice) keeps its base tensor, which
        # shares its storage and is reached only through it: held too, or every such pool stays
        # mapped (43476403923, 43683255718: SDXL, Klein, Qwen-Image-2, Ideogram 4, Krea 2).
        held += [base for t in held if (base := t._base) is not None]
        held = list({id(t): t for t in held}.values())
        self.scratch_declined = False
        try:
            vt.pool_scratch(pool.handle, held, owner.device)
        except (RuntimeError, ValueError) as exc:  # An escaped alias: its pool just stays mapped.
            self.scratch_declined = True
            safeguard("scratch_declined", str(exc))

    def output(self) -> object:
        """Caller-owned outputs, allocated before residency admission or graph launch."""
        torch = self.torch
        return torch.utils._pytree.tree_map(
            lambda v: torch.empty_like(v) if isinstance(v, torch.Tensor) else v, self.outputs
        )

    def live(self) -> bool:
        """Whether every storage outside the call it reads is still the one it captured, and
        every retained state it reads still held."""
        return not any(ref.expired() for ref in self.foreign) and all(
            (state := ref()) is not None and getattr(state, "region", None) is not None
            for ref, _ in self.retained
        )

    def _pinned(self, stream: Stream) -> list[object]:
        """Each retained state it reads, pinned on `stream` for this replay at the address it
        was captured at (refilled first if it was evicted); `StaleBinding` when one moved."""
        uses = []
        for ref, ptr in self.retained:
            state = ref()
            region = getattr(state, "region", None)
            if region is None:
                raise StaleBinding("a retained state it reads has ended")
            use = region.use(stream.cuda_stream)
            if use.tensor.data_ptr() != ptr:
                raise StaleBinding("a retained state it reads moved")
            use.consume_on(stream.cuda_stream)
            uses.append(use)
        return uses

    def __call__(
        self, leaves: Sequence[object], out: object, *, written: list[Tensor] | None = None
    ) -> object:
        """Replays, copying its outputs into `out` and what it wrote into its static inputs
        back into the caller's (the call as written wrote those); with `written`, into that
        list instead (its check, which runs the call as written on the caller's next). Nothing
        of the pool is read once it returns: its pages may go while it is idle."""
        stream: Stream
        torch, stream = self.torch, self.torch.cuda.current_stream()
        if self.done is None:
            self.done = torch.cuda.Event()
            self.done.record(stream)  # instantiate before any replay can be enqueued
        else:
            stream.wait_event(self.done)
        if self.stream is not None and self.stream != stream:
            stream.wait_stream(self.stream)
        self.stream, self.fenced = stream, False
        copied = 0
        held: list[object] = []
        prepared = False
        try:
            held = self._pinned(stream) if self.retained else []
            # cast: a recording is called only until it closes
            pool = cast("domain.Pool", self.pool).handle
            try:
                vt.prepare_pool(pool, 0, self.owner.device)
            except Exception as exc:
                if not is_capacity(exc):
                    raise
                vt.cancel_preparation(pool, self.owner.device)
                # Nothing replayed yet: an idle pool's pages had no room to come back (cr-329)
                raise _PoolShort(no_room(self.owner.device, "its pool", 0, exc)) from None
            prepared = True
            for static, value in zip(self.inputs, leaves, strict=True):
                # Always: a pool's contents need not survive between replays.
                if static is not None:
                    static.copy_(cast("Tensor", value))  # cast: a tensor leaf has a static input
                    copied += static.nbytes
            with self.owner.recovery_blocked(replay=True):
                vt.replay(cast("CUDAGraph", self.graph), stream=stream)
            for backend, implementation in self.served:
                attention_ulysses.record(backend, implementation)
            for (why, took), calls in self.refused.items():
                attention_ulysses.refused(why, calls, took)
            for site, band, backend in self.bands:
                attention_ulysses.banded(site, band, backend)
            source = torch.utils._pytree.tree_leaves(self.outputs)
            for dst, src in zip(torch.utils._pytree.tree_leaves(out), source, strict=True):
                if isinstance(src, torch.Tensor):
                    dst.copy_(src)
                    copied += src.nbytes
            for index in self.arg_writes:
                static = cast("Tensor", self.inputs[index])  # cast: a written leaf is a tensor
                if written is None:
                    cast("Tensor", leaves[index]).copy_(static)
                else:
                    written.append(static.clone())
                copied += static.nbytes
            for at, (read, value) in enumerate(self.values):
                # The call as written reads it too (a sync there as here); another value means it
                # takes another path for these inputs. Such a graph writes nothing outside `out`.
                if (now := read.item()) != value:
                    raise _Diverged(f"value {at + 1} it reads from the device is {now}, was {value}")
            return out
        finally:
            del held  # each Use releases on the stream it consumed
            self.copied = copied
            cast("Event", self.done).record(stream)  # cast: made above
            if prepared:
                vt.record_pool_stream(cast("domain.Pool", self.pool).handle, stream)
            self.fenced = True

    def close(self) -> None:
        """After last use: release static tensors and executable before their pool."""
        self.inputs, self.outputs, self.writes, self.foreign, self.reads = [], None, [], [], ()
        self.retained, self.overlays, self.values = [], (), []
        cast("CUDAGraph", self.graph).reset()  # cast: it closes once
        self.graph = self.pool = None

    def idle(self) -> bool:
        return self.fenced and (self.done is None or self.done.query())

    def finish(self) -> None:
        """Wait for its last replay and output copies."""
        if not self.fenced and self.stream is not None:
            self.stream.synchronize()
        if self.done is not None:
            self.done.synchronize()


class _Timing:
    """One way a region runs (eager, replayed, or as written for a reason): its calls, the host
    time each took, of which its pass submitted for `submitted_ms` (before its synchronize,
    `passed_at`), and its device time between two CUDA events around it, read once the device
    has passed them (never by waiting; a later call or the reply settles them)."""

    def __init__(self) -> None:
        self.calls = self.timed = 0
        self.host_ms = self.device_ms = self.submitted_ms = 0.0
        #: the last call's observed pass: (submit ms, working peak bytes), None when none
        self.passed: tuple[float, int] | None = None
        #: the first call's host and device times apart (a cold run's first eager call:
        #: autotune, library initialization, page-in)
        self.first_ms: float | None = None
        self.first_device_ms = 0.0
        self.pending: deque[tuple[Event, Event]] = deque()
        self.free: list[tuple[Event, Event]] = []

    def run[T](self, torch: ModuleType, call: Callable[[], T]) -> T:
        stream = torch.cuda.current_stream()
        start, end = (
            self.free.pop()
            if self.free
            else (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
        )
        start.record(stream)
        _passed()
        began = time.perf_counter()
        try:
            return call()
        finally:
            took = (time.perf_counter() - began) * 1e3
            self.passed = passed = _passed()
            self.submitted_ms += took if passed is None else passed[0]
            self.host_ms += took
            self.first_ms = took if self.first_ms is None else self.first_ms
            end.record(stream)
            self.calls += 1
            self.pending.append((start, end))
            self.settle()

    def settle(self) -> None:
        while self.pending and self.pending[0][1].query():
            start, end = self.pending.popleft()
            took = start.elapsed_time(end)
            self.first_device_ms = took if not self.timed else self.first_device_ms
            self.device_ms += took
            self.timed += 1
            self.free.append((start, end))

    def submit_ms(self) -> float | None:
        """Host submission per call beyond the first (a cold first call autotunes and pages
        in): None until a second call."""
        if self.calls < 2:
            return None
        return (self.host_ms - (self.first_ms or 0.0)) / (self.calls - 1)

    def wall_ms(self) -> float | None:
        """Device time per call between its events, beyond the first, the same way."""
        self.settle()
        if self.timed < 2:
            return None
        return (self.device_ms - self.first_device_ms) / (self.timed - 1)

    def counts(self) -> _Counts:
        self.settle()
        return self.calls, self.timed, self.host_ms, self.device_ms, self.submitted_ms

    def document(self, base: _Counts = (0, 0, 0.0, 0.0, 0.0)) -> dict[str, int | float]:
        calls, timed, host, device, submit = (
            now - then for now, then in zip(self.counts(), base, strict=True)
        )
        return {
            "calls": calls,
            "first_ms": round(self.first_ms or 0.0, 3),
            "host_ms": round(host, 3),
            "submit_ms": round(submit, 3),
            "device_ms": round(device, 3),
            "device_timed": timed,
        }


#: a recorder's counters a receipt reports per attempt
_COUNTERS = (
    "attempts",
    "replays",
    "expired",
    "capture_attempts",
    "captures",
    "retired",
    "copy_bytes",
    "capture_ms",
    "call_ms",
    "prepare_ms",
)


class _Recorder:
    """A component root's region: its graphs, one per signature, and how its calls ran."""

    def __init__(self, keys: tuple[str, ...]) -> None:
        #: the attribute paths the package declares steer its forward (`Model.__graph_keys__`)
        self.keys = keys
        self.lock = threading.Lock()
        #: its graphs by handle (`key`, serial), and each key's handles (`_find`)
        self.recordings: dict[tuple[object, ...], _Recording] = {}
        self.paths: dict[tuple[object, ...], list[tuple[object, ...]]] = {}
        self.serial = 0
        #: each signature waiting for an idle period to record (`capture_idle`)
        self.queued: dict[tuple[object, ...], _Pending] = {}
        #: why a signature runs as written until its graphs are dropped (a refusal)
        self.failed: dict[tuple[object, ...], str] = {}
        #: why one runs as written for the process: its code can't be recorded
        self.judged: dict[tuple[object, ...], str] = {}
        #: the signatures whose call reads values from the device: their call as written runs
        #: before their capture, which is answered with its reads (`_capture_call`)
        self.reading: set[tuple[object, ...]] = set()
        #: per signature, its idle recordings in a row that found no room (`_short`)
        self.short: dict[tuple[object, ...], int] = {}
        self.waiting: dict[tuple[object, ...], int] = {}
        #: per signature its idle measure: host submission, the warm-up's host time and its
        #: waits on the device, and (recorded) replay ms a call
        self.bound: dict[tuple[object, ...], tuple[float, float, float, float | None]] = {}
        #: per signature, its last call as written (`_first`): its working peak sizes the pool
        #: its next call records into
        self.seen: dict[tuple[object, ...], _Seen] = {}
        #: per signature, what its last call as written changed of its own key (an argument, the
        #: host state `_host` reads) and how many in a row did: it records only after a call
        #: that changed nothing (`_settle`)
        self.impure: dict[tuple[object, ...], tuple[int, str]] = {}
        #: per signature, why its idle recording failed: a call may still record it
        self.idle_failed: dict[tuple[object, ...], str] = {}
        #: its modules' classes and hooks (`_structure`), read at each attempt's first call and
        #: whenever a hook was registered since; and why a package hook keeps it as written
        self.structure: tuple[int, tuple[int, int, int], str] | None = None
        #: its modules (read with its structure), and their package hooks (`_package_hooks`)
        self.subs: list[Module] = []
        self.hooks: tuple[object, ...] = ()
        #: the attention producers serving its sites (`_host` keys their request states)
        self.producers: tuple[AttentionProducer, ...] = ()
        #: its LoRA overlay hooks (`_loras`), found with its structure
        self.loras = _Loras((), ())
        #: the components this call's overlays add factors from (`_state`), and each one's
        #: Binding once a graph needed it (`_overlay_bindings`)
        self.overlays: list[_Placed] = []
        self.overlay_bindings: dict[tuple[int, str], Binding] = {}
        #: other placed components whose weights its calls entered as written (`entering`): its
        #: graphs hold them as an overlay's, at capture and each replay
        self.entered: dict[tuple[int, str], _Placed] = {}
        #: bumped by an attribute set on any of its modules (`_watching`), which a graph's
        #: read guards are checked again for; `structural`, by a class or submodule set
        self.generation = 0
        self.structural = 0
        #: the last module attribute whose value kept a graph from replaying
        self.moved = ""
        self.binding: Binding | None = None
        #: its graphs' capture pool (`domain.Pool`), made at its first capture
        self.pool: domain.Pool | None = None
        self.replays = 0
        #: graphs dropped because storage they read outside the call was gone
        self.expired = 0
        self.attempts = 0
        self.capture_attempts = 0
        self.captures = 0
        self.retired = 0
        self.copy_bytes = 0
        #: why its last call ran as written beside its graphs (a refusal), "" when none
        self.gap = ""
        self.landed = LANDED[0]
        self.domain: domain.Domain | None = None
        #: host time preparing and capturing at idle (warm-up and instantiation included),
        #: each capture's apart, and each way it ran
        self.capture_ms = 0.0
        self.capture_each: list[float] = []
        #: host time of every call through the region (its checks, preparation, replay or eager
        #: run) and of its replays' preparation: what a call costs beside the work it runs
        self.call_ms = self.prepare_ms = 0.0
        #: its previous call's key, and what changed in its key between calls (a key that changes
        #: every call records again every call)
        self.last: tuple[object, ...] | None = None
        self.changes: dict[str, int] = {}
        #: the requests it last recorded and replayed in, the one whose first capture checked
        #: them, its requests in a row that recorded again with no replay, and why it stopped
        #: recording for the process (`_churning`)
        self.recorded_in = self.replayed_in = self.checked_in = self.churned = ""
        self.churn = 0
        #: per signature, the request it was first seen in: one first seen in this request after
        #: an earlier request's graphs (and no replay of them) is a moved key (`_key_moved`)
        self.first_seen: dict[tuple[object, ...], str] = {}
        #: what each idle re-recording of a graph recorded under pressure decided
        self.rerecorded: list[str] = []
        self.eager: _Timing = _Timing()
        self.replayed: _Timing = _Timing()
        #: calls a guard ran as written, by reason (`_region_call`'s `why`)
        self.written: dict[str, _Timing] = {}
        #: how each call ran (`OUTCOMES`) and the last reason for each; the current call's
        self.outcomes: dict[str, int] = {}
        self.reasons: dict[str, str] = {}
        self.now: tuple[str, str] = ("first_occurrence", "")
        #: why a signature runs as written for good, by `OUTCOMES` code (`failed`, `judged`)
        self.codes: dict[tuple[object, ...], str] = {}
        #: the counters when the current attempt opened (`mark`): receipts are per request
        self.base: dict[str, object] = {}
        #: why its calls run as written for the process: a package set a `_cozy` attribute on one
        #: of its modules (`_reserved`), which no read guard sees
        self.reserved = ""
        #: its first and latest call this attempt, in the process's order of region calls
        #: (`_SEQUENCE`): a component called since another's first is in that one's loop
        self.began: int | None = None
        self.latest = -1

    def snapshot(self) -> dict[str, object]:
        return {
            **{name: getattr(self, name) for name in _COUNTERS},
            "changes": dict(self.changes),
            "eager": self.eager.counts(),
            "replayed": self.replayed.counts(),
            "written": {why: timing.counts() for why, timing in self.written.items()},
            "outcomes": dict(self.outcomes),
        }

    def since(self, name: str) -> float:
        """Counter `name` since the attempt opened."""
        return cast("float", getattr(self, name) - self.base.get(name, 0))  # cast: a counter's

    def forget(self) -> bool:
        if any(not entry.idle() for entry in self.recordings.values()):
            return False
        self.drop()
        return True

    def finish(self) -> None:
        """Wait for every replay's GPU work and output copies."""
        for entry in self.recordings.values():
            entry.finish()

    def close_overlays(self) -> None:
        for binding in self.overlay_bindings.values():
            binding.close()
        self.overlay_bindings.clear()
        self.entered.clear()  # a later call as written finds them again

    def drop(self) -> None:
        self.retired += len(self.recordings)
        for entry in self.recordings.values():
            entry.close()
        self.recordings.clear()
        self.paths.clear()
        if self.binding is not None:
            self.binding.close()
            self.binding = None
        self.close_overlays()
        self.pool = None
        self.queued.clear()
        self.failed.clear()
        self.idle_failed.clear()
        self.short.clear()
        self.waiting.clear()
        self.codes.clear()
        self.landed = LANDED[0]
        # `seen` measures the call as written and outlives its graphs: a kernel landing anywhere
        # in the process forgets every region, and wiping it made each path's next call a first
        # sight again (43733785568: Klein, HiDream, Ideogram). A later call replaces it.


#: each installed component root's region
_RECORDERS: weakref.WeakKeyDictionary[Module, _Recorder] = weakref.WeakKeyDictionary()
#: each component root's plain attributes at its first call, until its second compares them
_FIRST: weakref.WeakKeyDictionary[Module, dict[str, object] | None] = weakref.WeakKeyDictionary()
#: per component, the undeclared plain attributes of its root that changed between its first two
#: calls: each would key its graphs or steer its forward unseen (`task conform` fails on it)
UNDECLARED: dict[str, set[str]] = {}
_CLASSES: dict[type[Module], type[Module]] = {}


#: an idle job's ops still queued on the device as its host reaches its next one (`_Idle.meter`):
#: a command that arrives waits for at most these there
_QUEUED = 2
#: the host's poll while idle work waits on the device to finish (`_settled`)
_POLL_S = 0.0002


class _Idle:
    """Work for the device's idle periods, in the order it queued (`capture_idle`): a job answers
    whether it is done; one that is not (its region measured once, its pages not resident, a
    kernel building) waits for the next period. `check`, before each torch op of a job (`_yielding`)
    and at each region boundary, yields to a command that arrived: the job ends there, a capture
    discarded, first again next period. The longest stretch between checks is the longest a
    command waited for the host (v17: 386 ms when it was the whole UNet's capture); `meter`
    keeps the device as close (a DiT forward queued ahead of the host made a 4090's Anima
    request wait 0.4 s for it after the yield)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.jobs: deque[Callable[[], bool]] = deque()
        self.stop: Callable[[], bool] = lambda: False
        self.last = 0.0
        self.periods = self.yields = self.failures = 0
        self.longest_ms = 0.0
        #: the running job's ops still queued on the device: each one's event and host time
        self.queued: deque[tuple[Event, float]] = deque()
        self.spare: list[Event] = []
        #: host ms the jobs' ops waited for the device (`meter`)
        self.metered_ms = 0.0

    def meter(self) -> None:
        """Before a job's next op on the device: wait, yielding, while `_QUEUED` of its ops are
        queued there. Its waits are the device's time (`_record`'s receipt), so it only yields
        the CPU between polls: a 0.2 ms sleep per wait
        counted its oversleep as the device's (SDXL's UNet: 96 to 163 ms of waits a call, against
        a 78 ms replay)."""
        self._settle()
        if len(self.queued) < _QUEUED:
            return
        began = time.perf_counter()
        while len(self.queued) >= _QUEUED:
            self.check()
            time.sleep(0)
            self._settle()
        self.metered_ms += (time.perf_counter() - began) * 1e3

    def mark(self, torch: ModuleType) -> None:
        """A job's op was queued on the current stream."""
        event = self.spare.pop() if self.spare else torch.cuda.Event()
        event.record()
        self.queued.append((event, time.perf_counter()))

    def _settle(self) -> None:
        while self.queued and self.queued[0][0].query():
            self.spare.append(self.queued.popleft()[0])

    def add(self, job: Callable[[], bool]) -> None:
        with self.lock:
            self.jobs.append(job)

    def check(self) -> None:
        now = time.perf_counter()
        self.longest_ms = max(self.longest_ms, (now - self.last) * 1e3)
        self.last = now
        if self.stop():
            raise Yielded

    def run(self, stop: Callable[[], bool]) -> bool:
        """Each queued job once, while `stop()` stays false; False when it turned true (the job
        it interrupted goes first next period)."""
        self.stop, self.last = stop, time.perf_counter()
        self.periods += 1
        torch = sys.modules.get("torch")  # a job's ops yield only where torch runs them
        token = _IDLE.set(self)
        try:
            while True:
                with self.lock:
                    if not self.jobs:
                        return True
                    job = self.jobs.popleft()
                try:
                    self.check()
                    # A job that yields only at its own boundaries runs without the per-op
                    # check: every torch call under a Python mode pays its dispatch.
                    ops = torch is not None and getattr(job, "yields_per_op", True)
                    with _yielding(torch)() if ops else nullcontext():
                        job()
                    # Done or not, it leaves the queue: one that can't record now (its pages not
                    # resident, one call measured, a kernel building) is queued again by its
                    # region's next call, so a period that records nothing leaves the executor
                    # idle rather than running it again at once, forever (43715070664).
                except Yielded:
                    self.yields += 1
                    with self.lock:
                        self.jobs.appendleft(job)
                    return False
                except Exception as exc:  # one job's failure never ends the period (v16)
                    if fault(exc) in (Fault.STICKY, Fault.DEVICE):
                        raise  # the device itself failed: the executor ends (`_idle`)
                    self.failures += 1
                    say(
                        f"idle:{type(exc).__name__}:{exc}",
                        f"[graphs] an idle job failed and goes: {type(exc).__name__}: {exc}"[:400],
                    )
        finally:
            _IDLE.reset(token)
            self.queued.clear()
            self.longest_ms = max(self.longest_ms, (time.perf_counter() - self.last) * 1e3)

    def document(self) -> dict[str, int | float]:
        return {
            "queued": len(self.jobs),
            "periods": self.periods,
            "yields": self.yields,
            "failures": self.failures,
            "longest_block_ms": round(self.longest_ms, 3),
        }


IDLE = _Idle()


@functools.cache
def _yielding(torch: ModuleType) -> Callable[[], AbstractContextManager[object]]:
    """The torch function mode an idle job runs under: before each op, a command that arrived
    ends the job (`_Idle.check`), so a whole component's capture yields within one op, and the
    device is at most `_QUEUED` ops behind (`_Idle.meter`; nothing runs while a stream
    captures). Its cleanup (`_SETTLING`) never yields."""

    class Yielding(torch.overrides.TorchFunctionMode):  # type: ignore[misc, name-defined]  # torch is passed in: a module
        def __torch_function__(
            self,
            func: _Op,
            types: tuple[type, ...],
            args: tuple[object, ...] = (),
            kwargs: dict[str, object] | None = None,
        ) -> object:
            if _SETTLING.get() or (idle := _IDLE.get(None)) is None:
                return func(*args, **(kwargs or {}))
            idle.check()
            metered = torch.cuda.is_initialized() and not torch.cuda.is_current_stream_capturing()
            if metered:
                idle.meter()
            out = func(*args, **(kwargs or {}))
            if metered and isinstance(out, torch.Tensor) and out.is_cuda:
                idle.mark(torch)
            return out

    return Yielding


def capture_idle(stop: Callable[[], bool]) -> bool:
    """Record the queued signatures now: call only while no request runs on the device. A
    region boundary where `stop()` is true (a command arrived) ends it at once, its capture
    discarded; False then."""
    return IDLE.run(stop)


class _Leaf(NamedTuple):
    """A tensor argument's layout, for the inputs an idle capture records on."""

    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: TorchDtype
    device: TorchDevice


@dataclass(eq=False)
class _Pending:
    """A signature whose first call ran as written, queued to record at idle."""

    torch: ModuleType
    module: weakref.ref[Module]
    call: _Call
    key: tuple[object, ...]
    spec: TreeSpec
    #: each argument leaf: a tensor's layout, or the plain value
    leaves: list[object]
    #: the package's plain context variables its call ran under (`_context`)
    context: tuple[tuple[contextvars.ContextVar[object], object], ...]
    #: by leaf, the call's own tensor on the host, its storage span (`_kept`)
    values: list[Tensor | None]
    #: one per device, recorded after those copies
    copied: list[Event]

    def __call__(self) -> bool:
        tokens = [(var, var.set(value)) for var, value in self.context]
        try:
            done = _capture_pending(self)
        finally:
            for var, token in reversed(tokens):
                var.reset(token)
        module = self.module()
        recorder = _RECORDERS.get(module) if module is not None else None
        if not done and recorder is not None:
            # Off the queue until its region's next call queues it again (`_Idle.run`), and a
            # region with no graph keeps no Binding for it
            with recorder.lock:
                if recorder.queued.get(self.key) is self:
                    del recorder.queued[self.key]
                if recorder.domain is not None:
                    _drop_unused(recorder, recorder.domain)
        return done


def install(torch: ModuleType, model: object, roots: Mapping[str, Module]) -> list[str]:
    """Each component root is a region, keyed by the attributes the model declares steer it
    (`__graph_keys__`: component -> attribute paths). Nothing inside a root is a region: a
    streamed component runs as written."""
    _watching(torch)
    skipped = set(getattr(type(model), "__uncaptured__", ()))
    declared: Mapping[str, tuple[str, ...]] = getattr(type(model), "__graph_keys__", {})
    installed = []
    for name, root in roots.items():
        if name in skipped or not isinstance(root, torch.nn.Module):
            continue
        if root not in _RECORDERS:
            _RECORDERS[root] = _Recorder(tuple(declared.get(name, ())))
        elif not _RECORDERS[root].recordings and _RECORDERS[root].pool is None:
            _RECORDERS[root].keys = tuple(declared.get(name, ()))
        if not getattr(type(root), "_cozy_graphed", False):
            root.__class__ = _graphed(torch, type(root))
        installed.append(name)
    return installed


def _graphed(torch: ModuleType, cls: type[Module]) -> type[Module]:
    made = _CLASSES.get(cls)
    if made is None:
        call = cls.__call__

        def __call__(self: Module, *args: object, **kwargs: object) -> object:
            return _dispatch(torch, self, call, args, kwargs)

        made = _CLASSES[cls] = cast("type[Module]", type(
            cls.__name__,
            (cls,),
            {
                "__call__": __call__,
                "_cozy_graphed": True,
                "_cozy_original_call": call,
                "__module__": cls.__module__,
                "__qualname__": cls.__qualname__,
            },
        ))
    return made


def retire(torch: ModuleType, root: Module) -> None:
    """Drain `root`'s graphs and drop them, keeping its region: its calls run as written until
    an idle period records them again (an idle offload, a changed fill)."""
    recorder = _RECORDERS.get(root)
    if recorder is None or (not recorder.recordings and recorder.pool is None):
        return
    scope = recorder.domain.using() if recorder.domain is not None else nullcontext()
    with scope, recorder.lock:
        recorder.finish()
        recorder.drop()


def retire_stale(torch: ModuleType, *roots: Module) -> None:
    """Before a scope binds `roots`' weights: graphs recorded against another fill (a LoRA mode
    or bake recipe this attempt changed) go first, so nothing replays over a refill."""
    for root in roots:
        recorder = _RECORDERS.get(root)
        if recorder is not None and recorder.binding is not None and not recorder.binding.valid():
            retire(torch, root)


def release(torch: ModuleType, root: Module) -> None:
    """A generation's explicit teardown: finish its output copies before releasing addresses."""
    retire(torch, root)
    _RECORDERS.pop(root, None)
    domain.release(root)


def mark(root: Module) -> None:
    """A new attempt of `root`'s component opens: its receipts count from here."""
    sweep(root)
    recorder = _RECORDERS.get(root)
    if recorder is not None:
        with recorder.lock:
            recorder.base = recorder.snapshot()
            recorder.structure = None  # a request may swap classes or hooks before its loop
            recorder.began = None


def capture_domain(torch: ModuleType, root: Module, memory: Memory | None = None) -> domain.Domain:
    """The component owns hidden library scratch independently of its disposable graphs."""
    return domain.acquire(torch, root, memory)


def capture_device(torch: ModuleType, memory: Memory) -> domain.Domain:
    """A placed component's graphs share the device's domain with its other components'."""
    return domain.device(torch, memory)


#: a timing's counts before any call
_ZERO: _Counts = (0, 0, 0.0, 0.0, 0.0)


def describe(root: Module) -> dict[str, object]:
    """One final-reply snapshot of `root`'s region, never an aggregate scan on the replay hot
    path. Counts are this attempt's, since the Placement opened it (`mark`); an unplaced
    component's are its generation's. Pool bytes count each live pool once (a device's shared
    pool under the first component it served); driver/context and pending native frees remain
    ledger facts."""
    pools: dict[tuple[int, int], domain.Pool] = {}
    domains: dict[int, domain.Domain] = {}
    answer: dict[str, object] = dict.fromkeys(
        ("active_graphs", "region_calls", "replays", "capture_attempts", "captures"), 0
    )
    answer.update(retired_graphs=0, replay_copy_bytes=0, capture_ms=0.0)
    recorder = _RECORDERS.get(root)
    if recorder is not None:
        with recorder.lock:
            since, base = recorder.since, recorder.base
            before = cast("dict[str, int]", base.get("changes", {}))  # cast: `snapshot`'s
            written = cast("dict[str, _Counts]", base.get("written", {}))
            answer.update(
                active_graphs=len(recorder.recordings),
                region_calls=since("attempts"),
                replays=since("replays"),
                capture_attempts=since("capture_attempts"),
                captures=since("captures"),
                retired_graphs=since("retired"),
                expired_graphs=since("expired"),
                replay_copy_bytes=since("copy_bytes"),
                capture_ms=round(since("capture_ms"), 3),
                call_ms=round(since("call_ms"), 3),
                prepare_ms=round(since("prepare_ms"), 3),
                key_changes={
                    what: n - before.get(what, 0)
                    for what, n in recorder.changes.items()
                    if n > before.get(what, 0)
                },
                graph=_receipt(recorder),
                eager=recorder.eager.document(cast("_Counts", base.get("eager", _ZERO))),
                replay=recorder.replayed.document(cast("_Counts", base.get("replayed", _ZERO))),
                as_written={
                    why: timing.document(written.get(why, _ZERO))
                    for why, timing in recorder.written.items()
                    if timing.calls > written.get(why, _ZERO)[0]
                },
                eager_gap=recorder.gap,
                calls=_since(recorder.outcomes, cast("dict[str, int]", base.get("outcomes", {}))),
                why={
                    code: why
                    for code, why in recorder.reasons.items()
                    if why and code in recorder.outcomes
                },
            )
            # A device's shared pool and domain count once.
            if recorder.pool is not None and recorder.recordings:
                pools[recorder.pool.handle] = recorder.pool
            if recorder.domain is not None:
                domains[id(recorder.domain)] = recorder.domain
    shared = domain.existing(root)
    if shared is not None:
        domains[id(shared)] = shared
    for snapshot, _ in DECODERS:
        decode, decode_pools, decode_domain = snapshot(root)
        pools.update((pool.handle, pool) for pool in decode_pools)
        if decode_domain is not None:
            domains[id(decode_domain)] = decode_domain
        if decode:
            answer["decode"] = decode
            for key in (
                "active_graphs",
                "capture_attempts",
                "captures",
                "retired_graphs",
                "replays",
            ):
                answer[key] = cast("int", answer[key]) + cast("int", decode[key])  # cast: counts
    answer.update(
        idle=IDLE.document(),
        graph_pools=len(pools),
        graph_pool_bytes=None,  # stock Torch does not expose a public per-pool byte counter
        domains=len(domains),
    )
    return answer


def _receipt(recorder: _Recorder) -> dict[str, object]:
    """A region's graph economics so far: each idle capture's cost (warm-up, capture and
    instantiation), what each signature measured, a replay's saving over an eager
    call (device time between their events, beyond each way's first call) and the calls that
    repay the captures."""
    eager, replay = recorder.eager.wall_ms(), recorder.replayed.wall_ms()
    saving = eager - replay if eager is not None and replay is not None else None
    cost = sum(recorder.capture_each)
    return {
        "capture_each_ms": list(recorder.capture_each),
        "measured": [
            {
                "submit_ms": round(submit, 3),
                "warm_up_ms": round(warm_up, 3),
                "waited_ms": round(waited, 3),
                "replay_ms": None if replayed is None else round(replayed, 3),
            }
            for submit, warm_up, waited, replayed in recorder.bound.values()
        ],
        "saving_ms": None if saving is None else round(saving, 3),
        "rerecorded": recorder.rerecorded[-4:],
        "payback_calls": math.ceil(cost / saving) if saving and saving > 0 else None,
        "eager": sorted(
            {
                *recorder.failed.values(),
                *recorder.judged.values(),
                *(f"at idle: {why}" for why in recorder.idle_failed.values()),
            }
        ),
    }


def _dispatch(
    torch: ModuleType, module: Module, call: _Call, args: tuple[object, ...], kwargs: dict[str, object]
) -> object:
    context = CURRENT.get()
    if (
        context is not None
        and not (torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing())
        and not (torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1)
    ):
        context.raise_if_cancelled()
    if (idle := _IDLE.get(None)) is not None:
        idle.check()
    recorder = _RECORDERS.get(module)
    if recorder is not None:
        _watch(module, recorder)
    capturing = torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()
    if recorder is None or _WARMING.get() or capturing:
        return call(module, *args, **kwargs)  # a copy of a root, or inside a recording
    bypass = (
        "graphs are off for this call"
        if BYPASS.get()
        else "under a step cache"  # its verdicts are host reads in the forward
        if stepcache._RUN.get() is not None
        else "off CUDA"
        if placed_device().type != "cuda"
        else ""
    )
    if bypass:
        recorder.outcomes["guard"] = recorder.outcomes.get("guard", 0) + 1
        recorder.reasons["guard"] = bypass
        return call(module, *args, **kwargs)
    began = time.perf_counter()
    try:
        result = _region_call(torch, module, recorder, call, args, kwargs)
    finally:
        recorder.call_ms += (time.perf_counter() - began) * 1e3
    if context is not None:
        # A loop of the package's own: each root call is a step, and any next one reads it.
        if context._finite is None:
            context._finite = Finite(torch)
        if not context._finite.step(_same_shaped(torch, args, kwargs, result)):
            raise OutputError(
                f"the latents went non-finite before this call of {_name(module)}",
                code="non_finite_latents",
            )
    return result


def _watch(root: Module, recorder: _Recorder) -> None:
    """At a component root's second call: the undeclared plain attributes that changed since
    its first (`UNDECLARED`), said once. A step counter set on the root each call keys every
    call apart once declared, or steers a graph unseen when not: the package decides."""
    if root in _FIRST and _FIRST[root] is None:
        return
    now = {name: value for name, value in vars(root).items() if type(value) in _PLAIN}
    first = _FIRST.get(root)
    _FIRST[root] = now if first is None else None
    if first is None:
        return
    keys = {path.split(".")[0] for path in recorder.keys}
    changed = {n for n in first.keys() | now.keys() if first.get(n) != now.get(n)} - keys
    if changed:
        name = _name(root)
        UNDECLARED.setdefault(name, set()).update(changed)
        say(
            f"undeclared:{id(root)}",
            f"[graphs] component {name}'s root attributes {sorted(changed)} changed between its "
            "first two calls: declare each that steers its forward in Model.__graph_keys__",
        )
        WARNINGS.append(
            recovered(
                "a component's undeclared state changed between calls",
                component=name,
                attributes=", ".join(sorted(changed)),
            )
        )


def _name(root: Module) -> str:
    placed = PLACED.get(root)
    return placed[1] if placed is not None else type(root).__name__


#: how a region call ran, as the record counts it (`describe`'s `calls`): replayed, recorded
#: (this call captured a graph that serves the next; the call as written served it), or as
#: written for a reason
OUTCOMES = {
    "replayed": "its graph replayed",
    "recorded": "it captured a graph, checked against the call as written, which served",
    "first_occurrence": "its path's first call: its working memory measured for its pool",
    "deferred": "this request's capture work reached its share: a later request records it",
    "no_room": "no room for its graph's pool or weights",
    "refused": "the code can't be recorded (a capture refusal, state it changes)",
    "capture_refused": "its capture failed",
    "replay_mismatch": "its replay differed from the call as written; the graph went",
    "audited": "gates: its replay was compared with the call as written, which served",
    "building": "a kernel is still building, or its weights moved: a later call records",
    "retired": "its graphs went (a kernel landed, its weights changed)",
    "waiting": "its graph waits for room after a refusal this attempt",
    "guard": "a guard keeps it as written",
}


def _note(recorder: _Recorder, code: str, why: str = "") -> None:
    """How the current call runs (`OUTCOMES`), and why."""
    recorder.now = (code, why.splitlines()[0][:300] if why else "")


def _since(now: Mapping[str, int], base: Mapping[str, int]) -> dict[str, int]:
    return {code: n - base.get(code, 0) for code, n in now.items() if n > base.get(code, 0)}


#: the region calls running on this thread (`_region_call`), outermost first, with their roots
_RUNNING = threading.local()


def entering(root: Module) -> None:
    """A weight block of `root`'s component is entered on this thread. Inside another
    component's region call, that call reads it: its graphs hold `root`'s Binding at capture and
    each replay, as an overlay's. H3 Turbo's bank is engaged on its DiT and read from there, with
    no LoRA hook between (43683255718: "capture requires an active prepared weight binding")."""
    running: list[tuple[_Recorder, Module]] | None = getattr(_RUNNING, "regions", None)
    if not running or (placed := PLACED.get(root)) is None:
        return
    for recorder, region in running:  # a region nested in another runs inside its capture too
        if region is not root:
            recorder.entered.setdefault((id(placed[0]), placed[1]), placed)


def _region_call(
    torch: ModuleType,
    module: Module,
    recorder: _Recorder,
    call: _Call,
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> object:
    """A region call, counted by how it ran (`OUTCOMES`)."""
    recorder.now = ("first_occurrence", "")
    _BUDGET.called()
    running: list[tuple[_Recorder, Module]] = _RUNNING.__dict__.setdefault("regions", [])
    running.append((recorder, module))
    try:
        return _region_path(torch, module, recorder, call, args, kwargs)
    finally:
        running.pop()
        code, why = recorder.now
        recorder.outcomes[code] = recorder.outcomes.get(code, 0) + 1
        if why:
            recorder.reasons[code] = why


def _region_path(
    torch: ModuleType,
    module: Module,
    recorder: _Recorder,
    call: _Call,
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> object:
    """The call replayed when its signature has a graph; recorded in the call at its signature's
    second sight, its first having measured the working memory its pool needs (`_capture_call`);
    otherwise as written, with nothing around it but its key and two timing events. Every path
    records: a device-bound one replays as fast as it runs, and only correctness (the guards,
    the check against the call as written) and memory (`_over_card`, no room) keep one as
    written."""
    placed = PLACED.get(module)
    leaves: list[object]
    spec: TreeSpec
    leaves, spec = torch.utils._pytree.tree_flatten((args, kwargs))
    layout = active_attention_layout()
    structure = _structure(recorder, module)
    why = (
        "with gradients"
        if torch.is_grad_enabled()
        else "under custom tensor dispatch"
        if torch.utils._python_dispatch._get_current_dispatch_mode() is not None
        else "across GPUs"
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1
        # A dev-only attention capture sees every call with its own inputs and step.
        else "under an attention capture"
        if attention_ulysses.CAPTURE.get() is not None
        else recorder.reserved or _unplain(torch, leaves)
    )
    state: tuple[object, ...] = ()
    if not why:  # a guarded call reads no overlays
        state, why = _state(torch, recorder, module)

    def guarded(why: str) -> object:
        recorder.gap = why
        _note(recorder, "guard", why)
        if placed is not None:
            placed[0].note(f"{placed[1]}.graphs", f"eager {why}")
        timing = recorder.written.get(why) or recorder.written.setdefault(why, _Timing())
        return timing.run(torch, lambda: call(module, *args, **kwargs))

    if why:
        return guarded(why)
    addresses = (
        ()
        if placed is not None
        else tuple(
            (value.data_ptr(), tuple(value.shape), value.dtype, value.stride())
            for value in (*module.parameters(), *module.buffers())
        )
    )
    autocast = torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda")
    declared = tuple(functools.reduce(getattr, p.split("."), module) for p in recorder.keys)
    try:
        key = (
            *_signature(torch, leaves, spec),
            _Parts(
                declared,
                addresses,
                autocast,
                _dense(layout),
                structure,
                state,
                _context(),
                _host(torch, recorder, module),
            ),
        )
    except _Unkeyed as unkeyed:
        return guarded(f"with a host value no key can hold: {unkeyed}")
    except Exception as exc:  # a host object that raises as it is read: never the call's error
        return guarded(f"with a host value that can't be read: {type(exc).__name__}")
    if layout is not None:  # an idle recording runs outside the caller's scope: under its own
        call = functools.partial(_under, layout, call)
    if recorder.last is not None and recorder.last != key:
        _changed(torch, module, recorder, key, (args, kwargs), len(leaves))
    recorder.last = key
    recorder.attempts += 1
    recorder.latest = next(_SEQUENCE)
    if recorder.began is None:
        recorder.began = recorder.latest
    if key in recorder.paths:
        audit: list[_Audit] | None = (
            [] if AUDIT and recorder.replays % _AUDIT == _AUDIT - 1 else None
        )
        result = _replay_call(torch, module, recorder, key, leaves, placed, audit)
        if audit and result is not _EAGER and result is not _STALE:
            written = functools.partial(call, module, *args, **kwargs)
            return audit[0].compare(module, recorder, key, result, written)
        if result is _EAGER:
            return recorder.eager.run(torch, lambda: call(module, *args, **kwargs))
        if result is not _STALE:
            return result
        # No graph of this path holds now (what it read outside the call is gone, or a module
        # attribute it read has another value): this call records one.
    if (seen := recorder.seen.get(key)) is not None and key not in recorder.failed:
        if key not in recorder.judged:
            if (changed := recorder.impure.get(key)) is None:
                result = _capture_call(
                    torch, module, recorder, call, key, spec, leaves, (args, kwargs), placed, seen
                )
                if result is not _EAGER:
                    return result
            else:
                _note(
                    recorder,
                    "guard",
                    f"its last call as written changed {changed[1]}: it records after a call "
                    "that changes nothing",
                )
        # Not recorded in this call (no room, a kernel building, its working memory unmeasured):
        # idle capture is the backup, on resident weights. Only a short call is queued: a 34 s
        # H3 step at idle would hold its executor.
        took = seen.device_ms()
        if (
            took is not None
            and took <= _IDLE_MS
            and not any(key in held for held in _settled_by(recorder))
        ):
            _queue(torch, module, recorder, call, key, spec, leaves, placed)
    result = _first(torch, recorder, key, lambda: call(module, *args, **kwargs))
    if key not in recorder.failed and key not in recorder.judged:
        if not _clonable(torch, result):
            # Its first call already returned a non-tensor-tree output (e.g. a Transformers
            # output carrying a DynamicCache): refuse here so the second call never enters
            # CUDA graph capture and mutates caller objects (var-039).
            with recorder.lock:
                _failed(module, recorder, key, "output is not a tensor tree", None)
        else:
            _settle(torch, module, recorder, key, (args, kwargs))
    return result


def _settled_by(recorder: _Recorder) -> tuple[Mapping[tuple[object, ...], object], ...]:
    """Where a signature already has its fate: queued, refused, judged, refused at idle, or
    changed by its own last call (`_settle`)."""
    return recorder.queued, recorder.failed, recorder.judged, recorder.idle_failed, recorder.impure


#: calls as written in a row that may change their own key before their path is judged, and the
#: signatures a region remembers as changed by their last call
_IMPURE, _IMPURES = 2, 1024


def _settle(
    torch: ModuleType,
    module: Module,
    recorder: _Recorder,
    key: tuple[object, ...],
    arguments: _Arguments,
) -> None:
    """After a call as written: whether its Python left alone what its path is keyed by, its
    arguments and the host state `_host` reads. A capture runs that Python once more than the
    call does (a mismatch's diagnosis, once again), so a forward that advances a counter in an
    argument or a producer's state would advance it twice in the request that records: a path
    records, in a call or at idle, only after a call that changed neither, and `_IMPURE` in a
    row that did judge it. What a forward changes outside those and its modules' attributes
    (`_State`) no guard reads; a replay skips it too (design 5.3)."""
    what = ""
    try:
        # Flattened again: a forward that rebinds an entry of an argument dict or list changes
        # the tree, not the leaf this call was keyed by.
        after = _signature(torch, *torch.utils._pytree.tree_flatten(arguments))
        if len(after) != len(key) - 1 or after[0] != key[0]:
            what = "the layout of its arguments"
        elif (at := next((i for i in range(1, len(after)) if after[i] != key[i]), None)) is not None:
            paths = torch.utils._pytree.tree_flatten_with_path(arguments)[0]
            what = f"its argument {torch.utils._pytree.keystr(paths[at - 1][0])}"
        else:
            what = _moved(cast("_Parts", key[-1]).host, _host(torch, recorder, module))
    except _Unkeyed as unkeyed:
        what = f"a host value no key can hold now ({unkeyed})"
    except Exception as exc:  # the call is served: reading its state again never fails it
        what = f"a host value that can't be read now ({type(exc).__name__})"
    if not what:
        recorder.impure.pop(key, None)
        return
    strikes = recorder.impure.get(key, (0, ""))[0] + 1
    if strikes < _IMPURE:
        if key not in recorder.impure and len(recorder.impure) >= _IMPURES:
            del recorder.impure[next(iter(recorder.impure))]
        recorder.impure[key] = (strikes, what)
        return
    recorder.impure.pop(key, None)
    owner = recorder.domain
    using = owner.using() if owner is not None else nullcontext()
    with using, recorder.lock:
        recorder.judged[key] = recorder.gap = f"its forward changes {what} as it runs"
        recorder.codes[key] = "refused"
        for handle in list(recorder.paths.get(key, ())):  # a graph of it recorded before
            _remove(recorder, handle)
        if owner is not None:
            _drop_unused(recorder, owner)


class _Parts(NamedTuple):
    """A signature's parts beside its arguments, by name (`_changed` says which moved)."""

    declared: tuple[object, ...]
    addresses: tuple[object, ...]
    autocast: tuple[bool, object]
    attention: tuple[object, ...] | None
    structure: int
    #: the LoRA overlays its hooks arm now (`_overlays`)
    state: tuple[object, ...]
    context: tuple[tuple[str, object], ...]
    #: the host state its Python decides by (`_host`): context objects, its attention producers'
    #: request states, its package hooks' closures
    host: tuple[object, ...]


@dataclass(eq=False, slots=True)
class _Seen:
    """A signature's last call as written: its host submission (before its pass's synchronize,
    `execution.catch.passing`), all of its host time, its device time between two events, and
    its working peak (`passed_at`), which sizes its capture pool."""

    submit_ms: float
    host_ms: float
    start: Event
    end: Event
    peak: int | None
    #: it made a host whole (a split's host rung, `execution.pinned`): its peak left that out
    hosted: bool = False

    def device_ms(self) -> float | None:
        """Read once the device passed its end; None before (never a wait)."""
        return float(self.start.elapsed_time(self.end)) if self.end.query() else None


#: this thread's last observed component pass (`execution.catch.passing`): its host submission
#: (ms, before the pass's synchronize) and working peak (bytes)
_PASSED = threading.local()


def passed_at(submit_ms: float, peak: int) -> None:
    """A component pass on this thread ended: what `_first` measures its call by."""
    _PASSED.last = (submit_ms, peak)


def _passed() -> tuple[float, int] | None:
    last: tuple[float, int] | None = getattr(_PASSED, "last", None)
    _PASSED.last = None
    return last


def _first[T](
    torch: ModuleType, recorder: _Recorder, key: tuple[object, ...], run: Callable[[], T]
) -> T:
    """The call as written, measured for its signature's next sight (`_Seen`). A signature
    refused for good says its reason (`codes`)."""
    if recorder.now[0] == "first_occurrence" and (code := recorder.codes.get(key)) is not None:
        _note(recorder, code, recorder.failed.get(key) or recorder.judged.get(key, ""))
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    began = time.perf_counter()
    made = _made()
    result = recorder.eager.run(torch, run)
    host = (time.perf_counter() - began) * 1e3
    end.record()
    hosted = _made() != made
    passed = recorder.eager.passed
    submit, peak = passed if passed is not None else (host, None)
    last = recorder.seen.get(key)
    if peak is None and last is not None:
        peak = last.peak
    elif peak is not None and last is not None and last.peak is not None:
        peak = max(peak, last.peak)
    if last is None and len(recorder.seen) >= _FIRST_SEEN:
        del recorder.seen[next(iter(recorder.seen))]  # its next call is a first sight again
    recorder.seen.pop(key, None)  # the latest called last: the one longest uncalled goes first
    recorder.seen[key] = _Seen(submit, host, start, end, peak, hosted)
    if key not in recorder.first_seen:
        if len(recorder.first_seen) >= _FIRST_SEEN:
            del recorder.first_seen[next(iter(recorder.first_seen))]
        recorder.first_seen[key] = _BUDGET.request
    return result


#: the signatures a region remembers the first request of (`_key_moved`), and the last call as
#: written of (`_Recorder.seen`): a key that moves every call would grow either without end
_FIRST_SEEN = 4096


#: the longest call idle capture records (`_queue`): a longer one would hold the device through
#: a request that arrives meanwhile (an H3 DiT step: 34 s)
_IDLE_MS = 1000.0


_SEQUENCE = itertools.count()


class _Budget:
    """This process's request and the capture work it paid: a capture runs its call twice on the
    device (the check's replay, then the call as written), so no capture, the first included, may
    take a request's capture work past `_SHARE` of its length (this request's so far, or the last
    one's), at least `_FLOOR_MS`. One that would waits for a later step of the call, a later
    request or an idle period: Krea 2's first capture took 4.4 s of a 28.6 s request for a graph
    it never replayed (43756065600), and H3's ~34 s dense steps would each run twice."""

    __slots__ = ("began", "last", "previous", "request", "spent")

    def __init__(self) -> None:
        self.request, self.began, self.last, self.previous, self.spent = "", 0.0, 0.0, 0.0, 0.0

    def called(self) -> None:
        """A region call: a new request id opens a new budget."""
        context, now = CURRENT.get(), time.perf_counter()
        request = context.request_id if context is not None else ""
        if request != self.request:
            if self.request:
                self.previous = (self.last - self.began) * 1e3
            self.request, self.began, self.spent = request, now, 0.0
        self.last = now

    def over(self, cost: float) -> str:
        """Why a capture costing about `cost` ms waits ("" when it fits this request's share)."""
        share = max(_SHARE * max((self.last - self.began) * 1e3, self.previous), _FLOOR_MS)
        if self.spent + cost <= share:
            return ""
        return f"a ~{cost:.0f} ms capture after {self.spent:.0f} ms passes its {share:.0f} ms share"

    def spend(self, ms: float) -> None:
        self.spent += max(ms, 0.001)


#: the share of a request its captures may take beyond its calls, and the least they may take
_SHARE, _FLOOR_MS = 0.10, 1000.0
#: a capture's own work beyond its replay and submission: its pool, instantiation and check
_CAPTURE_MS = 150.0


def _capture_cost(recorder: _Recorder, seen: _Seen) -> float:
    """What capturing `seen`'s path adds to its call: its region's last capture, else its call's
    longer time (the check's replay) and its submission (the capture) and `_CAPTURE_MS`."""
    if recorder.capture_each:
        return recorder.capture_each[-1]
    return max(seen.host_ms, seen.device_ms() or 0.0) + seen.submit_ms + _CAPTURE_MS
_BUDGET = _Budget()


def _key_moved(recorder: _Recorder, key: tuple[object, ...]) -> bool:
    """`key` was first seen in this request, after the region recorded in an earlier one, and no
    graph of an earlier request replayed in this one: the path moved between requests. It
    records only at idle: a key that moves every request then costs one capture in a call
    (Qwen-Image-2 turbo, Krea 2: a capture in each of their first two requests, never replayed)."""
    request = _BUDGET.request
    return (
        recorder.recorded_in not in ("", request)
        and recorder.replayed_in != request
        and recorder.first_seen.get(key) == request
    )


def _churning(recorder: _Recorder, key: tuple[object, ...]) -> str:
    """Why a region records nothing now ("" while it may): its paths moved in `_CHURN` requests
    in a row (`_key_moved`), so its graphs never outlive their request (a key part rebuilt per
    request: H3's loop slots and rope presentation, by address). Checked at a request's first
    capture of the region; named by the key part that moved most. It ends when a path first
    seen in an earlier request is called again (here), or a graph of an earlier request replays
    (`_replay_call`): its keys hold again."""
    request = _BUDGET.request
    if recorder.churned and recorder.first_seen.get(key, request) != request:
        # A path of an earlier request is back: its keys hold again, and it may record. The stop
        # was for the process once, and three sizes of SDXL in a row ended its recording.
        recorder.churned, recorder.churn = "", 0
    if not recorder.churned and recorder.checked_in != request:
        recorder.checked_in = request
        again = _key_moved(recorder, key)
        recorder.churn = recorder.churn + 1 if again else 0
        if recorder.churn >= _CHURN:
            moved = max(recorder.changes, key=recorder.changes.__getitem__, default="its key")
            recorder.churned = (
                f"its paths change every request ({moved}): recorded again in {_CHURN} requests "
                "in a row before any earlier graph replayed"
            )
    return recorder.churned


#: requests in a row a region may record again with no earlier graph replayed
_CHURN = 2


def _pressure(before: WorkingStats, after: WorkingStats) -> str:
    """What showed memory pressure between two of varena's readings ("" when nothing did):
    weights refilled, room reclaimed, allocations refused. A call recorded under it froze the
    path memory forced on it (SDXL at 6 GiB, 43756065600: replays at 108 ms a step, the same
    path recorded at idle 80 ms)."""
    filled = after["weights_filled"] - before["weights_filled"]
    reclaimed = after["reclaim_ns"] - before["reclaim_ns"]
    refused = after["ooms"] - before["ooms"]
    found = [
        f"{filled / 2**20:.0f} MiB of weights refilled" if filled > 0 else "",
        f"{reclaimed / 1e6:.1f} ms reclaiming" if reclaimed > 0 else "",
        f"{refused} allocations refused" if refused > 0 else "",
    ]
    return ", ".join(f for f in found if f)


def _paged(before: WorkingStats, after: WorkingStats) -> str:
    """The weights refilled between two of varena's readings ("" when none were)."""
    filled = after["weights_filled"] - before["weights_filled"]
    return f"{filled / 2**20:.0f} MiB refilled" if filled > 0 else ""


class _PoolShort(Exception):
    """A replay's pool found no room to map its pages again: the call runs as written."""


class _OverCard(Exception):
    """A capture's pool can't sit beside its graph's weights (`_over_card`): it runs as written."""


class _CaptureEscape(RuntimeError):
    """A tensor allocated during CUDA graph capture escaped into external state (var-039):
    its kernels were recorded, not executed, so continuing would silently corrupt output."""


def _pool_capture_live(
    pool: domain.Pool, held: Sequence[Tensor], device: int
) -> tuple[int, int]:
    """Live blocks and bytes born in `pool`'s latest capture outside `held` (var-039)."""
    live = cast(
        "Callable[[tuple[int, int], Sequence[Tensor], int], tuple[int, int]] | None",
        getattr(vt, "pool_capture_live", None),
    )
    return live(pool.handle, held, device) if live is not None else (0, 0)


def _check_capture_escaped(
    module: Module, pool: domain.Pool, device: int, held: Sequence[Tensor] = ()
) -> None:
    """Fail loudly if this capture left any uninitialized pool tensor alive outside `held`."""
    blocks, nbytes = _pool_capture_live(pool, held, device)
    if blocks:
        gc.collect()
        blocks, nbytes = _pool_capture_live(pool, held, device)
    if blocks:
        raise _CaptureEscape(
            f"{_name(module)}: {blocks} tensor(s) ({nbytes / (1 << 20):.1f} MiB) allocated "
            "during CUDA graph capture escaped into external state; its contents were never "
            "computed"
        )


#: why a call that took a split's host rung, or varena's last resort, records no graph
#: (`_Seen.hosted`)
_HOSTED = (
    "it kept memory on the host the card had no room for (a split's whole, or what varena's last "
    "resort held): a graph would need it on the card, beside its weights"
)


def _made() -> int:
    """Host wholes made and allocations varena's last resort served, in this process."""
    from cozy_runtime.internal.execution import pinned  # with Torch: imported once a call runs

    hosted = getattr(vt, "hosted", None)  # a TensorFS with the last resort
    served = hosted(_current_device()) if hosted is not None else 0
    return pinned.made() + served


def _current_device() -> int:
    import torch

    return torch.cuda.current_device() if torch.cuda.is_initialized() else 0


def _fallback() -> AbstractContextManager[object]:
    """A graph is only speed: what its recording or check is refused, the call answers by running
    as written (`_short`), never with varena's last resort (cr-333)."""
    from cozy_runtime.internal.execution import catch  # it imports residency, which imports this

    return catch.fallback(True)


def _pool_key(module: Module, leaves: Sequence[object], device: int) -> str:
    """Where this machine keeps the pool a graph of `module` on `leaves`' layout measured: its
    component, its tensors' shapes and dtypes and the request's models ("" outside a request)."""
    from cozy_runtime.internal.execution import rungs  # with Torch
    from cozy_runtime.internal.execution.catch import CURRENT as REQUEST

    request = REQUEST.get()
    if request is None:
        return ""
    shapes = ";".join(
        f"{tuple(v.shape)}:{v.dtype}"
        for v in cast("list[_Leaf]", [v for v in leaves if isinstance(v, _Leaf) or _tensor(v)])
    )
    return rungs.key(f"graph:{_name(module)}:{shapes}", sorted(request.current), device)


def _tensor(value: object) -> bool:
    return type(value).__module__.startswith("torch") and hasattr(value, "dtype")


def _pool_need(module: Module, leaves: Sequence[object], peak: int, device: int) -> int:
    """A capture's pool: the size an eager peak suggests, or the pool this machine measured for the
    same graph, if larger (the next process never captures one that ran short of room)."""
    from cozy_runtime.internal.execution import rungs  # with Torch

    known = rungs.pool(key) if (key := _pool_key(module, leaves, device)) else 0
    return max(vt.pool_bytes(peak), known)


def _fits(
    module: Module, recorder: _Recorder, device: int, placed: _Placed, leaves: Sequence[object]
) -> Callable[[int], str]:
    """`capture`'s judge of a pool's size, against the room before the capture: a pool found too
    large is remembered (`rungs`), so the next process doesn't capture it."""
    from cozy_runtime.internal.execution import rungs  # with Torch

    live = vt.room(device)["working_live"]
    key = _pool_key(module, leaves, device)

    def fits(pool: int) -> str:
        why = _over_card(device, placed, recorder, pool, live)
        if why and key and pool > rungs.pool(key):
            rungs.put(key, pool)
        return why

    return fits


def _faster(
    torch: ModuleType,
    recorder: _Recorder,
    key: tuple[object, ...],
    entry: _Recording,
    inputs: list[Tensor | None],
) -> bool:
    """Whether an idle recording of `key` is kept beside its call's graph recorded under memory
    pressure, which goes when this one replays faster; True when there is none (held: lock)."""
    prior = next(
        ((h, e) for h, e in recorder.recordings.items() if h[0] == key and e.pressured), None
    )
    if prior is None:
        return True
    handle, old = prior
    pressured, old.pressured = old.pressured, ""
    if old.overlays:  # its overlay components' leases are its call's to prepare
        return False
    IDLE.check()
    fresh, held = _replay_ms(torch, entry, inputs), _replay_ms(torch, old, inputs)
    if fresh >= 0.98 * held:
        recorder.rerecorded.append(f"kept: {held:.1f} ms a replay, at idle {fresh:.1f} ms")
        return False
    _remove(recorder, handle)
    recorder.rerecorded.append(f"replaced ({pressured}): {fresh:.1f} ms a replay, not {held:.1f}")
    return True


def _replay_ms(torch: ModuleType, entry: _Recording, inputs: list[Tensor | None]) -> float:
    """One replay's device time on `inputs`, after one more that warms it."""
    out = entry.output()
    entry(inputs, out)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    entry(inputs, out)
    end.record()
    _settled(end)
    return float(start.elapsed_time(end))


def _over_card(
    device: int, placed: _Placed, recorder: _Recorder, pool: int, live: int | None = None
) -> str:
    """Why a graph of `placed`'s component would refill weights at every replay, "" when it fits.
    A replay needs all its weights on the card, and every other component its loop runs (called
    since this one's first call this attempt: Ideogram 4's two DiTs) reads its own each step: its
    pool beside all of them, what is live and the reserve must fit the card. Otherwise it records
    into room the loop takes back each step (Ideogram 4 on a 5090, 43476403923: three replays in
    a row refilled, then dropped), or finds none (H3 15 s: 20.7 GiB of DiT and a 12.1 GiB pool on
    30.3 GiB), and it runs as written: the streamed case, graphs of block groups later."""
    residency, name = placed
    began, weights = recorder.began, residency.graph_weights()
    loop = sum(
        size
        for other, (root, size) in weights.items()
        if other == name
        or ((peer := _RECORDERS.get(root)) is not None and began is not None and peer.latest > began)
        or (id(residency), other) in recorder.entered
    )
    loop += sum(
        held.graph_weights()[other][1]
        for held, other in recorder.entered.values()
        if held is not residency
    )
    room = vt.room(device)
    capacity, live = room["capacity"], room["working_live"] if live is None else live
    if loop + pool + live + max(capacity // 16, 512 << 20) <= capacity:
        return ""
    gib = 1 << 30
    return (
        f"its pool of {pool / gib:.1f} GiB beside its loop's {loop / gib:.1f} GiB of weights and "
        f"{live / gib:.1f} GiB live exceeds {capacity / gib:.1f} GiB: each replay would refill them"
    )


def _capture_call(
    torch: ModuleType,
    module: Module,
    recorder: _Recorder,
    call: _Call,
    key: tuple[object, ...],
    spec: TreeSpec,
    leaves: list[object],
    arguments: _Arguments,
    placed: _Placed | None,
    seen: _Seen,
) -> object:
    """Record `key`'s signature in this call, replay it once on this call's inputs, then run the
    call as written, which serves, and keep the graph when the two match bit for bit; `_EAGER`
    when it doesn't record now. A capture that finds no room or a kernel still building runs as
    written and tries again at a later call; one the code refuses, or a mismatch, runs as
    written for the process, and the run says why. Never an error a call as written would not
    raise."""
    if seen.peak is None:
        # its pass was observed inside another's: a later call may be
        recorder.gap = "its calls' working memory is not measured"
        _note(recorder, "building", recorder.gap)
        return _EAGER
    if seen.hosted:
        # The graph rung sits above the host rung: a call that had no room for a split's whole
        # on the card has none for a pool holding it. A later call at the card rung records.
        recorder.gap = _HOSTED
        _note(recorder, "deferred", recorder.gap)
        return _EAGER
    if len(recorder.paths.get(key, ())) >= _VARIANTS:
        why = f"a module attribute it reads changes between calls: {recorder.moved or '?'}"
        with recorder.lock:
            recorder.judged[key] = recorder.gap = why
            recorder.codes[key] = "refused"
        _note(recorder, "refused", why)
        return _EAGER
    if why := _churning(recorder, key):
        recorder.gap = why
        _note(recorder, "refused", why)
        return _EAGER
    if _key_moved(recorder, key):
        recorder.gap = "its key moved since its last request's graphs: an idle period records it"
        _note(recorder, "deferred", recorder.gap)
        return _EAGER
    if why := _BUDGET.over(_capture_cost(recorder, seen)):
        recorder.gap = why
        _note(recorder, "deferred", why)
        return _EAGER
    # Admission before anything is made for a capture: a declined path leaves no capture streams
    # or library workspaces behind, which a capped card's weights would otherwise lose to.
    if placed is not None:
        pool = _pool_need(module, leaves, seen.peak or 0, torch.cuda.current_device())
        if over := _over_card(torch.cuda.current_device(), placed, recorder, pool):
            with recorder.lock:
                _short(module, recorder, key, over)
            return _EAGER
    owner = _owner(torch, module, recorder, placed)
    recorder.capture_attempts += 1
    began = time.perf_counter()
    before = vt.stats(owner.device)
    args, kwargs = arguments
    result: object = _EAGER
    answers: list[object] | None = None

    def reading() -> tuple[list[object], object]:
        """The call as written, which serves, and the values it reads from the device."""
        mode, values = observe.reads(torch)
        with cast("AbstractContextManager[object]", mode):
            return values, recorder.eager.run(torch, lambda: call(module, *args, **kwargs))

    entry: tuple[_Recording, object, _Replayed] | None = None
    if key not in recorder.reading:
        try:
            entry = _capture_verified(
                torch, module, recorder, call, key, spec, leaves, placed, seen, owner
            )
        except observe.HostRead as read:
            # It decides by a value it reads from the device, which a capture can't read: its
            # call as written runs first and serves, and the capture is answered with its reads.
            # The stopped capture's tensors leave the pool first, or the next graph's scratch
            # can't unmap (`scratch_declined`).
            unwind(read)
            with recorder.lock:
                recorder.reading.add(key)
    if key in recorder.reading:
        answers, result = reading()
        entry = _capture_verified(
            torch, module, recorder, call, key, spec, leaves, placed, seen, owner, answers
        )
    if entry is None:
        took = (time.perf_counter() - began) * 1e3
        recorder.capture_ms += took
        if result is not _EAGER:  # the call as written already served
            took -= max(seen.host_ms, seen.device_ms() or 0.0)
        _BUDGET.spend(took)
        return result
    recording, out, replayed = entry
    written = [cast("Tensor", leaves[i]) for i in recording.arg_writes]
    found = [t.clone() for t in written]  # as the call found them (a reading path writes none)
    captured: WorkingStats | None = None
    if answers is None:
        # As written, last: what serves the call is eager's, whatever the check finds.
        captured = vt.stats(owner.device)
        result = recorder.eager.run(torch, lambda: call(module, *args, **kwargs))
    kept = False
    try:
        differs = vt.replay_differs(result, out)
        if not differs and (state := vt.replay_differs(recording.writes, replayed.wrote)):
            differs = f"the state it writes outside the call: {state}"
        if not differs and (inputs := vt.replay_differs(written, replayed.inputs)):
            differs = f"the inputs it writes: {inputs}"
        if differs:

            def again() -> object:
                """The call as written once more from where it started, then left as it served."""
                served = [t.clone() for t in (*recording.writes, *written)]
                for tensor, saved in zip(
                    (*recording.writes, *written), (*replayed.saved, *found), strict=True
                ):
                    tensor.copy_(saved)
                try:
                    return call(module, *args, **kwargs)
                finally:
                    for tensor, saved in zip((*recording.writes, *written), served, strict=True):
                        tensor.copy_(saved)

            differs += "; " + _explain(torch, recording, result, again)
            with recorder.lock:
                _failed(module, recorder, key, differs, "replay_mismatch")
            return result
        replayed.synchronize()
        replay = max(replayed.host_ms, replayed.device_ms())
        with recorder.lock:
            recorder.bound[key] = (seen.submit_ms, seen.host_ms, seen.device_ms() or 0.0, replay)
            if recorder.landed != LANDED[0] or _find(recorder, key) is not None:
                return result  # a kernel landed meanwhile: its graphs go
            after = vt.stats(owner.device)
            if captured is not None and (paged := _paged(captured, after)):
                # The call after its capture refilled weights: its pool took the room they need,
                # so every replay would page them.
                _short(module, recorder, key, f"its pool paged its weights ({paged})")
                return result
            recording.pressured = _pressure(before, after)
            _admit(recorder, key, recording)
            recorder.recorded_in = _BUDGET.request
            kept = True
            recorder.queued.pop(key, None)
            recorder.short.pop(key, None)
            recorder.captures += 1
            recorder.gap = ""
            recorder.capture_each.append(round((time.perf_counter() - began) * 1e3, 3))
            _note(recorder, "recorded", f"capture and check {recorder.capture_each[-1]:.0f} ms")
        if recording.pressured and (seen.device_ms() or 0.0) <= _IDLE_MS:
            _queue(torch, module, recorder, call, key, spec, leaves, placed)
        return result
    finally:
        took = (time.perf_counter() - began) * 1e3
        recorder.capture_ms += took
        _BUDGET.spend(took - max(seen.host_ms, seen.device_ms() or 0.0))  # past the call served
        recording.writes, replayed.saved, replayed.wrote, replayed.inputs = [], [], [], []
        if not AUDIT:  # an audit sets its replays beside them (`_Audit`)
            recording.ops, recording.levels = [], {}
        if not kept:
            with recorder.lock:
                recording.finish()
                recording.close()
                _drop_unused(recorder, owner)


class _Replayed:
    """A verifying replay's host time and the events around it on the device."""

    def __init__(self, torch: ModuleType, stream: Stream) -> None:
        self.stream = stream
        self.first = torch.cuda.Event(enable_timing=True)
        self.last = torch.cuda.Event(enable_timing=True)
        self.host_ms = 0.0
        #: the foreign state it writes before and after the replay, and its written inputs
        self.saved: list[Tensor] = []
        self.wrote: list[Tensor] = []
        self.inputs: list[Tensor] = []

    def synchronize(self) -> None:
        self.last.synchronize()

    def device_ms(self) -> float:
        return float(self.first.elapsed_time(self.last))


def _levels() -> dict[str, int]:
    """The split level each native site last took (`catch.LEVELS`), which a capture takes too."""
    from cozy_runtime.internal.execution import catch  # it imports residency, which imports this

    return dict(catch.LEVELS)


def _explain(
    torch: ModuleType, entry: _Recording, first: object, again: Callable[[], object]
) -> str:
    """Why a replay differed from its call as written (tracker design cuda-graph-correctness.md
    §5.3): the call as written once more (`again`), its host choices beside its capture's. Run to
    run, a nondeterministic kernel; else the capture ran another program, named by the first choice
    that differs: the ops, a kernel landing, attention's backends, the split levels."""
    mode, ops = observe.trace(torch)
    warming = _WARMING.set(True)  # its nested regions as its capture ran them
    try:
        with attention_ulysses.observing() as served, cast("AbstractContextManager[object]", mode):
            second = again()
    except Exception as exc:
        if isinstance(exc, Yielded) or fault(exc) in (Fault.STICKY, Fault.DEVICE):
            raise
        return f"its second run as written failed ({type(exc).__name__}: {exc})"[:300]
    finally:
        _WARMING.reset(warming)
    if noise := vt.replay_differs(first, second):
        return f"the call as written differs run to run ({noise}): a nondeterministic kernel"
    said = []
    if entry.landed != LANDED[0]:
        said.append("a kernel landed between its capture and its check")
    if entry.ops and (op := observe.diverged(ops, entry.ops)):
        said.append(op)
    written = sorted((b, i) for b, impls in served.items() for i in impls)
    if written != sorted(entry.served):
        said.append(f"attention as written {written}, captured {sorted(entry.served)}")
    if levels := [
        f"{site} {entry.levels.get(site, 0)} -> {level}"
        for site, level in _levels().items()
        if entry.levels.get(site, 0) != level
    ]:
        said.append("split levels captured -> as written: " + ", ".join(levels))
    if not said:
        return (
            f"the same {len(ops)} ops, attention and split levels: a kernel outside Torch's "
            "dispatcher, or one that chooses by its stream"
        )
    return "the capture ran another program: " + "; ".join(said)


def _capture_verified(
    torch: ModuleType,
    module: Module,
    recorder: _Recorder,
    call: _Call,
    key: tuple[object, ...],
    spec: TreeSpec,
    leaves: list[object],
    placed: _Placed | None,
    seen: _Seen,
    owner: domain.Domain,
    answers: list[object] | None = None,
) -> tuple[_Recording, object, _Replayed] | None:
    """`key`'s graph recorded in its region's pool on this call's argument layout, and replayed
    once on its inputs: the graph, its outputs and the replay's timing, or None (its reason
    recorded, or a later call tries again). Its reads from the device are answered from `answers`;
    with none, the first raises `observe.HostRead`."""
    current: Stream = torch.cuda.current_stream()
    scope = placed[0].graph_pass(placed[1], "") if placed is not None else nullcontext()
    entry: _Recording | None = None
    found: tuple[_Recording, object, _Replayed] | None = None
    try:
        with (
            scope,
            owner.using(),
            recorder.lock,
            request_path.known("cozy_runtime.graphs._record"),
            _fallback(),
        ):
            if recorder.landed != LANDED[0] or (
                recorder.binding is not None and not recorder.binding.valid()
            ):
                recorder.forget()
                return None
            if placed is not None and not placed[0].graph_accounted():
                _failed(module, recorder, key, "driver/context memory is unmeasured")
                return None
            owner.initialize()
            owner.prime_blas()
            # Before any weight moves for it: a pool that can't sit beside its loop's weights
            pool = _pool_need(module, leaves, seen.peak or 0, owner.device)
            if placed is not None and (over := _over_card(owner.device, placed, recorder, pool)):
                _short(module, recorder, key, over)
                return None
            if placed is not None and recorder.binding is None:
                recorder.binding = placed[0].retain(placed[1], ("",))
            weights = (
                recorder.binding.immutable_buffer_ids()
                if recorder.binding is not None
                else frozenset()
            )
            layout = [
                _Leaf(tuple(v.shape), v.stride(), v.dtype, v.device)
                if isinstance(v, torch.Tensor)
                else v
                for v in leaves
            ]
            with ExitStack() as held:
                if recorder.binding is not None:
                    held.enter_context(recorder.binding.prepare(current))
                overlays = _overlay_bindings(recorder) if recorder.binding is not None else ()
                for binding in overlays:  # factors added per call: their component's Regions
                    held.enter_context(binding.prepare(current))
                state = held.enter_context(
                    _capture_state(
                        torch, module, cast("Stream", owner.stream), weights, clone=False
                    )
                )
                served = held.enter_context(attention_ulysses.observing())
                entry = _build(
                    torch, module, recorder, key, owner, placed, call, spec, layout, pool,
                    state, served, overlays=overlays, answers=answers,
                )
            if entry is None:
                return None
            out = entry.output()
            replayed = _Replayed(torch, current)
            # The state it writes outside the call, as the call found it: put back after the
            # check's replay, so the call as written starts where the replay did.
            replayed.saved = [t.clone() for t in entry.writes]
            with _lease(torch, placed, recorder.binding, overlays=entry.overlays):
                replayed.first.record(current)
                began = time.perf_counter()
                entry(leaves, out, written=replayed.inputs)
                replayed.host_ms = (time.perf_counter() - began) * 1e3
                replayed.last.record(current)
            replayed.wrote = [t.clone() for t in entry.writes]
            for tensor, saved in zip(entry.writes, replayed.saved, strict=True):
                tensor.copy_(saved)
            found = (entry, out, replayed)
            return found
    except Exception as exc:
        if isinstance(exc, observe.HostRead | _CaptureEscape):
            raise  # HostRead runs as written first; _CaptureEscape never hides corruption
        if isinstance(exc, Building | StaleBinding):
            _note(recorder, "building", str(exc))
            return None  # a kernel still building, or its weights left: a later call
        if isinstance(exc, _OverCard):
            with recorder.lock:
                _short(module, recorder, key, str(exc))
            return None
        if is_capacity(exc):
            need = recorder.pool.prepared if recorder.pool is not None else 0
            with recorder.lock:
                _short(module, recorder, key, no_room(owner.device, "its capture", need, exc))
            return None
        if fault(exc) in (Fault.STICKY, Fault.DEVICE):
            raise  # the device itself failed: no call as written runs either
        # Anything else is the recording's, never the call's: it runs as written, and the run
        # says why.
        with recorder.lock:
            _failed(module, recorder, key, f"{type(exc).__name__}: {exc}".splitlines()[0][:300])
        return None
    finally:
        if found is None:
            with recorder.lock:
                if entry is not None:
                    entry.close()
                _drop_unused(recorder, owner)


def _drop_unused(recorder: _Recorder, owner: domain.Domain) -> None:
    """A region with no graph keeps no pool and no Regions (held: its lock)."""
    if recorder.recordings:
        return
    if recorder.pool is not None:
        close_pool(recorder.pool, owner.device)
    recorder.pool = None
    if recorder.binding is not None:
        recorder.binding.close()
        recorder.binding = None
    recorder.close_overlays()


def _owner(
    torch: ModuleType, module: Module, recorder: _Recorder, placed: _Placed | None
) -> domain.Domain:
    """The region's graph domain: its placement's device domain, else its own."""
    with recorder.lock:
        if recorder.domain is None:
            recorder.domain = (
                placed[0].graph_domain(placed[1])
                if placed is not None
                else capture_domain(torch, module)
            )
        return recorder.domain


def _structure(recorder: _Recorder, module: Module) -> int:
    """Its modules' classes and forward hooks as one number. Read again when a hook was
    registered or removed (the registration counter and the hooks held), or a class or submodule
    set (`structural`): HiDiffusion swaps SDXL's block classes and adds hooks per request, and a
    graph of the base UNet must never serve it."""
    from torch.utils.hooks import RemovableHandle

    held = recorder.structure
    if held is not None:
        hooks = sum(len(sub._forward_pre_hooks) + len(sub._forward_hooks) for sub in recorder.subs)
        if held[1] == (RemovableHandle.next_id, recorder.structural, hooks):
            return held[0]
    watch = weakref.ref(recorder)
    recorder.subs = list(module.modules())
    for sub in recorder.subs:
        sub.__dict__[_WATCH] = watch  # its sets move the region's generation (`_watching`)
    hooks = sum(len(sub._forward_pre_hooks) + len(sub._forward_hooks) for sub in recorder.subs)
    number = hash(
        tuple(
            (type(sub), id(sub), tuple(sub._forward_pre_hooks), tuple(sub._forward_hooks))
            for sub in recorder.subs
        )
    )
    recorder.structure = (number, (RemovableHandle.next_id, recorder.structural, hooks), "")
    recorder.loras = _loras(module)
    recorder.hooks = _package_hooks(recorder.subs)
    producers = {id(site.producer): site.producer for site in producer_sites(module)}
    recorder.producers = tuple(producers.values())
    return number


#: a module's own bookkeeping, which steers no forward (hooks are the structure's)
_INTERNAL = frozenset(
    {
        "_parameters", "_buffers", "_non_persistent_buffers_set", "_modules",
        "_backward_pre_hooks", "_backward_hooks", "_is_full_backward_hook",
        "_forward_hooks", "_forward_hooks_with_kwargs", "_forward_hooks_always_called",
        "_forward_pre_hooks", "_forward_pre_hooks_with_kwargs", "_state_dict_hooks",
        "_state_dict_pre_hooks", "_load_state_dict_pre_hooks", "_load_state_dict_post_hooks",
    }
)
#: a watched module's region (a weak reference), in its `__dict__`
_WATCH = "_cozy_graph_region"


@functools.cache
def _watching(torch: ModuleType) -> None:
    """Every attribute set on a module of a region moves the region's generation: its graphs'
    read guards are checked again (`_holds`). A class or submodule set moves its structure too
    (`_structure`). Tensors are the observer's (`observe`), and the Runtime's own `_cozy`
    attributes steer no path: a package that sets one is told to rename it (`_reserved`)."""
    module = torch.nn.Module
    original = module.__setattr__

    def __setattr__(self: Module, name: str, value: object) -> None:
        original(self, name, value)
        watch = self.__dict__.get(_WATCH)
        if watch is None or isinstance(value, torch.Tensor):
            return
        if name.startswith("_cozy"):
            caller = sys._getframe(1).f_globals.get("__name__", "")
            if caller.partition(".")[0] not in _OURS:
                _reserved(self, name, caller)
                if (recorder := watch()) is not None and not recorder.reserved:
                    # No read guard sees it, so a replay could serve a call it steers (SDXL's
                    # HiDiffusion seed, Krea 2's control projection): the region runs as written.
                    recorder.reserved = f"a package sets {type(self).__name__}.{name}, which no guard reads"
            return
        recorder = watch()
        if recorder is not None:
            recorder.generation += 1
            if name == "__class__" or isinstance(value, module):
                recorder.structural += 1

    module.__setattr__ = __setattr__  # one patch per process


def _reserved(module: Module, name: str, caller: str) -> None:
    """A package set a `_cozy` attribute, a name the Runtime reserves: no graph's read guard
    sees it, so a replay could serve a call it steers. Said once a name."""
    where = f"{type(module).__name__}.{name}"
    if where in RESERVED:
        return
    RESERVED.add(where)
    say(
        f"reserved:{where}",
        f"[graphs] {caller} set {where}: `_cozy` names are the Runtime's, and graphs don't guard "
        "them; rename it",
    )
    WARNINGS.append(
        recovered("a package set a Runtime-reserved attribute", attribute=where, by=caller)
    )


#: the `_cozy` attributes packages set (`_reserved`), each said once
RESERVED: set[str] = set()


#: each thread whose capture records the module attributes it reads (`_reading`): its reads
_READER: dict[int, dict[tuple[int, str], tuple[Module, str, object, bool]]] = {}
_READING = threading.Lock()
_MISSING = object()


@contextmanager
def _reading(
    torch: ModuleType,
) -> Iterator[dict[tuple[int, str], tuple[Module, str, object, bool]]]:
    """The module attributes this thread's code reads inside, by (module, name): plain values by
    value, other objects (a turbo head armed, a processor) by identity. Submodules are the
    structure's and tensors the observer's. Only a capture runs under it: while one is open,
    every module attribute read in the process goes through a Python function."""
    reads: dict[tuple[int, str], tuple[Module, str, object, bool]] = {}
    me = threading.get_ident()
    with _READING:
        _READER[me] = reads
        if len(_READER) == 1:
            torch.nn.Module.__getattribute__ = _reader(torch)  # removed below
    try:
        yield reads
    finally:
        with _READING:
            del _READER[me]
            if not _READER:
                del torch.nn.Module.__getattribute__


@functools.cache
def _reader(torch: ModuleType) -> Callable[[Module, str], object]:
    module, tensor = torch.nn.Module, torch.Tensor
    get, ident = object.__getattribute__, threading.get_ident

    def __getattribute__(self: Module, name: str) -> object:
        value = get(self, "__dict__").get(name, _MISSING)
        if (
            value is not _MISSING
            and (reads := _READER.get(ident())) is not None
            and name not in _INTERNAL
            and not name.startswith(("_cozy", "__"))
        ):
            if type(value) in _PLAIN:
                reads.setdefault((id(self), name), (self, name, value, True))
            elif not isinstance(value, tensor | module):
                reads.setdefault((id(self), name), (self, name, value, False))
        return get(self, name)

    return __getattribute__


def _holds(recorder: _Recorder, entry: _Recording) -> bool:
    """Whether every module attribute `entry`'s capture read still has its value: checked again
    only when an attribute was set on the region's modules since it last held. A module that has
    died (a copy its call made) holds: nothing can set an attribute on it."""
    if entry.guarded == recorder.generation:
        return True
    for ref, name, value, plain in entry.reads:
        if (module := ref()) is None:
            continue
        now = module.__dict__.get(name, _MISSING)
        if now is value or (plain and type(now) is type(value) and now == value):
            continue
        recorder.moved = f"{type(module).__name__}.{name}"
        what = f"module state {recorder.moved}"
        recorder.changes[what] = recorder.changes.get(what, 0) + 1
        return False
    entry.guarded = recorder.generation
    return True


def _find(
    recorder: _Recorder, key: tuple[object, ...]
) -> tuple[tuple[object, ...], _Recording] | None:
    """`key`'s graph whose read guards hold now, and its handle."""
    for handle in recorder.paths.get(key, ()):
        entry = recorder.recordings[handle]
        if _holds(recorder, entry):
            return handle, entry
    return None


#: graphs one path keeps, one per state of the module attributes it reads; a path that needs
#: another runs as written for the process (a step counter its forward reads)
_VARIANTS = 4


def _state(
    torch: ModuleType, recorder: _Recorder, module: Module
) -> tuple[tuple[object, ...], str]:
    """The key's overlays part, and why the call runs as written ("" when none). The components
    whose factors it adds per call are this call's `recorder.overlays` (`_overlay_bindings`)."""
    owners: list[_Placed] = list(recorder.entered.values())
    part, why = _overlays(recorder.loras, owners)
    recorder.overlays = owners
    return part, why


def _overlay_bindings(recorder: _Recorder) -> tuple[Binding, ...]:
    """The Bindings of the components this call's overlays add factors from, retained once."""
    held = []
    for residency, name in recorder.overlays:
        key = (id(residency), name)
        binding = recorder.overlay_bindings.get(key)
        if binding is None:
            binding = recorder.overlay_bindings[key] = residency.retain(name, ("",))
        held.append(binding)
    return tuple(held)


def _context() -> tuple[tuple[str, object], ...]:
    """The plain values of the context variables a package set: a forward may steer by one
    (H3's `minimax_h3_checked_loop`), and a call under another value takes another path. The
    Runtime's own (`cozy_*`) are in the key where they steer, or never do."""
    return tuple(
        sorted(
            (var.name, value)
            for var, value in contextvars.copy_context().items()
            if type(value) in _PLAIN and not var.name.startswith("cozy")
        )
    )


def _dense(layout: AttentionLayout | None) -> tuple[object, ...] | None:
    """What a dense step's kernels read of its layout: every field but the step itself."""
    if layout is None:
        return None
    return (
        layout.live_tokens,
        layout.protected_prefix,
        layout.step >= layout.dense_until_step,
        layout.dense_paths,
        layout.exact_paths,
        layout.tau,
    )


def _under(
    layout: AttentionLayout, call: _Call, *args: *tuple[Module, *tuple[object, ...]], **kwargs: object
) -> object:
    with attention_scope(layout):
        return call(*args, **kwargs)


def _queue(
    torch: ModuleType,
    module: Module,
    recorder: _Recorder,
    call: _Call,
    key: tuple[object, ...],
    spec: TreeSpec,
    leaves: list[object],
    placed: _Placed | None,
) -> None:
    """A new signature waits for an idle period to record it (`capture_idle`) on its call's own
    inputs (`_kept`), with the plain context variables its call ran under (`_context`), which the
    recording runs under too."""
    layout: list[object] = [
        _Leaf(tuple(v.shape), v.stride(), v.dtype, v.device) if isinstance(v, torch.Tensor) else v
        for v in leaves
    ]
    context = tuple(
        (var, value)
        for var, value in contextvars.copy_context().items()
        if type(value) in _PLAIN and not var.name.startswith("cozy")
    )
    _owner(torch, module, recorder, placed)
    with recorder.lock:
        if (
            key in recorder.queued
            or key in recorder.failed
            or key in recorder.judged
            or key in recorder.impure
            or recorder.churned
        ):
            return
        values, copied, why = _kept(torch, leaves)
        if why:
            recorder.idle_failed.setdefault(key, why)
            return
        pending = recorder.queued[key] = _Pending(
            torch, weakref.ref(module), call, key, spec, layout, context, values, copied
        )
    IDLE.add(pending)


def _kept(
    torch: ModuleType, leaves: list[object]
) -> tuple[list[Tensor | None], list[Event], str]:
    """The call's tensors for its idle recording, each its storage span copied to the host behind
    its stream, an event per device after the copies, and why not ("" when kept): past
    `_IDLE_INPUTS`, only a call records it. An idle recording on invented inputs failed both
    ways: zero indices made P-H3-Image's `index_copy_` race (cr-287), and a zero mask steered
    Anima's encoder down its capture's branch, so a graph serving other bytes passed (cr-300)."""
    spans = [
        (leaf, _span(tuple(leaf.shape), leaf.stride())) if isinstance(leaf, torch.Tensor) else None
        for leaf in leaves
    ]
    total = sum(span * leaf.element_size() for leaf, span in filter(None, spans))
    if total > _IDLE_INPUTS:
        return [], [], (
            f"its inputs are {total / (1 << 20):.0f} MiB, past the "
            f"{_IDLE_INPUTS >> 20} MiB an idle recording keeps: a call records it"
        )
    values: list[Tensor | None] = []
    devices: dict[TorchDevice, None] = {}
    for held in spans:
        if held is None:
            values.append(None)
            continue
        flat = held[0].detach().as_strided((held[1],), (1,))
        values.append(flat.to("cpu", non_blocking=True, copy=True))  # pinned when on a GPU
        if flat.is_cuda:
            devices[flat.device] = None
    copied: list[Event] = []
    for device in devices:
        with torch.cuda.device(device):
            event = torch.cuda.Event()
            event.record()
        copied.append(event)
    return values, copied, ""


#: the most input bytes a queued signature keeps for its idle recording: a short call's are KB to
#: tens of MB (P-H3-Image's DiT step about 30)
_IDLE_INPUTS = 128 << 20


#: `_replay`'s answer when the call runs as written
_EAGER = object()
#: `_replay_call`'s answer when its graph read storage outside the call that is gone
_STALE = object()
#: graphs a region keeps; one more drops the least recently replayed (`_admit`)
_MAX_GRAPHS = 16
#: replays in a row that refill weights before a path runs as written for the process
_REFILLS = 3


def _remove(recorder: _Recorder, handle: tuple[object, ...]) -> None:
    """A graph goes, its executable and static buffers with it (held: the region's lock)."""
    entry = recorder.recordings.pop(handle)
    key = cast("tuple[object, ...]", handle[0])  # a handle is (key, serial)
    held = recorder.paths.get(key)
    if held is not None:
        held.remove(handle)
        if not held:
            del recorder.paths[key]
    entry.finish()
    entry.close()
    recorder.retired += 1


def _expire(recorder: _Recorder, handle: tuple[object, ...], owner: domain.Domain) -> None:
    """A graph goes: storage it read outside the call is gone (held: the region's lock)."""
    _remove(recorder, handle)
    recorder.expired += 1
    _drop_unused(recorder, owner)


def _admit(recorder: _Recorder, key: tuple[object, ...], entry: _Recording) -> None:
    """`entry` serves `key` while its read guards hold; past `_MAX_GRAPHS` the least recently
    replayed goes (held: lock)."""
    entry.used, entry.guarded = recorder.attempts, recorder.generation
    while len(recorder.recordings) >= _MAX_GRAPHS:
        _remove(recorder, min(recorder.recordings, key=lambda h: recorder.recordings[h].used))
    recorder.serial += 1
    handle = (key, recorder.serial)
    recorder.recordings[handle] = entry
    recorder.paths.setdefault(key, []).append(handle)


def sweep(root: Module) -> None:
    """At an attempt's start: graphs whose outside storage is gone go now, their static inputs
    with them (a loop's graphs, once its tables are freed)."""
    recorder = _RECORDERS.get(root)
    if recorder is None or recorder.domain is None or not recorder.recordings:
        return
    with recorder.domain.using(), recorder.lock:
        for handle in [h for h, entry in recorder.recordings.items() if not entry.live()]:
            _expire(recorder, handle, recorder.domain)


def _replay_call(
    torch: ModuleType,
    module: Module,
    recorder: _Recorder,
    key: tuple[object, ...],
    leaves: list[object],
    placed: _Placed | None,
    audit: list[_Audit] | None = None,
) -> object:
    """The call replayed in its component's pass, serialized on the device, or `_EAGER`: its
    graphs retired (a kernel landed, a changed fill), or no room to prepare its weights. With
    `audit` (gates), the state its graph writes is kept first, for the caller to run the call as
    written from it (`_Audit.compare`, outside the region's lock)."""
    owner = recorder.domain
    assert owner is not None
    scope = placed[0].graph_pass(placed[1], "") if placed is not None else nullcontext()
    with scope, owner.using(), recorder.lock:
        stale = (
            recorder.landed != LANDED[0]
            or (placed is not None and recorder.binding is not None and not recorder.binding.valid())
            or any(not binding.valid() for binding in recorder.overlay_bindings.values())
        )
        if stale:
            recorder.forget()  # in flight, it goes at a later call; as written meanwhile
            _note(recorder, "retired", "a kernel landed or its weights changed")
            return _EAGER
        attempt = placed[0].attempts if placed is not None else recorder.attempts
        if recorder.waiting.get(key) == attempt:
            _note(recorder, "waiting")
            return _EAGER
        found = _find(recorder, key)
        if found is None:
            return _STALE  # no graph of this path holds now: this call records one
        handle, entry = found
        if not entry.live():
            _expire(recorder, handle, owner)
            return _STALE
        entry.used = recorder.attempts
        if placed is not None and recorder.binding is None:
            recorder.binding = placed[0].retain(placed[1], ("",))
        if audit is not None:
            audit.append(_Audit(torch, entry, leaves))
        try:
            result = _replay(torch, leaves, placed, recorder, key, entry, attempt)
        except _Diverged as exc:
            # These inputs take another path as written: the call serves as written, and the path
            # runs as written for the process (it decides by its inputs' values).
            _failed(module, recorder, key, str(exc), None)
            for handle in list(recorder.paths.get(key, ())):
                _remove(recorder, handle)
            _drop_unused(recorder, owner)
            return _EAGER
        if result is _STALE:
            _expire(recorder, handle, owner)
        return result


class _Audit:
    """A gate's check of one replay: the state its graph writes (foreign tensors, written inputs)
    as the call found it, so the call as written can run from there after the replay."""

    def __init__(self, torch: ModuleType, entry: _Recording, leaves: list[object]) -> None:
        self.torch, self.entry = torch, entry
        self.written = [cast("Tensor", leaves[i]) for i in entry.arg_writes]
        self.writes = [t.clone() for t in entry.writes]
        self.inputs = [t.clone() for t in self.written]

    def compare(
        self,
        module: Module,
        recorder: _Recorder,
        key: tuple[object, ...],
        replayed: object,
        call: Callable[[], object],
    ) -> object:
        """The call as written, run from the state the replay found and compared with it: a
        difference drops the path's graphs for the process (`replay_mismatch`). It serves."""
        entry = self.entry
        wrote = [t.clone() for t in entry.writes]
        inputs = [t.clone() for t in self.written]
        tensors, saved = (*entry.writes, *self.written), (*self.writes, *self.inputs)
        for tensor, before in zip(tensors, saved, strict=True):
            tensor.copy_(before)
        result = recorder.eager.run(self.torch, call)
        differs = vt.replay_differs(result, replayed)
        if not differs and (state := vt.replay_differs(entry.writes, wrote)):
            differs = f"the state it writes outside the call: {state}"
        if not differs and (changed := vt.replay_differs(self.written, inputs)):
            differs = f"the inputs it writes: {changed}"
        if differs:

            def again() -> object:
                served = [t.clone() for t in tensors]
                for tensor, before in zip(tensors, saved, strict=True):
                    tensor.copy_(before)
                try:
                    return call()
                finally:
                    for tensor, left in zip(tensors, served, strict=True):
                        tensor.copy_(left)

            differs += "; " + _explain(self.torch, entry, result, again)
            with recorder.lock:
                _failed(module, recorder, key, f"audit: {differs}", "replay_mismatch")
                for handle in list(recorder.paths.get(key, ())):
                    _remove(recorder, handle)
        else:
            _note(recorder, "audited")
        return result


def _replay(
    torch: ModuleType,
    leaves: list[object],
    placed: _Placed | None,
    recorder: _Recorder,
    key: tuple[object, ...],
    entry: _Recording,
    attempt: int,
) -> object:
    """The call replayed, or `_EAGER`. Its results leave the component (a package's loop may
    keep them past its next call): they are copied out, allocated before the physical lease so
    admission sees their segments. varena refusing its weights room, this call runs as written
    and its graphs stay; weights that changed retire them at the next call (`_replay_call`)."""
    out = entry.output()
    missed: list[int] = []
    try:
        began = time.perf_counter()
        lease = _lease(torch, placed, recorder.binding, missed, entry.overlays)
        lease.__enter__()
        recorder.prepare_ms += (time.perf_counter() - began) * 1e3
    except StaleBinding as exc:
        _note(recorder, "building", str(exc))
        return _EAGER
    except varena.Exhausted as exc:  # before the replay
        why = no_room(entry.owner.device, "its weights", 0, exc)
        _refused(recorder, placed, why)
        safeguard("no_room", why)
        _note(recorder, "no_room", why)
        return _EAGER
    try:
        result = recorder.replayed.run(torch, lambda: entry(leaves, out))
    except StaleBinding as exc:  # a retained state it reads ended or moved
        _note(recorder, "building", str(exc))
        return _STALE
    except _PoolShort as exc:  # before the replay, as its weights' refusal is
        why = str(exc)
        _refused(recorder, placed, why)
        safeguard("no_room", why)
        _note(recorder, "no_room", why)
        return _EAGER
    finally:
        lease.__exit__(None, None, None)
    recorder.gap = ""
    recorder.replays += 1
    if recorder.recorded_in != _BUDGET.request:
        recorder.churn, recorder.churned = 0, ""  # a graph outlived its request
    recorder.replayed_in = _BUDGET.request
    _note(recorder, "replayed")
    recorder.copy_bytes += entry.copied
    entry.refilled = entry.refilled + 1 if missed and missed[0] else 0
    if entry.refilled >= _REFILLS:
        # Its weights leave between its calls (another component takes their room each step): a
        # replay refills all of them before it starts, where the call as written streams them
        # behind its compute. The path runs as written for the process.
        why = f"its weights leave between calls: {entry.refilled} replays in a row refilled them"
        recorder.judged[key] = recorder.gap = why
        recorder.codes[key] = "no_room"
        for handle in list(recorder.paths.get(key, ())):
            _remove(recorder, handle)
        _drop_unused(recorder, entry.owner)
    return result


def _capture_pending(pending: _Pending) -> bool:
    """An idle period's job: `pending`'s signature recorded, or ruled out (`_record`). False
    waits for a later period: only its first call measured, or a placed region's pages not
    resident. No room queues it again at its next call (`_short`); anything else that fails it
    ends it, and the run says why: never retried."""
    torch, module = pending.torch, pending.module()
    recorder = _RECORDERS.get(module) if module is not None else None
    if recorder is None or recorder.queued.get(pending.key) is not pending:
        return True  # released, or its graphs dropped since it queued: its next call queues
    if pending.key in recorder.judged or pending.key in recorder.impure:
        with recorder.lock:  # its own call changes its key (`_settle`)
            recorder.queued.pop(pending.key, None)
        return True
    submit = recorder.eager.submit_ms()
    if submit is None:
        return False
    seen = recorder.seen.get(pending.key)
    if seen is not None and (took := seen.device_ms()) is not None and took > _IDLE_MS:
        # Its warm-up, capture and check would hold the idle device three calls this long (an
        # H3 DiT step: 34 s) through any request that arrives: its next call records it.
        recorder.idle_failed[pending.key] = f"a {took:.0f} ms call is too long to record at idle"
        recorder.queued.pop(pending.key, None)
        return True
    placed, owner = PLACED.get(module), recorder.domain
    assert owner is not None
    device = next(leaf.device for leaf in pending.leaves if isinstance(leaf, _Leaf))
    with torch.cuda.device(device), owner.using(), recorder.lock:
        if recorder.landed != LANDED[0] or (
            recorder.binding is not None and not recorder.binding.valid()
        ):
            return recorder.forget()  # its queue went with its graphs
        if placed is not None:
            if recorder.binding is None:
                recorder.binding = placed[0].retain(placed[1], ("",))
            if not placed[0].graph_resident(recorder.binding):
                return False
        idle = placed[0].graph_idle() if placed is not None else nullcontext()
        try:
            # Each step that runs no torch op of its own looks for a command first: handles,
            # a capture, a replay check and its timing hold the host where no op yields.
            IDLE.check()
            owner.initialize()
            owner.prime_blas()  # before the idle request: Torch owns the shared workspaces
            with idle:
                # cast: its recorder is the live module's (above)
                done = _record(torch, cast("Module", module), pending, recorder, placed, submit)
        except Building:
            return False  # a cold probe postpones capture without consuming the signature
        except Exception as exc:  # the signature runs as written; the period goes on
            if isinstance(exc, Yielded | _CaptureEscape) or fault(exc) in (
                Fault.STICKY,
                Fault.DEVICE,
            ):
                raise
            why = f"{type(exc).__name__}: {exc}"[:300]
            if is_capacity(exc):
                done = _short(cast("Module", module), recorder, pending.key, why, idle=True)
            else:
                _failed(cast("Module", module), recorder, pending.key, why, idle=True)
                done = True
        if done:
            recorder.queued.pop(pending.key, None)
        return done


def _record(
    torch: ModuleType,
    module: Module,
    pending: _Pending,
    recorder: _Recorder,
    placed: _Placed | None,
    submit: float,
) -> bool:
    """Records `pending`'s signature at idle as a call records it, later: on its call's own
    inputs (`_kept`), the call as written first, measured, its device reads answering the capture's,
    then the capture in its region's capture pool, kept when its replay is bit for bit equal to the
    call as written (a difference explains itself, `_explain`). Its pool gets one
    free run of `vt.pool_bytes` of the warm-up's peak beside what the pool holds, more if the
    capture takes more (`capture`). No room for its weights, warm-up, pool or capture: it runs as
    written until a call records it, the run says what it needed, and its next call queues it
    again (`_short`). False tries again at a later period (a kernel building, its weights left)."""
    key, call, owner = pending.key, pending.call, recorder.domain
    assert owner is not None
    current: Stream = torch.cuda.current_stream()
    entry: _Recording | None = None
    recorder.capture_attempts += 1
    began = time.perf_counter()
    stage, need = "its weights", 0
    try:
        parts, why = _state(torch, recorder, module)
        held = cast("_Parts", key[-1])
        if why or parts != held.state or _hosted(torch, recorder, module) != held.host:
            # A call's host state (its overlays, context objects, producers' request states)
            # is its request's: only a call records it.
            recorder.idle_failed[key] = why or "its host state at idle is not its call's"
            return True
        if placed is not None and not placed[0].graph_accounted():
            _failed(module, recorder, key, "driver/context memory is unmeasured", idle=True)
            return True
        if placed is not None:
            # Before its weights or warm-up take room: a pool known not to fit beside them
            seen = recorder.seen.get(key)
            last = seen.peak if seen is not None and seen.peak is not None else 0
            known = _pool_need(module, pending.leaves, last, owner.device)
            if over := _over_card(owner.device, placed, recorder, known):
                return _short(module, recorder, key, over, idle=True)
        scope = placed[0].graph_pass(placed[1], "") if placed is not None else nullcontext()
        lease = recorder.binding.prepare(current) if recorder.binding is not None else nullcontext()
        with ExitStack() as entered:
            entered.enter_context(scope)
            entered.enter_context(lease)
            entered.enter_context(_fallback())
            stage = "its warm-up"
            # Its weights are inputs, checked by identity and version: a copy of each held
            # beside them took the room a capped card's warm-up needed (SDXL at 6 GiB).
            weights = (
                recorder.binding.immutable_buffer_ids()
                if recorder.binding is not None
                else frozenset()
            )
            # cast: `_capture_pending` initialized the domain
            stream = cast("Stream", owner.stream)
            state = entered.enter_context(_capture_state(torch, module, stream, weights))
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                # The call as written runs with ordinary Torch allocations, before graph-private
                # storage, on its call's own inputs.
                for event in pending.copied:
                    event.synchronize()
                warming = _WARMING.set(True)
                made = _made()
                try:
                    with _measured(owner.device) as peak:  # what its capture allocates
                        inputs: list[Tensor | None] = [
                            _restored(torch, v, value) if isinstance(v, _Leaf) else None
                            for v, value in zip(pending.leaves, pending.values, strict=True)
                        ]
                        cargs, ckwargs = _arguments(torch, pending.spec, pending.leaves, inputs)
                        took, metered = time.perf_counter(), IDLE.metered_ms
                        mode, answers = observe.reads(torch)
                        with cast("AbstractContextManager[object]", mode):
                            eager = call(module, *cargs, **ckwargs)
                        took = (time.perf_counter() - took) * 1e3
                    if not _clonable(torch, eager):
                        _failed(module, recorder, key, "output is not a tensor tree", None)
                        return True  # a property of the code: no call records it either
                finally:
                    _WARMING.reset(warming)
                waited = IDLE.metered_ms - metered
                recorder.bound[key] = (submit, took, waited, None)
                if not peak:
                    recorder.idle_failed[key] = "its warm-up's working memory was not measured"
                    return True
                if _made() != made:
                    return _short(module, recorder, key, _HOSTED, idle=True)
                IDLE.check()
                stage = "its capture"
                need = _pool_need(module, pending.leaves, peak[0], owner.device)
                with attention_ulysses.observing() as served:
                    entry = _build(
                        torch, module, recorder, key, owner, placed, call, pending.spec,
                        pending.leaves, need, state, served, idle=True, answers=answers,
                    )
                stage, need = "its replay check", 0
                if entry is None:
                    return True
                IDLE.check()
                replayed = entry(inputs, entry.output())
                if differs := vt.replay_differs(eager, replayed):
                    differs += "; " + _explain(
                        torch, entry, eager, lambda: call(module, *cargs, **ckwargs)
                    )
                    _failed(module, recorder, key, differs, "replay_mismatch", idle=True)
                    return True
                if not AUDIT:  # an audit sets its replays beside them (`_Audit`)
                    entry.ops, entry.levels = [], {}
                if not _faster(torch, recorder, key, entry, inputs):
                    return True
        _admit(recorder, key, entry)
        entry = None
        recorder.short.pop(key, None)
        recorder.captures += 1
        recorder.capture_each.append(round((time.perf_counter() - began) * 1e3, 3))
        return True
    except Exception as exc:
        if isinstance(exc, Building | StaleBinding):
            return False  # a kernel still building, or its weights left: a later period
        if isinstance(exc, _OverCard):
            return _short(module, recorder, key, str(exc), idle=True)
        if is_capacity(exc):
            if stage == "its capture" and recorder.pool is not None:
                need = recorder.pool.prepared
            return _short(module, recorder, key, no_room(owner.device, stage, need, exc), idle=True)
        if not isinstance(exc, domain.Unavailable):
            raise
        why = f"{type(exc).__name__}: {exc}".splitlines()[0][:300]
        _failed(module, recorder, key, why, idle=True)
        return True
    finally:
        recorder.capture_ms += (time.perf_counter() - began) * 1e3
        if entry is not None:
            entry.close()
        if not recorder.recordings:
            if recorder.pool is not None:
                close_pool(recorder.pool, owner.device)
            recorder.pool = None
            if recorder.binding is not None:
                # A rejected warm-up keeps no Regions when no executable reads them.
                recorder.binding.close()
                recorder.binding = None
            recorder.close_overlays()


def _build(
    torch: ModuleType,
    module: Module,
    recorder: _Recorder,
    key: tuple[object, ...],
    owner: domain.Domain,
    placed: _Placed | None,
    call: _Call,
    spec: TreeSpec,
    layout: list[object],
    reserve: int,
    state: _State,
    served: Seen,
    *,
    idle: bool = False,
    overlays: tuple[Binding, ...] = (),
    answers: list[object] | None = None,
) -> _Recording | None:
    """`call` recorded on static inputs of `layout` in its region's pool, `reserve` bytes of it
    prepared first; None when it can't be kept, its reason recorded: the capture refused it
    (`capture_refused`), recording changed the model's state, or its output is no tensor tree.
    The caller holds the region's weights, and `state` is the model's before recording. Its
    Python runs as written (`_as_written`), its reads from the device answered from `answers`,
    its call as written's; with none, a call's capture raises `observe.HostRead` at the first,
    for the call to run as written first (`_capture_call`), and an idle one is refused."""
    pool = recorder.pool
    if pool is None:
        pool = recorder.pool = (
            placed[0].graph_pool(placed[1])
            if placed is not None
            else domain.Pool(torch.cuda.graph_pool_handle())
        )
    # Its static inputs are the pool's, made in the capture (an allocation launches nothing),
    # so their storage stays owned with the graph.
    statics: list[Tensor | None] = []
    outputs: list[object] = []
    observed: list[observe.Observed] = []
    reads: list[tuple[Module, str, object, bool]] = []
    weights = _weights(torch, module, recorder.binding, overlays)
    from cozy_runtime.internal import residency  # loaded by any placement

    retained = residency.kept_ranges()

    captured = False

    def step() -> None:
        nonlocal captured
        captured = True
        try:
            statics.extend(_static(torch, v) if isinstance(v, _Leaf) else None for v in layout)
            sargs, skwargs = _arguments(torch, spec, layout, statics)
            mode, seen = observe.observer(torch, statics, weights, retained, answers)
            observed[:] = [seen]
            written = _AS_WRITTEN.set(True)
            try:
                with cast("AbstractContextManager[object]", mode), _reading(torch) as read:
                    outputs.append(call(module, *sargs, **skwargs))
            finally:
                _AS_WRITTEN.reset(written)
            reads[:] = read.values()
        except BaseException:  # a short capture's go before it runs again
            statics.clear()
            outputs.clear()
            observed.clear()
            reads.clear()
            raise

    def discard() -> None:
        nonlocal captured
        statics.clear()
        outputs.clear()
        observed.clear()
        reads.clear()
        state.restore()
        if captured:
            captured = False
            _check_capture_escaped(module, pool, owner.device)

    def on_retry() -> None:
        nonlocal captured
        statics.clear()
        outputs.clear()
        observed.clear()
        reads.clear()
        state.revert()
        if captured:
            captured = False
            _check_capture_escaped(module, pool, owner.device)

    _as_written()
    host = _hosted(torch, recorder, module)
    fits = _fits(module, recorder, owner.device, placed, layout) if placed is not None else None
    try:
        graph, why = capture(
            torch,
            step,
            pool,
            owner,
            reserve,
            alone=not recorder.recordings,
            fits=fits,
            on_retry=on_retry,
        )
    except observe.HostRead as read:
        unwind(read)  # the stopped capture's tensors leave its pool
        discard()
        if answers is None:
            raise
        graph, why = None, f"it reads a value from the device its call as written didn't ({read})"
    except BaseException as exc:
        if not isinstance(exc, _CaptureEscape) and fault(exc) not in (Fault.STICKY, Fault.DEVICE):
            unwind(exc)
            discard()
        raise
    unanswered = observed[0].unanswered if observed else ""
    if graph is not None and unanswered and answers is None:
        graph.reset()  # a library caught its `HostRead` and went on
        discard()
        raise observe.HostRead(unanswered)
    if graph is None:
        discard()
        _failed(module, recorder, key, why, idle=idle)
        return None
    if placed is not None and (pool_key := _pool_key(module, layout, owner.device)):
        from cozy_runtime.internal.execution import rungs  # with Torch

        rungs.put(pool_key, pool.mapped)  # the measured pool: the next process judges by it
    if moved := _moved(host, _hosted(torch, recorder, module)):
        # Its Python changed host state as it ran (a cache it fills, a counter): a replay
        # would skip that. Only state it reads and leaves alone is safe to freeze.
        graph.reset()
        discard()
        why = f"its forward changes host state as it runs: {moved}"
        (recorder.idle_failed if idle else recorder.judged)[key] = recorder.gap = why
        if not idle:
            recorder.codes[key] = "refused"
            _note(recorder, "refused", why)
        return None
    if changed := state.restore():
        graph.reset()
        discard()
        recorder.judged[key] = recorder.gap = f"recording it changed the model's state: {changed}"
        recorder.codes[key] = "refused"
        _note(recorder, "refused", recorder.gap)
        return None
    if not _clonable(torch, outputs[0]):
        graph.reset()
        discard()
        _failed(module, recorder, key, "captured output is not a tensor tree", None, idle=idle)
        return None
    seen = observed[0]
    why = seen.refusal() or (
        "it writes its inputs or state outside its call: a call records it"
        if idle and (seen.arg_writes or seen.writes)
        else ""
    )
    if why:
        graph.reset()
        discard()
        (recorder.idle_failed if idle else recorder.judged)[key] = recorder.gap = why
        if not idle:
            recorder.codes[key] = "refused"
            _note(recorder, "refused", why)
        return None
    entry = _Recording(torch, graph, pool, statics, outputs[0], key, served, owner, seen)
    entry.overlays = overlays
    entry.reads = tuple(
        (weakref.ref(module), name, value, plain) for module, name, value, plain in reads
    )
    reads.clear()
    if entry.scratch_declined:
        held = [t for t in entry.inputs if t is not None]
        held += [
            t for t in torch.utils._pytree.tree_leaves(entry.outputs) if isinstance(t, torch.Tensor)
        ]
        held += [read for read, _ in entry.values]
        held += [base for t in held if (base := t._base) is not None]
        try:
            _check_capture_escaped(module, pool, owner.device, held)
        except _CaptureEscape:
            entry.close()
            raise
    return entry


def _weights(
    torch: ModuleType, module: Module, binding: Binding | None, overlays: tuple[Binding, ...] = ()
) -> list[tuple[int, int]]:
    """The address ranges of what a capture of `module` may read as its weights: its binding's
    Regions and computed tensors, its own parameters and buffers bound now, and the Regions of
    the overlays whose factors it adds per call (held with it at each replay)."""
    spans = observe.ranges((*module.parameters(), *module.buffers()))
    for held in (binding, *overlays) if binding is not None else ():
        spans += observe.ranges(held.computed)
        spans += [(r.ptr, r.ptr + r.allocated_bytes) for r in held.regions or () if r.ptr]
    return observe.merge(spans)


@contextmanager
def _capture_state(
    torch: ModuleType,
    module: Module,
    stream: Stream,
    weights: frozenset[int],
    *,
    clone: bool = True,
) -> Iterator[_State]:
    """Restore warm-up state and join its stream before the prepared weight lease ends."""
    current: Stream
    state: _State | None
    current, state = torch.cuda.current_stream(), None
    try:
        state = _State(torch, module, immutable_buffers=weights, clone=clone)
        yield state
    finally:
        current.wait_stream(stream)
        settling = _SETTLING.set(True)
        try:
            if state is not None:
                state.restore()
        finally:
            _SETTLING.reset(settling)


def _package_hooks(subs: Iterable[Module]) -> tuple[object, ...]:
    """The forward hooks packages put on these modules (not a LoRA overlay's, which
    `_overlays` keys, nor the Runtime's or TensorFS's own)."""
    found = []
    for sub in subs:
        for hooks in (sub._forward_pre_hooks, sub._forward_hooks):
            for hook in hooks.values():
                if callable(getattr(hook, "lora_factors", None)):
                    continue
                if not getattr(hook, "__module__", "").startswith(("tensorfs.", "cozy_runtime.")):
                    found.append(hook)
    return tuple(found)


class _Unkeyed(Exception):
    """A host value no key can hold exactly (`_shallow`): its region's call runs as written."""


#: each weakly referable object a key holds by what it is: its number, given once and never to
#: another object. An `id` goes to the next object made at its address: a fresh value each step
#: met an earlier step's key and would have replayed its graph, with the old value in it.
_NUMBERS: dict[int, tuple[weakref.ref[object], int]] = {}
_NUMBER = itertools.count(1)


def _same(value: object) -> int | None:
    """`value`'s number while it lives; None when it can't be weakly referenced."""
    at = id(value)
    held = _NUMBERS.get(at)
    if held is not None and held[0]() is value:
        return held[1]
    try:
        ref = weakref.ref(value, functools.partial(_gone, at))
    except TypeError:
        return None
    number = next(_NUMBER)
    _NUMBERS[at] = (ref, number)
    return number


def _gone(at: int, ref: weakref.ref[object]) -> None:
    held = _NUMBERS.get(at)
    if held is not None and held[0] is ref:
        _NUMBERS.pop(at, None)


class _Held:
    """An object that can't be weakly referenced, as a key part by what it is: the key holds
    it, so its address is its own while the key lives."""

    __slots__ = ("value",)

    def __init__(self, value: object) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Held) and other.value is self.value

    def __hash__(self) -> int:
        return id(self.value)


def _one(value: object) -> object:
    """An object as a key part by what it is, never by an address another can take."""
    number = _same(value)
    return number if number is not None else _Held(value)


def _spend(room: list[int], items: int, value: object) -> None:
    """`items` more values read for one key part; past `_ROOM`, no key holds it."""
    room[0] -= items
    if room[0] < 0:
        raise _Unkeyed(f"a {type(value).__name__} of {items} items, past the {_ROOM} a key reads")


def _frozen(value: object) -> object:
    return tuple(_frozen(v) for v in value) if isinstance(value, list) else value


def _alike(a: object, b: object, depth: int = 0) -> bool:
    """Whether two values bound to a module attribute are the same to its forward: one object,
    equal plain values, or containers of such two levels down. Tensors and other objects only
    as one object."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if type(a) in _PLAIN or isinstance(a, complex | bytes | range | slice):
        return a == b
    if depth > 1:
        return False
    if isinstance(a, list | tuple):
        other = cast("Sequence[object]", b)
        return len(a) == len(other) and all(
            _alike(x, y, depth + 1) for x, y in zip(a, other, strict=True)
        )
    if isinstance(a, dict):
        table = cast("dict[object, object]", b)
        return len(a) == len(table) and all(
            k in table and _alike(v, table[k], depth + 1) for k, v in a.items()
        )
    if isinstance(a, set | frozenset):
        return a == b
    return False


def _shallow(
    torch: ModuleType,
    value: object,
    depth: int = 0,
    room: list[int] | None = None,
    seen: set[int] | None = None,
) -> object:
    """A host value as a key part, by what a forward can decide or read from it: plain values
    and numbers by value (a numpy scalar, a small array, a `slice`); a CUDA tensor by its
    address and layout (a graph reads that address), a small host tensor by its values; a
    module by what it is (`_State` and `_reading` track its attributes); a function by its code,
    the object it is bound to and its closure; any other object by its type and fields and a
    container by its items while `_ROOM` values hold them all: one longer, deeper or cyclic is
    `_Unkeyed`, and its call runs as written (never silently collapsing a nested mutable object
    like a `DynamicCache` layer into its identity: var-039)."""
    if type(value) in _PLAIN or isinstance(value, torch.dtype | torch.device):
        return value
    if depth > _DEEP:  # a closure that holds itself, a container in itself
        raise _Unkeyed(f"a {type(value).__name__} nested past {_DEEP} levels")
    if room is None:
        room = [_ROOM]
    if seen is None:
        seen = set()
    if isinstance(value, torch.nn.Module):
        return (type(value), _one(value))
    if isinstance(value, torch.Tensor):
        try:
            layout = (tuple(value.shape), value.stride(), value.dtype)
            if value.is_cuda or value.numel() > _SHALLOW_ITEMS:
                return ("tensor", value.device, value.data_ptr(), *layout)
            return ("tensor", *layout, tuple(value.flatten().tolist()))
        except (RuntimeError, NotImplementedError):  # a wrapper subclass with no storage
            return ("tensor", _one(value))
    if type(value).__module__ == "numpy":
        # A numpy scalar is no plain float and can't be weakly referenced: by value, as a small
        # array is. A larger array by what it is, as a larger host tensor.
        size = getattr(value, "size", None)
        kind = getattr(getattr(value, "dtype", None), "kind", None)
        listed = getattr(value, "tolist", None)
        if (
            isinstance(size, int)
            and size <= _SHALLOW_ITEMS
            and kind in ("b", "i", "u", "f", "c", "S", "U")
            and callable(listed)
        ):
            dtype = str(getattr(value, "dtype", ""))
            return (type(value), getattr(value, "shape", ()), dtype, _frozen(listed()))
        return (type(value), _one(value))
    # A subclass of a plain type (an IntEnum), and the plain types `_PLAIN` leaves out: by value.
    if isinstance(value, int):
        return (type(value), int(value))
    if isinstance(value, float):
        return (type(value), float(value))
    if isinstance(value, complex):
        return (type(value), complex(value))
    if isinstance(value, str):
        return (type(value), str(value))
    if isinstance(value, bytes):
        return (type(value), bytes(value))
    if isinstance(value, type | types.ModuleType):
        # A class, a module (one a hook's closure holds): what it is, not the hundreds of names
        # in it.
        return (type(value), _one(value))
    if isinstance(value, enum.Enum):
        return (type(value), value.name, _shallow(torch, value.value, depth + 1, room, seen))
    if isinstance(value, slice):
        return (
            slice,
            _shallow(torch, value.start, depth + 1, room, seen),
            _shallow(torch, value.stop, depth + 1, room, seen),
            _shallow(torch, value.step, depth + 1, room, seen),
        )
    if isinstance(value, range):
        return (range, value.start, value.stop, value.step)
    at = id(value)
    if at in seen:
        raise _Unkeyed(f"a cyclic {type(value).__name__}")
    if isinstance(value, functools.partial):
        seen.add(at)
        try:
            return (
                "partial",
                _shallow(torch, value.func, depth + 1, room, seen),
                tuple(_shallow(torch, a, depth + 1, room, seen) for a in value.args),
                tuple(
                    (k, _shallow(torch, v, depth + 1, room, seen))
                    for k, v in sorted(value.keywords.items())
                ),
            )
        finally:
            seen.discard(at)
    function = getattr(value, "__func__", value)
    code = getattr(function, "__code__", None)
    if code is not None:
        cells = getattr(function, "__closure__", None) or ()
        to = getattr(value, "__self__", None)
        seen.add(at)
        try:
            bound: object = None
            if to is not None:
                # The object it is bound to by what it is; one with no number of its own (a slotted
                # object), by its fields.
                its = _same(to)
                bound = its if its is not None else _shallow(torch, to, depth + 1, room, seen)
            return (
                "function",
                _one(code),
                bound,
                tuple(
                    _shallow(torch, c.cell_contents, depth + 1, room, seen)
                    for c in cells
                    if _filled(c)
                ),
            )
        finally:
            seen.discard(at)
    owner = getattr(value, "__self__", None)
    named = getattr(value, "__name__", None)
    if owner is not None and isinstance(named, str) and callable(value):
        # A builtin's bound method is made anew at each access: by its name and its object.
        number = _same(owner)
        return (
            "method",
            named,
            number if number is not None else _shallow(torch, owner, depth + 1, room, seen),
        )
    if isinstance(value, set | frozenset):
        return (type(value), _one(value), len(value))
    if isinstance(value, list | tuple | dict):
        if depth > 1 or len(value) > _SHALLOW_ITEMS:
            _spend(room, len(value), value)
        seen.add(at)
        try:
            items = value.items() if isinstance(value, dict) else enumerate(value)
            return (
                type(value),
                tuple((k, _shallow(torch, v, depth + 1, room, seen)) for k, v in items),
            )
        finally:
            seen.discard(at)
    raw = getattr(value, "__dict__", None)
    fields: dict[str, object] = dict(raw) if raw else {}
    for cls in type(value).__mro__:
        slots = cls.__dict__.get("__slots__", ())
        for slot in (slots,) if isinstance(slots, str) else slots:
            if slot in ("__dict__", "__weakref__"):
                continue
            attr = (
                f"_{cls.__name__.lstrip('_')}{slot}"
                if slot.startswith("__") and not slot.endswith("__")
                else slot
            )
            if attr not in fields and hasattr(value, attr):
                fields[attr] = getattr(value, attr)
    if not fields:  # nothing to read: what it is
        return (type(value), _one(value))
    if depth > 1 or len(fields) > _SHALLOW_ITEMS:
        _spend(room, len(fields), value)
    seen.add(at)
    try:
        return (
            type(value),
            tuple(
                (n, _shallow(torch, v, depth + 1, room, seen))
                for n, v in sorted(fields.items())
            ),
        )
    finally:
        seen.discard(at)


#: the items a container (or a host tensor) may hold for `_shallow` to key each within two
#: levels; the values one key part may read past that, in longer or deeper lists, tuples and
#: dicts; and the levels it may go down at all
_SHALLOW_ITEMS, _ROOM, _DEEP = 8, 1024, 32


def _moved(before: tuple[object, ...], after: tuple[object, ...]) -> str:
    """The first part of a `_host` key that differs between two reads ("" when none)."""
    for a, b in zip(before, after, strict=False):
        if a != b:
            if isinstance(a, tuple) and a and isinstance(a[0], str):
                return a[0]
            return "a hook's closure"
    return "" if len(before) == len(after) else "its hooks"


def _filled(cell: object) -> bool:
    try:
        _ = cell.cell_contents  # type: ignore[attr-defined]  # a closure cell
    except ValueError:
        return False
    return True


#: the modules whose objects a context variable may hold without steering a forward: Python's,
#: the Runtime's (its own context is keyed where it steers) and torch's
_OURS = frozenset({"builtins", "cozy_runtime", "tensorfs", "torch"})


def _hosted(torch: ModuleType, recorder: _Recorder, module: Module) -> tuple[object, ...]:
    """`_host`; when a value in it can't be keyed now, a part equal to no key's that says so."""
    try:
        return _host(torch, recorder, module)
    except _Unkeyed as unkeyed:
        return ((f"a host value no key can hold ({unkeyed})", next(_NUMBER)),)


def _host(torch: ModuleType, recorder: _Recorder, module: Module) -> tuple[object, ...]:
    """What a forward decides by on the host beside its arguments and module attributes, as a
    key part: the context variables a package set to objects (H3's carry and key-mean slot), the
    request states of the attention producers serving its sites (H3's carried sites, its rope
    presentation), and the closures of its package hooks. A step whose host state differs takes
    another path; one whose state changes every call never records, and says which."""
    context = tuple(
        (var.name, _shallow(torch, value))
        for var, value in contextvars.copy_context().items()
        if type(value).__module__.partition(".")[0] not in _OURS and not var.name.startswith("cozy")
    )
    producers = tuple(
        (producer.name, _shallow(torch, producer.request_state()))
        for producer in recorder.producers
    )
    hooks = tuple(_shallow(torch, hook) for hook in recorder.hooks)
    return tuple(sorted(context, key=lambda kv: kv[0])) + producers + hooks


class _Loras(NamedTuple):
    """A component's LoRA overlay hooks: `lora.Sites` (each asked once a call) and the rest."""

    sites: tuple[tuple[lora.Sites, tuple[object, ...]], ...]
    hooks: tuple[tuple[str, object], ...]


def _loras(module: Module) -> _Loras:
    sites: dict[int, tuple[lora.Sites, list[object]]] = {}
    hooks: list[tuple[str, object]] = []
    for path, sub in module.named_modules():
        for hook in sub._forward_hooks.values():
            if not callable(getattr(hook, "lora_factors", None)):
                continue
            held = getattr(hook, "sites", None)
            if isinstance(held, lora.Sites):
                sites.setdefault(id(held), (held, []))[1].append(hook)
            else:
                hooks.append((path, hook))
    return _Loras(tuple((s, tuple(h)) for s, h in sites.values()), tuple(hooks))


def _armed_now(hook: object) -> object | None:
    """The factors a LoRA hook adds now (None: none)."""
    armed = getattr(hook, "armed", None)
    if callable(armed):
        return cast("object | None", armed())
    answer = hook.lora_factors()  # type: ignore[attr-defined]  # `_loras` kept LoRA sources
    return None if answer is None else cast("tuple[object, ...]", answer)[0]


def _overlays(loras: _Loras, owners: list[_Placed] | None = None) -> tuple[tuple[object, ...], str]:
    """What the LoRA hooks arm now, as a key part, and why the call runs as written. Baked
    factors are in the call's own pages, under the overlay they were filled with, so a graph
    keyed by them reads the right ones. Factors a hook adds per call are another component's
    (the overlay's own model): keyed by identity, that component goes into `owners`, and a
    graph of the call holds its Binding at capture and each replay, as it holds its own weights.
    Factors of no placed component run the call as written."""
    part: list[object] = []
    for sites, hooks in loras.sites:
        if sites.armed is None:
            continue
        for hook in hooks:
            factors = _armed_now(hook)
            if factors is not None and not getattr(hook, "_cozy_baked", False):
                if (owner := _overlay_owner(factors)) is None:
                    return (), "under a LoRA overlay applied per call"
                if owners is not None and owner not in owners:
                    owners.append(owner)
        part.append((id(sites), id(sites.armed)))
    for path, hook in loras.hooks:
        factors = _armed_now(hook)
        if factors is None:
            continue
        if not getattr(hook, "_cozy_baked", False):
            if (owner := _overlay_owner(factors)) is None:
                return (), f"under a LoRA overlay applied per call at {path}"
            if owners is not None and owner not in owners:
                owners.append(owner)
            part.append((path, id(factors), "per call"))
            continue
        part.append((path, id(factors)))
    return tuple(part), ""


#: an overlay's factors (a module of its own model) to the placed component holding them
_OWNERS: weakref.WeakKeyDictionary[object, _Placed] = weakref.WeakKeyDictionary()


def _overlay_owner(factors: object) -> _Placed | None:
    """The placed component whose model holds these factors, found once."""
    try:
        if (held := _OWNERS.get(factors)) is not None:
            return held
    except TypeError:  # not weakly referable: no module of a loaded model
        return None
    for root, placed in list(PLACED.items()):
        modules = getattr(root, "modules", None)
        if callable(modules) and any(sub is factors for sub in modules()):
            _OWNERS[factors] = placed
            return placed
    return None


def _guarded(torch: ModuleType, name: str, value: object) -> bool:
    """Whether a module attribute is one a recording must leave as it found it, beside the
    plain ones: a tensor held outside the module's parameters and buffers, a public list or
    dict. The Runtime's own (`_cozy`) and a module's bookkeeping (`_INTERNAL`) are neither."""
    if name in _INTERNAL or name.startswith("_cozy"):
        return False
    return isinstance(value, torch.Tensor) or (
        not name.startswith("_") and isinstance(value, list | dict)
    )


def _items(value: object) -> object:
    """A list's or a dict's items now (a copy); None for anything else."""
    return list(value) if isinstance(value, list) else dict(value) if isinstance(value, dict) else None


class _State:
    """What a recording must leave as it found it: the component's modules' plain attributes,
    the tensors, lists and dicts they hold (`_guarded`), its buffers (contents and version
    counters) and the RNG. Package code may keep a counter, a table or a cache in them;
    recording runs the forward once more than its call (twice at idle) and captures it once, so
    each is put back. A changed plain value, list or dict means the forward has state a replay
    would not keep: its path runs as written (run 11226: measuring must never change a later
    request). A rebound tensor is put back and the path may still record."""

    def __init__(
        self,
        torch: ModuleType,
        module: Module,
        *,
        immutable_buffers: frozenset[int] = frozenset(),
        clone: bool = True,
    ) -> None:
        """`clone=False`: a capture alone, which executes nothing, so a buffer it writes keeps its
        contents and only its version moves (an in-call capture: copying every buffer cost a
        Klein attempt 1.1 s on an 8 GiB card)."""
        self.torch = torch
        self.modules = list(module.modules())
        self.plain = [{n: v for n, v in vars(m).items() if type(v) in _PLAIN} for m in self.modules]
        #: beside those: the tensors its modules hold outside their parameters and buffers (a
        #: cache a forward fills or swaps) and their public lists and dicts, each with a copy of
        #: its items; and every attribute's name, since a forward may add one
        self.kept: list[tuple[Module, str, object, object]] = [
            (m, n, v, _items(v))
            for m in self.modules
            for n, v in vars(m).items()
            if _guarded(torch, n, v)
        ]
        self.names = [frozenset(vars(m)) for m in self.modules]
        self.buffers: list[tuple[str, Tensor, int, Tensor | None]] = [
            (name, tensor, tensor._version, tensor.clone() if clone else None)
            for m in self.modules
            for name, tensor in m._buffers.items()
            if tensor is not None and id(tensor) not in immutable_buffers
        ]
        #: each immutable buffer: its table, name, tensor, version, saved self and geometry
        self.immutable: list[
            tuple[dict[str, Tensor | None], str, Tensor, int, Tensor, tuple[object, ...]]
        ] = []
        for m in self.modules:
            for name, tensor in m._buffers.items():
                if tensor is None or id(tensor) not in immutable_buffers:
                    continue
                read = getattr(tensor, "_varena_read", None)
                saved: Tensor
                if read is not None:  # residency's unbound weight: keep its reader, not data
                    # cast: only residency's Placeholder has a `_varena_read`
                    saved = cast("type[Placeholder]", type(tensor))(
                        tensor.shape, tensor.dtype, tensor.device
                    )
                    saved._varena_read = read
                else:
                    saved = tensor.detach()
                geometry = (
                    tuple(tensor.shape),
                    tuple(tensor.stride()),
                    tensor.dtype,
                    tensor.device,
                    tensor.storage_offset(),
                    tensor.data_ptr(),
                )
                self.immutable.append((m._buffers, name, tensor, tensor._version, saved, geometry))
        self.rng = torch.random.get_rng_state(), torch.cuda.get_rng_state()
        self.changed: str | None = None

    def revert(self) -> set[str]:
        """Put every guarded module attribute, buffer and RNG back; return what had changed."""
        changed = set()
        for module, plain in zip(self.modules, self.plain, strict=True):
            for name, value in plain.items():
                if vars(module).get(name, _EAGER) != value:
                    changed.add(name)
                    vars(module)[name] = value
        for module, name, value, items in self.kept:
            now = vars(module).get(name, _MISSING)
            if now is not value:
                # A tensor it bound is the recording's (in a capture, never computed): put
                # back, and no more. A forward that binds one each call (a weight norm's
                # weight, a cache it only writes) keeps its graphs: one that reads what an
                # earlier call bound is held by its read guard on that object.
                vars(module)[name] = value
                if items is not None and not _alike(value, now):
                    changed.add(name)
            if items is not None and not _alike(items, _items(value)):
                changed.add(name)
                if isinstance(value, list):
                    value[:] = cast("list[object]", items)
                else:
                    mapping = cast("dict[object, object]", value)
                    mapping.clear()
                    mapping.update(cast("dict[object, object]", items))
        for module, names in zip(self.modules, self.names, strict=True):
            for name in [n for n in vars(module) if n not in names]:
                if name in _INTERNAL or name.startswith("_cozy"):
                    continue  # the Runtime's own (a cut's mark), not the forward's
                added = vars(module)[name]
                if type(added) in _PLAIN or _guarded(self.torch, name, added):
                    del vars(module)[name]  # an attribute its Python added
                    if not isinstance(added, self.torch.Tensor):
                        changed.add(name)
        for table, name, tensor, version, saved, geometry in self.immutable:
            current = (
                tuple(tensor.shape),
                tuple(tensor.stride()),
                tensor.dtype,
                tensor.device,
                tensor.storage_offset(),
                tensor.data_ptr(),
            )
            if (
                table.get(name) is not tensor
                or tensor._version != version
                or current != geometry
            ):
                changed.add(name)
                if current != geometry:
                    tensor.data = saved
                table[name] = tensor
        for name, tensor, version, kept in self.buffers:
            if tensor._version != version:
                changed.add(name)
                if kept is not None:
                    tensor.copy_(kept)
        self.torch.random.set_rng_state(self.rng[0])
        self.torch.cuda.set_rng_state(self.rng[1])
        return changed

    def restore(self) -> str:
        """Everything put back; the names that had changed ("" when none)."""
        if self.changed is None:
            self.changed = ", ".join(sorted(self.revert()))
        return self.changed


def _arguments(
    torch: ModuleType, spec: TreeSpec, layout: Sequence[object], tensors: Sequence[Tensor | None]
) -> _Arguments:
    """The call's arguments with `tensors` at its leaves' places (None keeps the leaf)."""
    leaves = [t if t is not None else v for t, v in zip(tensors, layout, strict=True)]
    args: tuple[object, ...]
    kwargs: dict[str, object]
    args, kwargs = torch.utils._pytree.tree_unflatten(leaves, spec)
    return args, kwargs


def _span(shape: tuple[int, ...], stride: tuple[int, ...]) -> int:
    """The elements a layout's storage spans, from its first to its last."""
    return 1 + sum((n - 1) * s for n, s in zip(shape, stride, strict=True)) if all(shape) else 0


def _static(torch: ModuleType, leaf: _Leaf) -> Tensor:
    """A static input of `leaf`'s layout, uninitialized: made inside a capture, from its pool."""
    flat: Tensor = torch.empty(_span(leaf.shape, leaf.stride), dtype=leaf.dtype, device=leaf.device)
    return flat.as_strided(leaf.shape, leaf.stride)


def _restored(torch: ModuleType, leaf: _Leaf, value: Tensor | None) -> Tensor:
    """`leaf`'s input as its call had it: its storage span (`_kept`) on its device, laid out."""
    flat: Tensor = torch.empty(_span(leaf.shape, leaf.stride), dtype=leaf.dtype, device=leaf.device)
    flat.copy_(cast("Tensor", value), non_blocking=True)  # `value` lives with its `_Pending`
    return flat.as_strided(leaf.shape, leaf.stride)


def _settled(event: Event) -> None:
    """Wait for `event`, yielding to a command that arrives meanwhile (`_Idle.check`)."""
    while not event.query():
        if (idle := _IDLE.get(None)) is not None:
            idle.check()
        time.sleep(_POLL_S)


@contextmanager
def replaying(
    stream: Stream, bindings: Iterable[Binding], missed: list[int] | None = None
) -> Iterator[None]:
    """A graph's weights for one replay, back at their addresses if they left, and no longer. All
    of what is still here is pinned before any fill, which can then evict nothing the replay
    needs; what left comes back in the core's reclaim order. It never reassigns a module slot.
    `missed` gets how many Regions had left."""
    with ExitStack() as held:
        taken = [held.enter_context(binding.prepare(stream, replay=True)) for binding in bindings]
        left = 0
        for uses in taken:
            for region, use in uses.items():
                if use is None:
                    left += 1
                    uses[region] = region.use(stream.cuda_stream)
        if missed is not None:
            missed.append(left)
        yield


def _lease(
    torch: ModuleType,
    placed: _Placed | None,
    binding: Binding | None,
    missed: list[int] | None = None,
    overlays: tuple[Binding, ...] = (),
) -> AbstractContextManager[None]:
    if placed is None or binding is None:
        return nullcontext()
    stream: Stream
    stream, held = torch.cuda.current_stream(), placed[0].graph_held(placed[1])
    if held is not None and held != stream:
        stream.wait_stream(held)
    return replaying(stream, (binding, *overlays), missed)


def _refused(recorder: _Recorder, placed: _Placed | None, why: str) -> None:
    """A root whose preparation the memory refused runs as written; the run says so once."""
    why = why.splitlines()[0][:300]
    recorder.gap = why
    if placed is not None:
        placed[0].note(f"{placed[1]}.graphs", f"eager {why}")
    say(f"refused:{why}", f"[graphs] a component runs as written: {why}")


def _failed(
    module: Module,
    recorder: _Recorder,
    key: tuple[object, ...],
    why: str,
    code: str | None = "capture_refused",
    *,
    idle: bool = False,
) -> None:
    """A capture refused for good: the signature runs as written; the run says so, unless
    `code` is None: a property of the code, not a run going wrong, kept in the record alone.
    Refused at idle (`idle`), a call may still record it: an idle recording runs outside its
    request."""
    (recorder.idle_failed if idle else recorder.failed)[key] = why
    recorder.gap = why
    if not idle:
        recorder.codes[key] = code or "refused"
        _note(recorder, code or "refused", why)
    if code is not None:
        safeguard(code, f"{_name(module)}: {why}")


def _short(
    module: Module, recorder: _Recorder, key: tuple[object, ...], why: str, *, idle: bool = False
) -> bool:
    """A recording found no room: the signature runs as written. At idle a later period tries
    again, since each request moves what holds the card (a component's weights leave, a peer
    ends), and `_ROOM_TRIES` in a row refuse it for good (`_failed`). In a call, one try: its
    weights and pool didn't fit beside what it holds, and the next call holds the same (SDXL at
    6 GiB on a 4090 tried four times, 85 ms each, and ran as written)."""
    tries = recorder.short[key] = recorder.short.get(key, 0) + 1
    if tries >= _ROOM_TRIES or not idle:
        _failed(module, recorder, key, why, "no_room", idle=idle)
    else:
        recorder.gap = why
    return True


#: idle recordings of one signature in a row that may find no room before it is refused
_ROOM_TRIES = 3


def _changed(
    torch: ModuleType,
    module: Module,
    recorder: _Recorder,
    key: tuple[object, ...],
    arguments: _Arguments,
    count: int,
) -> None:
    """Count what in the region's key changed since its previous call. A plain argument whose
    value changes on consecutive calls (a timestep or a guidance scale passed as a Python number)
    keys every call apart, so the region records again every call: the run says so once, by name."""
    last = recorder.last
    assert last is not None
    if last[0] != key[0]:
        what = "argument layout"
    elif (at := next((i for i in range(1, count + 1) if last[i] != key[i]), None)) is not None:
        paths = torch.utils._pytree.tree_flatten_with_path(arguments)[0]
        name = torch.utils._pytree.keystr(paths[at - 1][0])
        plain = len(cast("tuple[object, ...]", key[at])) == 2
        what = f"{'value' if plain else 'tensor'} {name}"
        if plain and recorder.changes.get(what):
            component = _name(module)
            say(
                f"scalar:{id(recorder)}:{name}",
                f"[graphs] {component} records again every call: its argument {name} is a "
                "Python number that changes between calls (pass it as a tensor)",
            )
            WARNINGS.append(
                recovered(
                    "a graph region records again every call", region=component, argument=name
                )
            )
    else:
        before, now = cast("_Parts", last[-1]), cast("_Parts", key[-1])
        what = next(n for n in _Parts._fields if getattr(before, n) != getattr(now, n))
        if what == "state":
            what = "LoRA overlay"
        elif what == "context":
            moved = sorted(set(before.context) ^ set(now.context))
            what = f"context {moved[0][0]}"
        elif what == "host":  # a context object, a producer's request state, a hook's closure
            at = next((i for i, (a, b) in enumerate(zip(before.host, now.host)) if a != b), 0)
            item = now.host[at] if at < len(now.host) else None
            label = item[0] if isinstance(item, tuple) and item and isinstance(item[0], str) else at
            what = f"host {label}"
    recorder.changes[what] = recorder.changes.get(what, 0) + 1


def _unplain(torch: ModuleType, leaves: list[object]) -> str:
    tensors = [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]
    if any(type(t) not in (torch.Tensor, torch.nn.Parameter) for t in tensors):
        return "with custom tensor dispatch"
    if not tensors or not all(t.is_cuda for t in tensors):
        return "without CUDA tensor arguments"
    return ""


def _clonable(torch: ModuleType, out: object) -> bool:
    leaves = torch.utils._pytree.tree_leaves(out)
    return any(isinstance(v, torch.Tensor) for v in leaves) and all(
        type(v) in (torch.Tensor, torch.nn.Parameter) or type(v) in _PLAIN for v in leaves
    )


def _signature(torch: ModuleType, leaves: list[object], spec: TreeSpec) -> tuple[object, ...]:
    """Each argument leaf: a tensor's layout, a plain value by type and value, anything else
    (a bound method over a K/V store, an object) as `_shallow` keys it."""
    return (
        str(spec),
        *(
            (tuple(v.shape), v.dtype, v.device, v.stride())
            if isinstance(v, torch.Tensor)
            else (type(v), v)
            if type(v) in _PLAIN or isinstance(v, torch.dtype | torch.device)
            else ("object", _shallow(torch, v))
            for v in leaves
        ),
    )


__all__ = [
    "BYPASS",
]
