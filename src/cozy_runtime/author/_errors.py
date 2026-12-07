"""Typed refusals. Every author-surface failure is one of these — never a bare ValueError.

Two clocks (§1.0): `ConformanceError` refuses at BUILD (describe), everything else refuses
at REQUEST time. The clock is the class, so a caller never has to read prose to know
whether a package is broken or a request is.
"""

from __future__ import annotations

import traceback as _tb
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Literal


class AuthorError(Exception):
    """Base of every typed refusal the author surface raises."""

    default_code = "author_error"

    def __init__(
        self, message: str, *, code: str | None = None, fields: Sequence[str] = ()
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.default_code
        self.fields = tuple(fields)

    def __str__(self) -> str:
        where = f" [{', '.join(self.fields)}]" if self.fields else ""
        return f"{self.code}: {self.message}{where}"


class ConformanceError(AuthorError):
    """A BUILD-time refusal: the package's own surface is invalid (§1.7).

    Same verdict class as a `mypy --strict` failure — describe is the second reader of the
    one signature, never a second contract.
    """

    default_code = "conformance"


class InvalidRequest(AuthorError):
    """The request does not satisfy the declared schema: a wrong type or a missing field. A
    value over a limit is clamped or cut with a row, never refused (`_defaults.fit`)."""

    default_code = "invalid_request"


class UnsupportedInput(InvalidRequest):
    """A well-formed request this deployment will not serve. Raised from preflight."""

    default_code = "unsupported_input"


class DoesNotFit(UnsupportedInput):
    """The call cannot fit this card with every evictable byte gone: refused before the pass that
    would run out of memory, never partway through it."""

    default_code = "does_not_fit"


DOES_NOT_FIT = DoesNotFit.default_code


class DefaultResolutionError(InvalidRequest):
    """The ModelDefault overlay could not be resolved: a package's model slots, not a recipe."""

    default_code = "default_resolution"


class ContractViolation(AuthorError):
    """The package reached what the package contract gives the Runtime alone (a torch room
    reader, the allocator): the message names the contract's API for it."""

    default_code = "contract_violation"


class PreflightViolation(AuthorError):
    """A preflight hook reached past its narrow contract (metadata only, never bytes)."""

    default_code = "preflight_violation"


class CapabilityError(AuthorError):
    """A service was used outside the capability or lifetime its signature declared."""

    default_code = "capability"


class OutputError(AuthorError):
    """The output transaction failed (§3.4 step 1): size, encode, or handle provenance."""

    default_code = "output"


class RuntimeFailure(AuthorError):
    """The Runtime broke an already-admitted attempt; the request and author are sound."""

    default_code = "runtime_failure"


class Cancelled(AuthorError):
    """The attempt was cancelled. THE cancellation spelling is `ctx.raise_if_cancelled()`."""

    default_code = "cancelled"


class DeadlineExceeded(Cancelled):
    """The attempt outlived its deadline — a cancellation cause, not a separate spelling."""

    default_code = "deadline"


# ------------------------------------------------------- the neutral set at the boundary

Terminal = Literal["succeeded", "refused", "failed", "canceled"]
Origin = Literal["author", "request", "runtime"]


def ends(text: str, limit: int) -> str:
    """`text` within `limit` chars: whole, or its head and tail around a marker. A failure's
    first line names the operation and its last lines the cause."""
    if len(text) <= limit:
        return text
    head = limit // 4
    return f"{text[:head]} [...] {text[len(text) - (limit - head - 7) :]}"


@dataclass(frozen=True, slots=True)
class Outcome:
    """What ONE attempt reports at the invocation boundary — neutral FACTS only (§2).

    There is deliberately no `retryable`, `retry_after` or `fatal` member. RETRYABLE and
    FATAL are RecordOwner PROJECTIONS over these facts, never observations the worker or
    the author writes: each wrongly-classified retry buys a pod.
    """

    terminal: Terminal
    origin: Origin
    code: str
    message: str = ""
    fields: tuple[str, ...] = ()
    #: The formatted exception that produced a FAILED terminal, tail-bounded. An
    #: OBSERVATION for the triage bundle only (cl-101): it decides nothing, the wire never
    #: carries it, and a message alone ("CalledProcessError: … exit status 1") has already
    #: cost a rented-pod round trip that the frames under it would have answered.
    traceback: str = ""
    #: The failure was the collective layer's own error (torch's `DistBackendError`), told by its
    #: type: after its group's interrupt it is that GPU's call ending (`Executor._ended`). An
    #: observation the wire never carries.
    collective: bool = False


#: Tail bound on `Outcome.traceback`. The innermost frames and the exception line are at
#: the end, so the tail is the half that explains.
TRACEBACK_CAP = 16 * 1024
#: The frames of a failure's first cause a person reads.
TRACEBACK_FRAMES = 12


def _first_cause(exc: BaseException) -> BaseException:
    seen = {id(exc)}
    while True:
        earlier = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
        if earlier is None or id(earlier) in seen:
            return exc
        seen.add(id(earlier))
        exc = earlier


def _trace(exc: BaseException) -> str:
    """Where the failure began: its first cause's last frames, no position markers; a child
    call's as the child said it. The whole chain goes to stderr, which the machine's log keeps."""
    _tb.print_exception(exc)
    first = _first_cause(exc)
    text = getattr(first, "child_traceback", "") or "\n".join(
        line
        for line in "".join(
            _tb.format_exception(first, limit=-TRACEBACK_FRAMES, chain=False)
        ).splitlines()
        if line.strip(" ^~")
    )
    return text[-TRACEBACK_CAP:] if len(text) > TRACEBACK_CAP else text


#: The frozen vocabulary the package interface publishes and the refusal layer maps.
NEUTRAL_ERROR_SET: Mapping[str, object] = {
    "author_raises": ["InvalidRequest", "UnsupportedInput", "Cancelled", "exception"],
    "terminals": ["succeeded", "refused", "failed", "canceled"],
    "origins": ["author", "request", "runtime"],
    "retryability": "a RecordOwner projection over these facts; never author-declared",
}

SUCCEEDED = Outcome("succeeded", "runtime", "ok")
#: The card's room as a device OOM's line names it ("X live, Y of weights in use, of Z"), set by the
#: execution layer where it runs on a device: a refusal that stands says what it stood against.
ROOM: list[Callable[[], str]] = []

#: The code a device out-of-memory escaping a handler reports under. It is RUNTIME-origin
#: on purpose: residency is the runtime's whole job here, the package owns no memory
#: vocabulary at all (the `package-owns-no-residency` fence proves it cannot even name
#: one), so blaming the author for the card running out is naming the one party that had no
#: say. Measured: cl-003 watched a plan-arithmetic defect arrive as
#: `AUTHOR_EXCEPTION/CAUSE_ORIGIN_AUTHOR` on a package that made no memory call.
DEVICE_OOM = "device_out_of_memory"
#: The one memory refusal (varena's `Exhausted`): it did not fit with every other evictable
#: byte gone. Capacity, like DEVICE_OOM: it fails the attempt, never the process.
MEMORY_EXHAUSTED = "memory_exhausted"
#: CUDA's or NCCL's own error: the executor serves nothing more (its context may be gone).
DEVICE_FAULT = "device_fault"


class Fault(Enum):
    """What an exception says about the device (`fault`)."""

    OOM = "oom"  # an allocation failed: the execution layer's catch asks the memory
    EXHAUSTED = "exhausted"  # varena found no room with everything evictable gone
    STICKY = "sticky"  # the CUDA context is gone: the process ends
    DEVICE = "device"  # CUDA's or NCCL's own error: the executor is not reused
    OTHER = "other"


class CudaStatusError(RuntimeError):
    """A CUDA status reported through a native binding without a typed exception."""

    def __init__(self, error_code: int, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


#: cudaErrorMemoryAllocation
_CUDA_OOM = 2
#: cudaError_t stream-capture codes: an operation the graph being recorded cannot hold.
CAPTURE_ERRORS = range(900, 909)
#: CUDA's sticky errors (cudaError_t): ECC uncorrectable, NVLink uncorrectable, illegal
#: address, launch timeout, context destroyed, device assert, hardware stack, illegal
#: instruction, misaligned address, invalid address space, invalid PC, launch failure.
_STICKY = frozenset({214, 220, 700, 702, 709, 710, 714, 715, 716, 717, 718, 719, 721, 911})
#: The one documented list of how libraries that raise no typed error name running out of
#: memory. The CUDA libraries name their allocation status (their code) in torch's message.
_ALLOC_FAILED = (
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDNN_STATUS_ALLOC_FAILED",
    "CUFFT_ALLOC_FAILED",
    "CUSOLVER_STATUS_ALLOC_FAILED",
    "CUSPARSE_STATUS_ALLOC_FAILED",
)
#: NCCL reports the CUDA code its own allocation returned.
_NCCL_OOM = "Cuda failure 2 'out of memory'"
#: Triton's launcher, which prints CUDA's out-of-memory code by its name.
_TRITON_OOM = "Triton Error [CUDA]: out of memory"
#: The libraries that give no code, by their message's prefix: Triton's launcher, and torch's
#: MPS allocator (a pool past its limit, and one buffer larger than Metal allows).
_OOM_PREFIXES = (
    _TRITON_OOM,
    "MPS backend out of memory",
    "Invalid buffer size",
)


def fault(exc: BaseException) -> Fault:
    """THE classifier, structural so it needs no torch: torch's `OutOfMemoryError`, an
    `AcceleratorError` by its CUDA code (2: out of memory; sticky codes; any other), a CUDA
    library's alloc-failed status, the prefixes of the libraries that give no code (Triton's
    launch, MPS's allocator), NCCL's `DistBackendError` (out of memory by the CUDA code it
    reports, else a device error), varena's `Exhausted` and device errors (out of memory
    by their CUDA code), and TensorFS's `DeviceMemoryError`."""
    if isinstance(exc, CudaStatusError):
        if exc.error_code == _CUDA_OOM:
            return Fault.OOM
        return Fault.STICKY if exc.error_code in _STICKY else Fault.DEVICE
    kind, module = type(exc).__name__, type(exc).__module__
    if module.partition(".")[0] == "torch":
        if kind == "OutOfMemoryError":
            return Fault.OOM
        if kind == "AcceleratorError":
            code = getattr(exc, "error_code", None)
            if code == _CUDA_OOM:
                return Fault.OOM
            return Fault.STICKY if code in _STICKY else Fault.DEVICE
        if _collective(exc):
            return Fault.OOM if _NCCL_OOM in str(exc) else Fault.DEVICE
    if module.partition(".")[0] == "tensorfs" and getattr(exc, "code", "") == "device_memory":
        return Fault.OOM  # a TensorFS CUDA call out of GPU memory (`tensorfs.DeviceMemoryError`)
    if module.partition(".")[0] == "tensorfs" and hasattr(exc, "sticky"):  # varena's errors
        if exc.sticky:
            return Fault.STICKY  # includes allocator ownership faults; never cut or reuse
        if kind == "Exhausted":
            return Fault.EXHAUSTED
        if getattr(exc, "code", "") == "DEVICE":
            if getattr(exc, "cuda_code", None) == _CUDA_OOM:
                return Fault.OOM
            return Fault.DEVICE
        return Fault.OTHER
    if isinstance(exc, RuntimeError):
        text = str(exc)
        if text.startswith(_OOM_PREFIXES) or any(status in text for status in _ALLOC_FAILED):
            return Fault.OOM
    return Fault.OTHER


def outside_books(exc: BaseException) -> bool:
    """The driver or a CUDA library refused its own device allocation, which varena never saw,
    by its out-of-memory code: CUDA's (a kernel's code at its first launch, local memory), a
    library's alloc-failed status, Triton's launch. Not varena's refusal (`OutOfMemoryError`),
    and not a collective's: one GPU running it again alone would wait for the others. A status a
    real bug also returns (`CUFFT_INTERNAL_ERROR`, cuDNN finding no engine) is none (var-040)."""
    kind, module = type(exc).__name__, type(exc).__module__
    if module.partition(".")[0] == "torch" and kind == "AcceleratorError":
        return getattr(exc, "error_code", None) == _CUDA_OOM
    if not isinstance(exc, RuntimeError) or kind == "OutOfMemoryError" or _collective(exc):
        return False
    text = str(exc)
    return text.startswith(_TRITON_OOM) or any(status in text for status in _ALLOC_FAILED)


def _collective(exc: BaseException) -> bool:
    """torch's `DistBackendError`: a collective's backend (NCCL, gloo) failed or was aborted."""
    return (
        type(exc).__name__ == "DistBackendError"
        and type(exc).__module__.partition(".")[0] == "torch"
    )


def is_capacity(exc: BaseException) -> bool:
    """The device ran out: an allocation failure, or varena's `Exhausted`."""
    return fault(exc) in (Fault.OOM, Fault.EXHAUSTED)


def unwind(exc: BaseException) -> None:
    """Let a failure's frames go, and the tensors their locals hold: every traceback in its
    cause and context chain (its outcome keeps the text)."""
    chain: list[BaseException | None] = [exc]
    seen: set[int] = set()
    while chain:
        if (link := chain.pop()) is not None and id(link) not in seen:
            seen.add(id(link))
            link.__traceback__ = None
            chain += (link.__cause__, link.__context__)


def _leaves(group: BaseExceptionGroup[BaseException]) -> list[BaseException]:
    return [
        leaf
        for exc in group.exceptions
        for leaf in (_leaves(exc) if isinstance(exc, BaseExceptionGroup) else [exc])
    ]


def classify(exc: BaseException | None) -> Outcome:
    """Map what escaped a handler onto the neutral set.

    A retryability attribute on the exception is NEVER read — an author who sets one has
    written a fact nobody consumes, which is the point (§2).
    """
    if exc is None:
        return SUCCEEDED
    if isinstance(exc, BaseExceptionGroup):
        # A task group's failure is its tasks': a cancel among them is the attempt's own
        # (cancelling a long_form ended FAILED), else the first one that escaped.
        leaves = _leaves(exc)
        return classify(next((e for e in leaves if isinstance(e, Cancelled)), leaves[0]))
    if isinstance(exc, Cancelled):
        origin: Origin = "runtime" if isinstance(exc, DeadlineExceeded) else "author"
        return Outcome("canceled", origin, exc.code, exc.message, exc.fields)
    if isinstance(exc, InvalidRequest):
        return Outcome("refused", "request", exc.code, exc.message, exc.fields)
    if isinstance(exc, RuntimeFailure):
        return Outcome("failed", "runtime", exc.code, exc.message, exc.fields, _trace(exc))
    if isinstance(exc, AuthorError):
        return Outcome("failed", "author", exc.code, exc.message, exc.fields, _trace(exc))
    found = fault(exc)
    if found is Fault.OOM:
        first = str(exc).partition("\n")[0][:300] or "the device ran out of memory"
        if ROOM and " beside " not in first:
            first = f"{first} beside {ROOM[0]()}"
        return Outcome("failed", "runtime", DEVICE_OOM, first[:400], (), _trace(exc))
    if found is Fault.EXHAUSTED:
        return Outcome("failed", "runtime", MEMORY_EXHAUSTED, str(exc)[:400], (), _trace(exc))
    if found in (Fault.STICKY, Fault.DEVICE):
        text = f"{type(exc).__name__}: {exc}"[:400]
        return Outcome(
            "failed", "runtime", DEVICE_FAULT, text, (), _trace(exc), collective=_collective(exc)
        )
    if type(exc).__module__.partition(".")[0] == "tensorfs" and hasattr(exc, "sticky"):
        return Outcome("failed", "runtime", "memory_error", str(exc)[:400], (), _trace(exc))
    return Outcome(
        "failed",
        "author",
        "unhandled_exception",
        f"{type(exc).__name__}: {str(exc).partition(chr(10))[0]}"[:400],
        (),
        _trace(exc),
    )
