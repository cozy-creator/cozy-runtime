"""Unstable: for the release gate only, outside the stable API; it may change or go in any release.

The Runtime's exercisers of its own code: built-in calls of the Runtime's own App (`derive.operations`), which every
environment holds, so the release gate measures and checks the Runtime from inside it (a package can't import its
internals). A gate script calls them with an explicit typed request, such as
`call(bench.attention_speed, bench.AttentionSpeedRequest(...))`; each returns one JSON document.
`internal/bench/` says what each does: the attention bench (xs-171), the GEMM bench (xs-177), and the kernels suite."""

from __future__ import annotations

import json
from collections.abc import Callable

import msgspec

from cozy_runtime.author import Context, Telemetry


class Measured(msgspec.Struct, frozen=True):
    """One call's findings, as JSON (the release gate's suites read them)."""

    detail: str


def _run(work: Callable[[], object]) -> Measured:
    from cozy_runtime.internal.bench import attention

    found = attention.off_request(work)
    return Measured(json.dumps(found, sort_keys=True))


class EmptyRequest(msgspec.Struct, kw_only=True):
    pass


class AttentionSpeedRequest(msgspec.Struct, kw_only=True):
    kernels: str = ""
    points: str = ""
    seed: int = 171
    corpus: str = ""


class AttentionQualityRequest(msgspec.Struct, kw_only=True):
    kernel: str
    seed: int = 171
    corpus: str = ""


class GemmSpeedRequest(msgspec.Struct, kw_only=True):
    lanes: str = ""
    shapes: str = ""
    seed: int = 177


class KernelCheckRequest(msgspec.Struct, kw_only=True):
    name: str
    index: int = 0
    seed: int = 400


def attention_inventory(payload: EmptyRequest, ctx: Context) -> Measured:
    """This card's hardware class, its attention kernels, and the sets of them that can share one process."""
    from cozy_runtime.internal.bench import attention

    return _run(attention.inventory)


def attention_speed(payload: AttentionSpeedRequest, ctx: Context, tel: Telemetry) -> Measured:
    """`kernels` (comma-separated; SDPA joins as the anchor) timed over the grid's points (`points`, comma-separated
    ids; empty is every one), interleaved, three rounds; with `corpus` (a capture directory on this machine) the sparse
    points take its H3 sparse steps' Q/K/V and layouts. Its progress counts points under the stage "measure", not a
    sampler's steps."""
    kernels = payload.kernels
    points = payload.points
    seed = payload.seed
    corpus = payload.corpus
    from cozy_runtime.internal.bench import attention

    names = [n for n in kernels.split(",") if n]
    wanted = {p for p in points.split(",") if p}
    chosen = [p for p in attention.GRID if not wanted or p.id in wanted]
    with tel.stage("measure"):
        return _run(lambda: attention.speed(names, chosen, seed, ctx, corpus))


def attention_quality(payload: AttentionQualityRequest, ctx: Context, tel: Telemetry) -> Measured:
    """`kernel`'s worst-head relative L2 against FP32 attention on every site, with the best answer a kernel could give
    without computing; with `corpus` (a capture directory on this machine) every capture at the kernel's layout and at
    or below its level is a site too (`kind` "captured"). Its progress counts sites under the stage "measure"."""
    kernel = payload.kernel
    seed = payload.seed
    corpus = payload.corpus
    from cozy_runtime.internal.bench import attention

    with tel.stage("measure"):
        return _run(lambda: attention.quality(kernel, seed, ctx, corpus))


def gemm_speed(payload: GemmSpeedRequest, ctx: Context, tel: Telemetry) -> Measured:
    """Every GEMM candidate of each lane (`lanes`, comma-separated; empty is every one) at our packages' shapes
    (`shapes`: shape ids or model names, comma-separated; empty is every one), interleaved a sample at a time, beside the
    pick the Runtime's rule makes (xs-177). Its progress counts shapes under the stage "measure"."""
    lanes = payload.lanes
    shapes = payload.shapes
    seed = payload.seed
    from cozy_runtime.internal.bench import gemm

    chosen = [n for n in lanes.split(",") if n]
    wanted = [n for n in shapes.split(",") if n]
    with tel.stage("measure"):
        return _run(lambda: gemm.speed(chosen, wanted, seed, ctx))


def host_calibrate(payload: EmptyRequest, ctx: Context) -> Measured:
    """This pod's sustained bf16 GEMM TFLOPS and memory GB/s, which the gate holds against its card's reference: a host
    far below it (an H100 that ran every kernel 3x slow, release gate 43061813774) is refused (xs-177)."""
    from cozy_runtime.internal.bench import gemm

    return _run(gemm.calibrate)


def ggml_batch_shapes(payload: EmptyRequest, ctx: Context) -> Measured:
    """batch-shapes run as it first ran, raced on torch's default stream with no sync, beside the same cases settled:
    whether the ggml path orders itself there (`internal/bench/ggml_ordered.py`, xs-213). Every raced row equals its
    settled one where it does."""
    from cozy_runtime.internal.bench import ggml_ordered

    return _run(ggml_ordered.measure)


def lm_opening_kernel(payload: EmptyRequest, ctx: Context) -> Measured:
    """cr-342's cell: a cold decode whose first steps meet a kernel still building completes, its first steps eager
    (`internal/bench/lm_opening.py`): a probe that takes 20 s is primed, then a small random-weight Qwen3.5 built in the
    call decodes 32 tokens. Needs Transformers in the caller's environment. Raises where the decode fails."""
    from cozy_runtime.internal.bench import lm_opening

    return Measured(json.dumps(lm_opening.measure(), sort_keys=True))


def kernels_inventory(payload: EmptyRequest, ctx: Context) -> Measured:
    """Every kernel this card claims, read from the Runtime's code: the names `kernel_check` takes, each Triton set's
    entries and each module's jit functions."""
    from cozy_runtime.internal.bench import kernels

    return Measured(json.dumps(kernels.inventory(), sort_keys=True))


def kernel_check(payload: KernelCheckRequest, ctx: Context) -> Measured:
    """The kernel `name` (an inventory name) on GPU `index`, through its real launch path, against a slow reference:
    its verdict and the entries and jit functions it launched. Raises when it fails."""
    name = payload.name
    index = payload.index
    seed = payload.seed
    from cozy_runtime.internal.bench import kernels

    return Measured(json.dumps(kernels.exercise(name, index, seed), sort_keys=True))
