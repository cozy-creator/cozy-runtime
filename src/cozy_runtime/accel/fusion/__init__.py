"""Fused DiT blocks: a package declares its block's layout, Runtime owns the kernels and the
substitution.

A sequential adaLN block (two norms) runs, per token row:

    normed = norm1(x) * (1 + scale_msa) [+ shift_msa]
    x      = x + act(gate_msa) * attention(normed)       # q/k: per-head RMSNorm, then RoPE
    normed = norm2(x) * (1 + scale_mlp) [+ shift_mlp]
    x      = x + act(gate_mlp) * down(silu(gate(normed)) * up(normed))

A parallel block (one norm, as Flux's single-stream blocks) reads one modulated norm twice:

    normed = norm(x) * (1 + scale_msa) [+ shift_msa]
    x      = x + act(gate_msa) * (attention(normed) + down(silu(gate(normed)) * up(normed)))

Without `scale` the norms are plain and the gates are layer scales, one row for every token (a
ViT block, `x + attention(norm1(x)) * scale1`). Rows are bf16, or fp16 under autocast over an
fp32 residual stream (`rows`).

Eager, each line is several kernels; fused, one row kernel per line and one per q/k carry it,
and every GEMM stays the model's own module. Declare the layout at module scope, so its kernels
compile on the executor's GPUs at boot, and install it in `Model.execution_plan`:

    BLOCK = fusion.DiTBlock(MyBlock, width=4096, head_dim=128, modulation=rows, ...)

    def execution_plan(self, plan):
        return fusion.install(plan, BLOCK, self.transformer)

A construction never waits for a compile: until it is ready the eager blocks serve, and the
fused ones from the next request on. A package release ships its kernels compiled
(`triton_prebuild`), so its first request on a fresh machine serves fused. A block whose structure, widths or dtype differ from the
declaration serves eager (reported).

A VAE's channel-first RMS norm (Wan's `RMS_norm` and the Qwen-Image copies of it) is one kernel,
and with the SiLU after it where the package names that pair (`ChannelNorm`, `install_norms`).
A video VAE decoding a lone image frame skips its causal convolutions' zero taps and padded
copies, and upsamples in its own dtype (`LoneFrame`, `install_lone_frame`). A causal-conv video
encoder runs NDHWC in fp16, each norm, SiLU and pad one pass and each conv accumulating in fp16
with its residual in its epilogue, and a lone frame on each conv's last temporal tap alone
(`CausalConvEncoder`, `install_encoder`).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from types import FrameType, ModuleType
from typing import TYPE_CHECKING, Literal, Protocol, cast

from cozy_runtime.accel.fusion import _conv, _conv8, _kernels
from cozy_runtime.accel.fusion._conv import Padding as Padding
from cozy_runtime.accel.kernels import (
    KernelsUnavailable,
    Launch,
    Plan,
    PreQuantized,
    TritonEntry,
    Readers,
    TritonKernels,
    int8_rows,
    quantize_once,
    release,
    shared_scope,
)
from cozy_runtime.internal import kernel_ready, prebuilt

if TYPE_CHECKING:
    import torch
    from diffusers.models._modeling_parallel import ParallelConfig
    from diffusers.models.attention_dispatch import (
        AttentionBackendName,
        _AttentionBackendRegistry,
        dispatch_attention_fn,
    )
    from torch import Tensor, nn
else:
    try:
        import torch
    except ImportError:  # pragma: no cover - the base package is torch-free
        torch = None
    try:
        from diffusers.models.attention_dispatch import (
            _AttentionBackendRegistry,
            dispatch_attention_fn,
        )
    except ImportError:  # pragma: no cover - only a parallel block composes Diffusers' attention
        _AttentionBackendRegistry = dispatch_attention_fn = None


@dataclass(frozen=True, slots=True)
class Modulation:
    """One block call's adaLN tables: `[rows, width]` views (any row stride) and each token's
    row, `index` (int64 over `tokens` or `batch * tokens` rows; it wraps). A parallel block
    reads only the `_msa` tables; a block without `scale` only the gates."""

    index: Tensor
    scale_msa: Tensor | None = None
    gate_msa: Tensor | None = None
    scale_mlp: Tensor | None = None
    gate_mlp: Tensor | None = None
    shift_msa: Tensor | None = None
    shift_mlp: Tensor | None = None


@dataclass(frozen=True, slots=True)
class Rope:
    """The block's rotary argument. Its q/k norms apply it, so a sequential block's attention
    receives None and must skip RoPE (it still applies the norms). `interleaved`: pairs (2i,
    2i+1), a complex `[seq, rotary/2]` table or a `(cos, sin)` pair; else halves, a `(cos, sin)`
    `[seq, rotary]` pair. `rotary`: rotated channels per head, 0 for all. `rounding`: how the
    model rounds q/k to the row dtype. `"sum"`: the norm, then `x * cos + rotated * sin` once,
    fp32 tables; `"product"`: the norm, the tables, each product and their sum, as eager rotary
    in the row dtype computes it (`cos.to(x.dtype)`); `"fp32"`: once, at the end (Flux)."""

    argument: str
    interleaved: bool
    rotary: int = 0
    rounding: Literal["sum", "product", "fp32"] = "sum"


@dataclass(frozen=True, slots=True)
class GatedMLP:
    """`down(silu(gate(x)) * up(x))`: submodule names, the linears relative to `module`. Without
    `up`, `gate`'s output holds the gate half, then the up half (one fused linear), or with
    `value_first` the up half first (Diffusers' `SwiGLU`: `hidden, gate = proj(x).chunk(2)`)."""

    module: str
    gate: str
    down: str
    up: str | None = None
    value_first: bool = False


@dataclass(frozen=True)
class DiTBlock:
    """A package's single-stream adaLN block, as Runtime fuses it.

    `modulation(block, arguments)` returns the call's `Modulation` from the block forward's
    bound arguments. `norms` are the pre-attention and pre-MLP norms, `"layer"` (no affine)
    or `"rms"` (weight); one norm makes the block parallel. `rms_rounding`: Diffusers'
    RMSNorm rounds the normalized row, then its product with the weight (`"twice"`);
    `torch.nn.RMSNorm` rounds once. A sequential block's `attention` is called with
    `arguments` (keywords taken from the block's) after the normed rows; a parallel block's is
    composed by Runtime from the module's `to_q`/`to_k`/`to_v`/`to_out` and the kernel Runtime
    selected for it (Diffusers' attention contract), so its processor is not called.
    With `compose`, a sequential block's attention is composed that way too: its processor's
    casts and copies around the q/k norms are skipped. `qk_norms` (relative to the attention)
    are per-head RMSNorms, with a weight unless not `qk_affine`.
    `gate`: the activation applied to the gates. `scale`: the norms are modulated by
    `1 + scale` [`+ shift`]. `weights`: the norm and q/k norm weights' dtype, the rows' wide one or
    `"fp32"` (kept in fp32, Diffusers' `_keep_in_fp32_modules`); `centered`: they are stored
    zero-centered, `1 + weight` multiplies (Krea 2's, Gemma's). `rows`: `"bf16"`, each step
    rounding as eager bf16 does, or
    `"fp16"`, a block under fp16 autocast over an fp32 residual stream (fp32 norm weights and
    gates; the residual's `x + branch * gate` in fp32; a norm rounds once to fp16).
    """

    block: type[nn.Module]
    width: int
    head_dim: int
    modulation: Callable[[nn.Module, Mapping[str, object]], Modulation]
    norms: tuple[str, ...]
    norm: Literal["layer", "rms"]
    attention: str
    arguments: tuple[str, ...]
    mlp: GatedMLP
    rope: Rope | None = None
    qk_norms: tuple[str, str] = ("norm_q", "norm_k")
    gate: Literal["identity", "tanh"] = "identity"
    scale: bool = True
    shift: bool = False
    rows: Literal["bf16", "fp16"] = "bf16"
    weights: Literal["wide", "fp32"] = "wide"
    centered: bool = False
    rms_rounding: Literal["twice", "once"] = "twice"
    qk_affine: bool = True
    compose: bool = False
    hidden_states: str = "hidden_states"
    name: str = field(init=False, repr=False, compare=False)
    entries: _kernels.Entries = field(init=False, repr=False, compare=False)
    """Built, as `kernels`, only where Triton imports; elsewhere the blocks serve eager."""
    kernels: TritonKernels = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.width % 16 or self.head_dim & (self.head_dim - 1) or self.width % self.head_dim:
            raise ValueError(f"{self.block.__name__}: width {self.width} / head {self.head_dim}")
        if len(self.norms) not in (1, 2):
            raise ValueError(f"{self.block.__name__}: one norm (parallel) or two, not {self.norms}")
        rotary = self.rope.rotary or self.head_dim if self.rope else None
        if rotary is not None and (rotary > self.head_dim or rotary % 2):
            raise ValueError(f"{self.block.__name__}: rotary {rotary} of {self.head_dim}")
        if (self.shift and not self.scale) or (self.mlp.value_first and self.mlp.up):
            raise ValueError(f"{self.block.__name__}: shift without scale, or value_first with up")
        if _kernels.TRITON_ABSENT:
            object.__setattr__(self, "name", f"fused.{self.block.__name__.lower()[:44]}")
            return
        f16 = self.rows == "fp16"
        rounding = self.rope.rounding if self.rope else "sum"
        entries = _kernels.entries(
            self.width,
            self.head_dim,
            rotary,
            norm=_kernels.LAYER if self.norm == "layer" else _kernels.RMS,
            weight=self.norm == "rms",
            offset=int(self.centered),
            weights="*fp32" if self.weights == "fp32" else "*fp32" if f16 else "*bf16",
            once=self.rms_rounding == "once",
            modulate=(1 + self.shift) if self.scale else 0,
            tanh=self.gate == "tanh",
            f16=f16,
            interleaved=bool(self.rope and self.rope.interleaved),
            round=_kernels.FP32 if rounding == "fp32" else _kernels.FP16 if f16 else _kernels.BF16,
            product=rounding == "product",
            qk_weight=self.qk_affine,
            parallel=self.parallel,
            composed=self.composed,
        )
        keys = "\n".join(e.key for e in entries.all())
        digest = hashlib.sha256(keys.encode()).hexdigest()[:12]
        name = f"fused.{self.block.__name__.lower()[:44]}.{digest}"
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "entries", entries)
        object.__setattr__(
            self, "kernels", TritonKernels(name, entries.all(), origin=_declaring_module())
        )

    @property
    def parallel(self) -> bool:
        return len(self.norms) == 1

    @property
    def composed(self) -> bool:
        """Runtime composes the attention from its projections and the selected kernel."""
        return self.parallel or self.compose

    @property
    def rotary(self) -> int:
        return self.rope.rotary or self.head_dim if self.rope else 0

    @property
    def dtype(self) -> torch.dtype:
        """The rows' dtype."""
        return torch.float16 if self.rows == "fp16" else torch.bfloat16

    @property
    def wide(self) -> torch.dtype:
        """The residual stream's and the tables' dtype."""
        return torch.float32 if self.rows == "fp16" else torch.bfloat16

    @property
    def weight_dtype(self) -> torch.dtype:
        """The norm and q/k norm weights' dtype."""
        return torch.float32 if self.weights == "fp32" else self.wide

    def contract(self) -> dict[str, object]:
        """What a fused block's numerics depend on, beyond its kernels' sources."""
        return {
            "block": f"{self.block.__module__}:{self.block.__qualname__}",
            "modulation": f"{self.modulation.__module__}:{self.modulation.__qualname__}",
            "width": self.width,
            "head_dim": self.head_dim,
            "norm": self.norm,
            "parallel": self.parallel,
            "gate": self.gate,
            "scale": self.scale,
            "shift": self.shift,
            "rows": self.rows,
            "weights": self.weights,
            "centered": self.centered,
            "rms_rounding": self.rms_rounding,
            "qk_affine": self.qk_affine,
            "composed": self.composed,
            "fused_up": self.mlp.up is None,
            "value_first": self.mlp.value_first,
            "rope": None
            if self.rope is None
            else [self.rope.interleaved, self.rope.rotary, self.rope.rounding],
            "arguments": list(self.arguments),
        }


def _declaring_module() -> str:
    frame: FrameType | None = sys._getframe(1)
    while frame is not None and frame.f_globals.get("__name__") == __name__:
        frame = frame.f_back
    return str(frame.f_globals.get("__name__", "")) if frame is not None else ""


class _Mismatch(Exception):
    """A block that is not the declared layout: eager serves it."""


class _Switch:
    """A layout's launcher once its kernels are loaded. Until then (None) the installed
    blocks serve eager: Runtime wraps each block's forward after the plan, so the fused one
    is in place from the start and only the launcher arrives later."""

    __slots__ = ("launch",)

    def __init__(self) -> None:
        self.launch: Launch | None = None


type _RopeCall = tuple[Launch, TritonEntry, _kernels.RopeTables, DiTBlock]


class _Eager(Protocol):
    """A fused module's own class's forward: whatever its call is given, it returns."""

    def __call__(self, *args: object, **kwargs: object) -> object: ...


class _Processor(Protocol):
    """A Diffusers attention processor's backend and parallel config."""

    _attention_backend: AttentionBackendName | None
    _parallel_config: ParallelConfig | None


if TYPE_CHECKING:
    # What the fused forwards read of the modules they stand in: torch types a Module's other
    # attributes as `Tensor | Module` (`__getattr__`).

    class _Linear(nn.Module):
        """A linear, or the encoded leaf in its place."""

        def __call__(self, x: Tensor | PreQuantized, /) -> Tensor: ...

    class _Norm(nn.Module):
        weight: Tensor | None

    class _HeadNorm(nn.Module):
        """An attention's q/k RMSNorm; fused (`_head_norm_forward`) under a sequential block."""

        weight: Tensor | None
        eps: float
        _cozy_rope: _RopeCall | None
        _cozy_shared: Tensor | None
        _cozy_eager: Callable[[Tensor], Tensor]

        def __call__(self, x: Tensor, /) -> Tensor: ...

    class _Attention(nn.Module):
        heads: int
        processor: _Processor

        def __call__(self, hidden_states: Tensor, /, **kwargs: object) -> Tensor: ...

    class _FusedBlock(nn.Module):
        _cozy_dit: _Site
        _cozy_eager: _Eager

    class _FusedChannelNorm(nn.Module):
        gamma: Tensor
        bias: Tensor | float
        _cozy_norm: _NormSite
        _cozy_eager: Callable[[Tensor], Tensor]

    class _FusedConv(nn.Module):
        weight: Tensor
        bias: Tensor | None
        kernel_size: tuple[int, ...]
        stride: tuple[int, ...]
        dilation: tuple[int, ...]
        groups: int
        _cozy_lone: tuple[int, int]
        _cozy_lone_conv: Callable[[Tensor, Tensor, Tensor | None], Tensor]
        _cozy_eager: Callable[[Tensor, Tensor | None], Tensor]

    class _FusedConvBlock(nn.Module):
        """A conv or block `install_encoder` or `install_conv_blocks` took over."""

        _cozy_conv: _ConvSite
        _cozy_blocks: _BlocksSite
        _cozy_eager: _Eager

    class _Int8Conv(nn.Module):
        """An int8 conv leaf (`encoding.leaves.Int8ConvRotConvLeaf`) as `ConvBlocks` reads it."""

        provider: str

        def served(self, x: Tensor) -> bool: ...
        def encoded(self) -> _conv8.Filter: ...


@dataclass(frozen=True, slots=True)
class _Site:
    """One installed block: its declaration, launcher and the modules it calls. `qkv` and `out`:
    a composed attention's projections; `inputs`: the MLP's gate [and up]. A norm's weight is
    read at each call: the bound tensor while the block runs."""

    layout: DiTBlock
    switch: _Switch
    signature: inspect.Signature
    norms: tuple[_Norm, ...]
    eps: tuple[float, ...]
    attention: _Attention
    qk: tuple[_HeadNorm, ...]
    qkv: tuple[_Linear, ...]
    inputs: tuple[_Linear, ...]
    down: _Linear
    out: _Linear | None = None


def _identity(layout: DiTBlock) -> str:
    document = {"kernels": layout.kernels.identity, "layout": layout.contract()}
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(b"cozy.fusion.dit-block\0" + encoded).hexdigest()


def _hooked(module: nn.Module) -> bool:
    return bool(module._forward_hooks or module._forward_pre_hooks)


def _eps(module: nn.Module, path: str) -> float:
    eps = getattr(module, "eps", None)
    if not isinstance(eps, (int, float)):
        raise _Mismatch(f"{path}: no numeric eps")
    return float(eps)


def _norm(module: nn.Module, layout: DiTBlock, path: str) -> tuple[Tensor | None, float]:
    if layout.norm == "layer":
        # torch types a LayerNorm's weight and bias Tensor; without affine they are None.
        if not (
            isinstance(module, torch.nn.LayerNorm)
            and cast("Tensor | None", module.weight) is None
            and cast("Tensor | None", module.bias) is None
            and tuple(module.normalized_shape) == (layout.width,)
        ):
            raise _Mismatch(f"{path}: not a {layout.width}-wide LayerNorm without affine")
        return None, float(module.eps)
    weight = getattr(module, "weight", None)
    if (
        weight is None
        or tuple(weight.shape) != (layout.width,)
        or weight.dtype is not layout.weight_dtype
        or getattr(module, "bias", None)
    ):
        raise _Mismatch(
            f"{path}: not a {layout.width}-wide {layout.weight_dtype} RMSNorm with a weight"
        )
    return weight, _eps(module, path)


def _projections(attention: nn.Module, layout: DiTBlock, path: str) -> tuple[_Linear, ...]:
    """A parallel block's `(to_q, to_k, to_v, to_out)`, from a Diffusers attention module."""
    out = getattr(attention, "to_out", None)
    out = out[0] if isinstance(out, torch.nn.ModuleList) else out
    found = (*(getattr(attention, n, None) for n in ("to_q", "to_k", "to_v")), out)
    heads = getattr(attention, "heads", None)
    if (
        dispatch_attention_fn is None
        or not all(isinstance(m, torch.nn.Module) for m in found)
        or not isinstance(heads, int)
        or heads * layout.head_dim != layout.width
        or getattr(attention, "fused_projections", False)
        or not hasattr(getattr(attention, "processor", None), "_attention_backend")
    ):
        raise _Mismatch(f"{path}: not a Diffusers attention with to_q, to_k, to_v and to_out")
    return cast("tuple[_Linear, ...]", found)  # each an nn.Module, checked above


def _site(block: nn.Module, layout: DiTBlock, switch: _Switch, path: str) -> _Site:
    if type(block) is not layout.block or "forward" in vars(block):
        raise _Mismatch(f"{path}: not a {layout.block.__qualname__}")
    names = (layout.mlp.gate, *((layout.mlp.up,) if layout.mlp.up else ()), layout.mlp.down)
    try:
        norms = tuple(block.get_submodule(name) for name in layout.norms)
        attention = block.get_submodule(layout.attention)
        mlp = block.get_submodule(layout.mlp.module)
        *inputs, down = (mlp.get_submodule(n) for n in names)
        fused_qk = layout.rope or layout.composed
        qk = tuple(attention.get_submodule(n) for n in layout.qk_norms) if fused_qk else ()
    except AttributeError as exc:
        raise _Mismatch(f"{path}: {exc}") from exc
    # The fused forward calls neither the norms nor the MLP container: their hooks would not
    # run. Nor, composed, the attention module and its q/k norms.
    bypassed = [*norms, mlp, *(m for m in mlp.children() if m not in (*inputs, down))]
    projections: tuple[_Linear, ...] = ()
    if layout.composed:
        projections = _projections(attention, layout, f"{path}.{layout.attention}")
        called = (*projections, *qk)
        bypassed += [attention, *qk, *(m for m in attention.children() if m not in called)]
    if any(_hooked(m) for m in bypassed):
        raise _Mismatch(f"{path}: a hook on a module the fused forward does not call")
    found = [_norm(m, layout, f"{path}.{n}") for m, n in zip(norms, layout.norms, strict=True)]
    for norm, name in zip(qk, layout.qk_norms, strict=True):
        weight = getattr(norm, "weight", None)
        affine = (
            weight is not None
            and tuple(weight.shape) == (layout.head_dim,)
            and weight.dtype is layout.weight_dtype
        )
        if affine != layout.qk_affine or "forward" in vars(norm):
            raise _Mismatch(f"{path}.{name}: not the {layout.head_dim}-wide RMSNorm declared")
        _eps(norm, f"{path}.{name}")
    signature = inspect.signature(layout.block.forward)
    missing = {layout.hidden_states, *layout.arguments} - set(signature.parameters)
    passed = signature.parameters if layout.parallel else layout.arguments
    if missing or (layout.rope and layout.rope.argument not in passed):
        raise _Mismatch(f"{path}: the forward lacks {sorted(missing) or [layout.rope]}")
    # Checked above: the declared norms, attention, q/k norms and MLP linears.
    return _Site(
        layout,
        switch,
        signature,
        cast("tuple[_Norm, ...]", norms),
        tuple(e for _, e in found),
        cast("_Attention", attention),
        cast("tuple[_HeadNorm, ...]", qk),
        projections[:3],
        cast("tuple[_Linear, ...]", tuple(inputs)),
        cast("_Linear", down),
        projections[3] if projections else None,
    )


def _cuda(dtype: torch.dtype, *tensors: Tensor | None) -> bool:
    return all(t is None or (t.dtype is dtype and t.is_cuda) for t in tensors)


def _fusable(layout: DiTBlock, x: Tensor) -> bool:
    """The residual stream the kernels take: bf16, or under fp16 autocast fp16 or fp32."""
    if layout.rows == "bf16":
        return _cuda(torch.bfloat16, x)
    return (
        x.is_cuda
        and x.dtype in (torch.float16, torch.float32)
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") is torch.float16
    )


def _block_forward(self: _FusedBlock, *args: object, **kwargs: object) -> object:
    site: _Site = self._cozy_dit
    layout, launch = site.layout, site.switch.launch
    if launch is None:
        return self._cozy_eager(*args, **kwargs)
    bound = site.signature.bind(self, *args, **kwargs)
    bound.apply_defaults()
    arguments = bound.arguments
    x: Tensor = arguments[layout.hidden_states]
    if not _fusable(layout, x):
        return self._cozy_eager(*args, **kwargs)
    rows = layout.modulation(self, arguments)
    tables = (rows.scale_msa, rows.gate_msa, rows.scale_mlp, rows.gate_mlp)
    if not _cuda(layout.wide, *tables, rows.shift_msa, rows.shift_mlp):
        return self._cozy_eager(*args, **kwargs)
    run = _parallel if layout.parallel else _sequential
    return run(site, launch, x, rows, arguments)


def _first(site: _Site, launch: Launch, x: Tensor, rows: Modulation) -> Tensor:
    """The block's first [modulated] norm of `x`. Each body holds it only while it reads it."""
    _, normed = _kernels.norm_modulate(
        launch,
        site.layout.entries.first,
        x,
        site.norms[0].weight,
        rows.scale_msa,
        rows.shift_msa,
        rows.index,
        site.eps[0],
    )
    return cast("Tensor", normed)  # a norm's entry


def _inputs(linears: Sequence[_Linear], normed: Tensor) -> list[Tensor]:
    """Every linear that reads the block's normed rows, on those rows: an encoded one quantizes
    them once between them."""
    with quantize_once(normed):
        return [linear(normed) for linear in linears]


def _mlp(launch: Launch, site: _Site, hidden: Sequence[Tensor]) -> Tensor:
    """`down(silu(gate) * up)`. An int8 `down` gets the product from its own quantization pass
    when gate and up are two linears' rows, or one's [up | gate] halves (`value_first`): the same
    rows, never written in 16 bits."""
    mlp = site.layout.mlp
    if mlp.up is None:
        (both,) = hidden
        if mlp.value_first:
            rows = int8_rows(both, (site.down,), activation="swiglu")
            if rows is not None:
                return site.down(rows)
        half = int(both.shape[-1]) // 2
        hidden = (both[..., :half], both[..., half:])
        hidden = hidden[::-1] if mlp.value_first else hidden
    else:
        rows = int8_rows(hidden[0], (site.down,), activation="swiglu", up=hidden[1])
        if rows is not None:
            return site.down(rows)
    return site.down(_kernels.swiglu(launch, site.layout.entries.swiglu, *hidden))


def _mlp_rows(launch: Launch, site: _Site, normed: Tensor) -> Tensor:
    """The MLP of the normed rows: token by token, so in the pieces native selection takes where
    the whole call's [tokens, inner] rows don't fit (`execution.cuts.gated`); whole, as before."""
    from cozy_runtime.internal.execution import cuts

    def mlp(rows: Tensor) -> Tensor:
        return _mlp(launch, site, _inputs(site.inputs, rows))

    return cuts.gated(normed, (*site.inputs, site.down), mlp)


def _call_attention(
    launch: Launch, site: _Site, normed: Tensor, arguments: Mapping[str, object]
) -> Tensor:
    """The block's attention module on the normed rows, its q/k norms applying RoPE."""
    layout = site.layout
    call = {name: arguments[name] for name in layout.arguments}
    if layout.rope is not None and call[layout.rope.argument] is not None:
        tables = _kernels.rope_tables(
            cast("_Rotary", call[layout.rope.argument]),
            interleaved=layout.rope.interleaved,
            rotary=layout.rotary,
        )
        call[layout.rope.argument] = None
        entry = cast("TritonEntry", layout.entries.rope)  # a layout with a rope has its entry
        for norm in site.qk:
            norm._cozy_rope = (launch, entry, tables, layout)
    # The attention's projections read the normed rows: their operand goes once the last has (the layout's reader
    # count, learned from its blocks' calls), or at its q/k norm, which follows them; never after the kernel.
    for norm in site.qk:
        norm._cozy_shared = normed
    try:
        with shared_scope((normed,), _READERS.setdefault(id(layout), Readers())), _selected(site.attention):
            return site.attention(normed, **call)
    finally:
        for norm in site.qk:
            norm._cozy_rope = norm._cozy_shared = None


#: Each block layout's count of leaves that read its normed rows in the attention module (`kernels.Readers`).
_READERS: dict[int, Readers] = {}


@contextmanager
def _selected(attention: nn.Module) -> Iterator[None]:
    """The attention's own dispatches that name no backend run the kernel Runtime selected for it,
    not Diffusers' process default: Qwen-Image 2.1's prefill attends each prefix segment and the
    target image that way (`backend=None`), so its first step attended in bf16 (xs-134)."""
    backend = getattr(getattr(attention, "processor", None), "_attention_backend", None)
    if backend is None or _AttentionBackendRegistry is None:
        yield
        return
    default = _AttentionBackendRegistry._active_backend
    _AttentionBackendRegistry._active_backend = backend
    try:
        yield
    finally:
        _AttentionBackendRegistry._active_backend = default


def _sequential(
    site: _Site,
    launch: Launch,
    x: Tensor,
    rows: Modulation,
    arguments: Mapping[str, object],
) -> Tensor:
    layout, entries = site.layout, site.layout.entries
    normed = _first(site, launch, x, rows)
    if layout.composed:
        attended = _attend(launch, site, _inputs(site.qkv, normed), arguments)
    else:
        attended = _call_attention(launch, site, normed, arguments)
    del normed  # the MLP's rows take its room
    assert entries.second is not None
    x, second = _kernels.norm_modulate(
        launch,
        entries.second,
        x,
        site.norms[1].weight,
        rows.scale_mlp,
        rows.shift_mlp,
        rows.index,
        site.eps[1],
        branch=attended,
        gate=rows.gate_msa,
    )
    del attended
    mlp = _mlp_rows(launch, site, cast("Tensor", second))  # a norm's entry
    del second
    x, _ = _kernels.norm_modulate(
        launch,
        entries.residual,
        x,
        None,
        None,
        None,
        rows.index,
        0.0,
        branch=mlp,
        gate=rows.gate_mlp,
    )
    return x


def _parallel(
    site: _Site,
    launch: Launch,
    x: Tensor,
    rows: Modulation,
    arguments: Mapping[str, object],
) -> Tensor:
    normed = _first(site, launch, x, rows)
    # Attention first, then the MLP: its [tokens, inner] rows never wait beside q, k and v. Both
    # read one quantization of the normed rows, as one GEMM over all five would.
    with quantize_once(normed):
        attended = _attend(launch, site, [linear(normed) for linear in site.qkv], arguments)
        mlp = _mlp_rows(launch, site, normed)
    del normed
    x, _ = _kernels.norm_modulate(
        launch,
        site.layout.entries.residual,
        x,
        None,
        None,
        None,
        rows.index,
        0.0,
        branch=attended,
        other=mlp,
        gate=rows.gate_msa,
    )
    return x


def _attend(
    launch: Launch,
    site: _Site,
    qkv: list[Tensor],
    arguments: Mapping[str, object],
) -> Tensor:
    """A composed attention of `qkv` (to_q's, to_k's and to_v's rows, taken from the list so the
    projections go once normed): q/k norms and RoPE fused, the kernel Runtime selected, `to_out`."""
    layout, entries = site.layout, site.layout.entries
    heads = (site.attention.heads, layout.head_dim)
    # torch leaves `Tensor.unflatten` unannotated.
    q, k, v = (t.unflatten(-1, heads) for t in qkv)
    qkv.clear()
    if layout.rope is None or arguments[layout.rope.argument] is None:
        q, k = (norm(t) for norm, t in zip(site.qk, (q, k), strict=True))
    else:
        assert entries.rope is not None
        tables = _kernels.rope_tables(
            cast("_Rotary", arguments[layout.rope.argument]),
            interleaved=layout.rope.interleaved,
            rotary=layout.rotary,
        )
        q, k = (
            _kernels.head_norm_rope(
                launch, entries.rope, t, norm.weight, norm.eps, tables, layout.dtype
            )
            for norm, t in zip(site.qk, (q, k), strict=True)
        )
    from cozy_runtime.internal import attention_capture, attention_sol

    processor = site.attention.processor
    # The module is not called: its site's scope (its key norm, `attention_sol.outlier_refusal`)
    # and its capture name are set here.
    installed = vars(site.attention).get("_cozy_sol_site")
    token = attention_sol._SITE.set(installed.site) if installed is not None else None
    try:
        with attention_capture.at(site.attention):
            attended = dispatch_attention_fn(
                q,
                k,
                v,
                backend=processor._attention_backend,
                parallel_config=processor._parallel_config,
            )
    finally:
        if token is not None:
            attention_sol._SITE.reset(token)
    return cast("_Linear", site.out)(attended.flatten(2))  # a composed site has its `to_out`


#: A block's rotary argument (`Rope`): a complex table or a `(cos, sin)` pair.
type _Rotary = Tensor | tuple[Tensor, Tensor]


def _head_norm_forward(self: _HeadNorm, hidden_states: Tensor) -> Tensor:
    if self._cozy_shared is not None:  # the projections it follows have run: their shared operand goes
        release(self._cozy_shared)
    rope = self._cozy_rope
    # fp16 rows: the fp16 projection, or a processor's fp32 upcast of it.
    if rope is None or hidden_states.dim() != 4 or not _fusable(rope[3], hidden_states):
        return _head_norm_eager(self, hidden_states)
    launch, entry, tables, layout = rope
    return _kernels.head_norm_rope(
        launch, entry, hidden_states, self.weight, self.eps, tables, layout.dtype
    )


def _head_norm_eager(norm: _HeadNorm, hidden: Tensor) -> Tensor:
    """The replaced norm's own forward (a block still building its kernels, a call with no RoPE), cut as
    `execution.cuts` cuts a per-row norm: in pieces of whole rows where the room is short. A head norm reduces each
    row of its last axis alone (what `head_norm_rope` computes), so a piece is the whole's arithmetic."""
    from cozy_runtime.internal.execution import catch, cuts

    def eager(x: object, *args: object, **kwargs: object) -> object:
        return norm._cozy_eager(cast("Tensor", x))

    cut = cuts._norm(catch.site("head-norm") or "head-norm", norm, eager)
    return cast("Tensor", cut(hidden))


_FUSED: dict[tuple[type[nn.Module], str], type] = {}


def _fused[M: nn.Module](cls: type[M], kind: str) -> type[M]:
    """The installed subclass of `cls`: same parameters, buffers and state-dict keys. Its eager
    forward is `cls.forward`, taken here, so a subclass made after it (graphs' region class) still
    reaches it; `super(type(self), self)` there resolves to the fused forward again and recurses.
    A class fused already, or a subclass of one, is returned as is: fusing twice changes nothing."""
    if getattr(cls, "_cozy_fused", None) == kind:
        return cls
    if (cls, kind) not in _FUSED:
        body: dict[str, object] = {
            "__module__": __name__,
            "_cozy_fused": kind,
            "_cozy_eager": cls.forward,
        }
        if kind == "block":
            body["forward"] = _block_forward
        elif kind == "channel":
            body["forward"] = _channel_norm_forward
        elif kind == "identity":
            body["forward"] = _identity_forward
        elif kind == "lone-conv":
            body["forward"] = _lone_conv_forward
            body["_cozy_lone_conv"] = _lone_conv
        elif kind == "nearest":
            body["forward"] = torch.nn.Upsample.forward
        elif kind == "causal-conv":
            body["forward"] = _causal_forward
        elif kind == "conv-residual":
            body["forward"] = _residual_forward
        elif kind == "padded-conv":
            body["forward"] = _padded_forward
        elif kind == "int8-residual":
            body["forward"] = _int8_residual_forward
        elif kind == "int8-temporal":
            body["forward"] = _int8_temporal_forward
        else:
            body |= {"forward": _head_norm_forward, "_cozy_rope": None, "_cozy_shared": None}
        _FUSED[(cls, kind)] = type(f"Fused{cls.__name__}", (cls,), body)
    return cast("type[M]", _FUSED[(cls, kind)])  # a subclass of `cls`


def _census(module: nn.Module) -> tuple[object, ...]:
    return tuple(
        (name, tuple(value.shape), str(value.dtype), id(value))
        for name, value in (
            *module.named_parameters(remove_duplicate=False),
            *module.named_buffers(remove_duplicate=False),
        )
    )


def _report(plan: Plan, layout: DiTBlock, reason: str = "", blocks: int = 0) -> None:
    """Under the layout's kernel set name, as Runtime reports that set's failed build."""
    document: dict[str, object] = {"block": layout.block.__qualname__, "applied": not reason}
    document |= {"reason": reason} if reason else {"blocks": blocks}
    plan.report(layout.name, document)
    print(f"[cozy] {layout.name}: {json.dumps(document, sort_keys=True)}", file=sys.stderr)


def install(plan: Plan, layout: DiTBlock, *roots: nn.Module) -> str:
    """Fuse every `layout.block` under `roots` on `plan.device`: the plan's identity, or ""
    when the eager blocks serve (no CUDA sm80+, kernels absent or failed, or a block that is
    not the declared layout; reported). Never waits for the kernels' compile."""
    device = torch.device(plan.device)
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 8:
        _report(plan, layout, f"fused blocks serve CUDA sm80+, not {device}")
        return ""
    if _kernels.TRITON_ABSENT:
        _report(plan, layout, f"kernels_absent: {_kernels.TRITON_ABSENT}")
        return ""
    blocks: list[tuple[str, nn.Module]] = [
        (f"{index}.{path}", module)
        for index, root in enumerate(roots)
        for path, module in root.named_modules()
        if type(module) is layout.block
    ]
    if not blocks:
        # Installed already (the blocks are fused, a graph region's subclass included): a no-op.
        if any(
            getattr(type(m), "_cozy_fused", None) == "block"
            and getattr(vars(m).get("_cozy_dit"), "layout", None) == layout
            for root in roots
            for m in root.modules()
        ):
            return _identity(layout)
        _report(plan, layout, f"no {layout.block.__qualname__}")
        return ""
    switch = _Switch()
    try:
        sites = [(block, _site(block, layout, switch, path)) for path, block in blocks]
    except _Mismatch as exc:
        _report(plan, layout, str(exc))
        return ""
    before = [_census(root) for root in roots]
    # An attention module calls its q/k norms; a composed one launches them.
    heads: list[nn.Module] = (
        [norm for _, site in sites for norm in site.qk] if not layout.composed else []
    )
    eager = [(m, type(m)) for m in (*(block for block, _ in sites), *heads)]
    for norm in heads:
        norm.__class__ = _fused(type(norm), "head")
    for block, site in sites:
        block.__class__ = _fused(type(block), "block")
        cast("_FusedBlock", block)._cozy_dit = site  # its class is the fused one now
    if [_census(root) for root in roots] != before:
        raise RuntimeError("the fused substitution moved a parameter or buffer")

    def activate(launch: Launch) -> None:
        switch.launch = launch
        _report(plan, layout, blocks=len(blocks))

    try:
        if plan.when_ready is None:
            activate(plan.load(layout.kernels))
        elif not plan.when_ready(layout.kernels, activate):
            _report(plan, layout, "compiling; fused from the next request on")
    except KernelsUnavailable as exc:
        for module, cls in eager:
            module.__class__ = cls
        _report(plan, layout, f"{exc.code}: {exc}")
        return ""
    return _identity(layout)


@dataclass(frozen=True, slots=True)
class ChannelNorm:
    """A VAE's channel-first RMS norm, `F.normalize(x, dim=1) * scale * gamma [+ bias]` over
    `[batch, channels, ...]`, which Diffusers computes in fp32 and rounds back (Wan's `RMS_norm`,
    `QwenImageRMS_norm`, `QwenImage21RMS_norm`): one read for the squares, one for the writes,
    the same roundings. `silu` names, per block class, the norms its `nonlinearity` (a SiLU)
    follows; every call of that nonlinearity must follow one of them. Those norms apply the SiLU
    in the same kernel and the nonlinearity becomes the identity. Activations are `dtype`."""

    norm: type[nn.Module]
    silu: tuple[tuple[type[nn.Module], tuple[str, ...]], ...] = ()
    nonlinearity: str = "nonlinearity"
    dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    bias: bool = False
    entries: tuple[TritonEntry, ...] = field(init=False, repr=False, compare=False)
    """Built, as `kernels`, only where Triton imports; elsewhere the norms serve eager."""
    kernels: TritonKernels = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if _kernels.TRITON_ABSENT:
            return
        entries = _kernels.channel_entries(self.dtype, self.bias, bool(self.silu))
        object.__setattr__(self, "entries", entries)
        kernels = TritonKernels(self.name, entries, origin=_declaring_module())
        object.__setattr__(self, "kernels", kernels)

    @property
    def name(self) -> str:
        return f"fused.{self.norm.__name__.lower()[:44]}.{self.dtype}"

    @property
    def torch_dtype(self) -> torch.dtype:
        return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[self.dtype]


@dataclass(slots=True)
class _NormSite:
    layout: ChannelNorm
    switch: _Switch
    silu: bool
    scale: float
    eps: float


def _channel_norm_forward(self: _FusedChannelNorm, x: Tensor) -> Tensor:
    site: _NormSite = vars(self)["_cozy_norm"]
    launch, layout = site.switch.launch, site.layout
    bias = self.bias if isinstance(self.bias, torch.Tensor) else None
    if (
        _kernels.TRITON_ABSENT
        or launch is None
        or x.dtype is not layout.torch_dtype
        or x.dim() < 2
        or not _cuda(layout.torch_dtype, x, self.gamma, *(() if bias is None else (bias,)))
    ):
        y = self._cozy_eager(x)
        return torch.nn.functional.silu(y) if site.silu else y
    entry = layout.entries[int(site.silu)]
    return _kernels.channel_norm(launch, entry, x, self.gamma, bias, site.scale, site.eps)


def _identity_forward(self: nn.Module, x: Tensor) -> Tensor:
    return x


def _norm_site(
    norm: _FusedChannelNorm, layout: ChannelNorm, switch: _Switch, silu: bool, path: str
) -> _NormSite:
    channels = int(norm.gamma.shape[0])
    if not getattr(norm, "channel_first", False) or int(norm.gamma.numel()) != channels:
        raise _Mismatch(f"{path}: not a channel-first norm with one weight per channel")
    if float(getattr(norm, "scale", 0.0)) != channels**0.5:
        raise _Mismatch(f"{path}: scale is not sqrt({channels})")
    if isinstance(norm.bias, torch.Tensor) != layout.bias:
        raise _Mismatch(f"{path}: {'no ' if layout.bias else ''}bias, not as declared")
    if not isinstance(norm.bias, torch.Tensor) and norm.bias != 0.0:
        raise _Mismatch(f"{path}: a constant bias {norm.bias}")
    return _NormSite(layout, switch, silu, channels**0.5, 1e-12)


def install_norms(plan: Plan, layout: ChannelNorm, *roots: nn.Module) -> str:
    """Fuse every `layout.norm` under `roots` on `plan.device` [with the SiLU after it]: the
    plan's identity, or "" when the eager norms serve (no CUDA sm80+, kernels absent or failed,
    or a module that is not the declaration; reported). Never waits for the kernels' compile."""
    device = torch.device(plan.device)
    document: dict[str, object] = {"norm": layout.norm.__qualname__}

    def report(reason: str = "", **counts: int) -> str:
        outcome = {**document, "applied": not reason, **({"reason": reason} if reason else counts)}
        plan.report(layout.name, outcome)
        print(f"[cozy] {layout.name}: {json.dumps(outcome, sort_keys=True)}", file=sys.stderr)
        return ""

    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 8:
        return report(f"fused norms serve CUDA sm80+, not {device}")
    if _kernels.TRITON_ABSENT:
        return report(f"kernels_absent: {_kernels.TRITON_ABSENT}")
    norms = [
        (f"{index}.{path}", module)
        for index, root in enumerate(roots)
        for path, module in root.named_modules()
        if type(module) is layout.norm
    ]
    if not norms:
        return report(f"no {layout.norm.__qualname__}")
    fused_silu: set[int] = set()
    activations: dict[int, nn.Module] = {}
    for index, root in enumerate(roots):
        for path, block in root.named_modules():
            names = next((n for cls, n in layout.silu if type(block) is cls), None)
            if names is None:
                continue
            activation = getattr(block, layout.nonlinearity, None)
            if type(activation) is not torch.nn.SiLU:
                return report(f"{index}.{path}.{layout.nonlinearity}: not a SiLU")
            for name in names:
                norm = getattr(block, name, None)
                if type(norm) is not layout.norm:
                    return report(f"{index}.{path}.{name}: not a {layout.norm.__qualname__}")
                fused_silu.add(id(norm))
            activations[id(activation)] = activation
    parents = Counter(
        id(child) for root in roots for module in root.modules() for child in module.children()
    )
    if any(parents[key] != 1 for key in activations):
        return report("a declared nonlinearity is called by another module too")
    switch = _Switch()
    try:
        sites = [
            # `_norm_site` checks each is a channel-first norm.
            (
                norm,
                _norm_site(
                    cast("_FusedChannelNorm", norm), layout, switch, id(norm) in fused_silu, path
                ),
            )
            for path, norm in norms
        ]
    except _Mismatch as exc:
        return report(str(exc))
    before = [_census(root) for root in roots]
    eager = [(m, type(m)) for m in (*(n for n, _ in sites), *activations.values())]
    for norm, site in sites:
        norm.__class__ = _fused(type(norm), "channel")
        cast("_FusedChannelNorm", norm)._cozy_norm = site  # its class is the fused one now
    for activation in activations.values():
        activation.__class__ = _fused(type(activation), "identity")
    if [_census(root) for root in roots] != before:
        raise RuntimeError("the fused substitution moved a parameter or buffer")
    counts = {"norms": len(sites), "with_silu": len(fused_silu)}

    def activate(launch: Launch) -> None:
        switch.launch = launch
        report("", **counts)

    try:
        if plan.when_ready is None:
            activate(plan.load(layout.kernels))
        elif not plan.when_ready(layout.kernels, activate):
            report("compiling; fused from the next request on")
    except KernelsUnavailable as exc:
        for module, cls in eager:
            module.__class__ = cls
        return report(f"{exc.code}: {exc}")
    encoded = json.dumps(
        {
            "kernels": layout.kernels.identity,
            "norm": layout.norm.__qualname__,
            "silu": [[cls.__qualname__, list(names)] for cls, names in layout.silu],
            "dtype": layout.dtype,
            "bias": layout.bias,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return "sha256:" + hashlib.sha256(b"cozy.fusion.channel-norm\0" + encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class LoneFrame:
    """A video VAE decoding one image frame, `[batch, channels, 1, height, width]` with no frame
    cache (Diffusers' Wan and Qwen-Image VAEs). `conv`, its causal convolution (a Conv3d, or the
    Conv2d that specializes it to images, each padding by copy as `_padding` says), runs as one
    2-D convolution: on its last temporal tap, the only one a lone frame meets (the others meet
    the causal padding's zeros), with the spatial zero padding inside the convolution, so no
    padded copy is made. `upsample`, its nearest upsampler, runs in the activations' dtype:
    Diffusers' goes through fp32, and nearest only copies values, so the bits are the same."""

    conv: type[nn.Module]
    upsample: type[nn.Module] | None = None


def _lone_conv(self: _FusedConv, x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    return torch.nn.functional.conv2d(
        x,
        weight,
        bias,
        self.stride[-2:],
        self._cozy_lone,
        self.dilation[-2:],
        self.groups,
    )


def _lone_conv_forward(self: _FusedConv, x: Tensor, cache_x: Tensor | None = None) -> Tensor:
    if cache_x is not None or x.dim() != 5 or x.shape[2] != 1:
        return self._cozy_eager(x, cache_x)
    weight = self.weight if self.weight.dim() == 4 else self.weight[:, :, -1]
    y = self._cozy_lone_conv(x[:, :, 0], weight, self.bias)
    return y.unsqueeze(2)


def _lone_padding(conv: nn.Module, path: str) -> tuple[int, int]:
    """`conv`'s spatial zero padding (rows, columns) when a lone frame meets its last tap only."""
    pad = tuple(getattr(conv, "_padding", ()))
    if getattr(conv, "padding_mode", None) != "zeros":
        raise _Mismatch(f"{path}: not a zero-padded convolution")
    if isinstance(conv, torch.nn.Conv3d):
        frames = conv.kernel_size[0]
        if (
            tuple(conv.padding) != (0, 0, 0)
            or len(pad) != 6
            or pad[4:] != (frames - 1, 0)
            or conv.dilation[0] != 1
        ):
            raise _Mismatch(f"{path}: not a causal convolution padding {frames - 1} frames before")
    elif not isinstance(conv, torch.nn.Conv2d) or tuple(conv.padding) != (0, 0) or len(pad) != 4:
        raise _Mismatch(f"{path}: not a causal convolution")
    if pad[0] != pad[1] or pad[2] != pad[3]:
        raise _Mismatch(f"{path}: asymmetric spatial padding {pad[:4]}")
    return (int(pad[2]), int(pad[0]))


def install_lone_frame(plan: Plan, layout: LoneFrame, *roots: nn.Module) -> str:
    """`layout` on every `conv` and `upsample` under `roots`: the plan's identity, or "" when the
    eager modules serve (a module that is not the declaration; reported). No kernels, so CPU
    and GPU alike."""
    name = f"lone-frame.{layout.conv.__name__.lower()}"

    def report(reason: str = "", **counts: int) -> str:
        outcome = {
            "conv": layout.conv.__qualname__,
            "applied": not reason,
            **({"reason": reason} if reason else counts),
        }
        plan.report(name, outcome)
        print(f"[cozy] {name}: {json.dumps(outcome, sort_keys=True)}", file=sys.stderr)
        return ""

    found = [
        (f"{index}.{path}", module)
        for index, root in enumerate(roots)
        for path, module in root.named_modules()
    ]
    convs = [(path, m) for path, m in found if type(m) is layout.conv]
    upsamples = [(path, m) for path, m in found if type(m) is layout.upsample]
    if not convs:
        return report(f"no {layout.conv.__qualname__}")
    try:
        padding = [_lone_padding(conv, path) for path, conv in convs]
        for path, upsample in upsamples:
            if not isinstance(upsample, torch.nn.Upsample) or upsample.mode not in (
                "nearest",
                "nearest-exact",
            ):
                raise _Mismatch(f"{path}: not a nearest upsampler")
    except _Mismatch as exc:
        return report(str(exc))
    before = [_census(root) for root in roots]
    for (_, conv), pad in zip(convs, padding, strict=True):
        conv.__class__ = _fused(type(conv), "lone-conv")
        cast("_FusedConv", conv)._cozy_lone = pad  # its class is the fused one now
    for _, upsample in upsamples:
        upsample.__class__ = _fused(type(upsample), "nearest")
    if [_census(root) for root in roots] != before:
        raise RuntimeError("the lone-frame substitution moved a parameter or buffer")
    report(convs=len(convs), upsamples=len(upsamples))
    upsampler = getattr(layout.upsample, "__qualname__", None)
    encoded = json.dumps(
        {"conv": layout.conv.__qualname__, "upsample": upsampler},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return "sha256:" + hashlib.sha256(b"cozy.fusion.lone-frame\0" + encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class CausalConv:
    """A causal video convolution, `conv3d(pad(x))`: a Conv3d (no padding, dilation or groups of its own) whose
    `padding(module)` is its `Padding`: (left, right, top, bottom) pixels, the zero frames before, and whether the
    border reflects or is zero."""

    conv: type[nn.Module]
    padding: Callable[[nn.Module], Padding]


@dataclass(frozen=True, slots=True)
class ConvModulation:
    """A block's second argument `emb` modulating one step's norm (cr-327): `norm(h) * (1 + scale) + shift` before its
    SiLU, `scale, shift = rows(emb).chunk(2, dim=1)` in the block's dtype (`rows` a module's name, say an adaLN's
    SiLU + Linear)."""

    step: int
    rows: str


@dataclass(frozen=True, slots=True)
class ConvResidual:
    """A block whose forward is `shortcut(x) + convN(silu(normN(... conv1(silu(norm1(x))))))`: `steps`, its (norm, conv)
    pairs by name; `shortcut`, the module the residual passes through (absent, or None on a block, for none);
    `modulation`, a step's norm modulated by the block's second argument (`ConvBlocks` only)."""

    block: type[nn.Module]
    steps: tuple[tuple[str, str], ...]
    shortcut: str | None = None
    modulation: ConvModulation | None = None


@dataclass(frozen=True, slots=True)
class TemporalMix:
    """A block whose forward is `x + pointwise(depthwise(silu(norm(x))))` (cr-327): `depthwise` a Conv3d over time
    alone (kernel (5, 1, 1), one group a channel, zero padding (2, 0, 0)), `pointwise` a 1x1x1 Conv3d."""

    block: type[nn.Module]
    norm: str
    depthwise: str
    pointwise: str


@dataclass(frozen=True, slots=True)
class PaddedConv:
    """A block whose forward is `conv(pad(x))`: `pad(block)` the (left, right, top, bottom) pixels it reflects before
    its causal conv `conv`, whose own spatial padding is zero."""

    block: type[nn.Module]
    conv: str
    pad: Callable[[nn.Module], tuple[int, int, int, int]]


#: What a causal-conv encoder runs for a lone frame (a picture): each conv's last temporal tap (cr-323). In its plan
#: report, which the release gate's `h3-vae-picture` cell reads, and in its plan identity.
_LONE_FRAME = "last_tap"


@dataclass(frozen=True)
class CausalConvEncoder:
    """A causal-conv video encoder as Runtime runs it (cr-306): fp16 activations `channels_last_3d` from one conv to the
    next, each `silu(norm(x))` in front of a conv and the conv's padding one pass (`norm`, a GroupNorm of each frame
    alone: its statistics never mix frames), and every conv accumulating in fp16 (`accumulate`; its deepest reductions
    in fp32) with its bias and its block's residual in its epilogue. comfy-kitchen's kernels (#167), as ComfyUI's
    MiniMax H3 encoder runs under `--fast fp16_accumulation`. `blocks` are the forwards Runtime takes over; any other
    module calling a declared conv gets the fused conv alone. Anything the kernels decline runs on torch. A lone
    frame (a picture) runs each conv on its last temporal tap alone, the only one it meets (cr-323)."""

    conv: CausalConv
    norm: type[nn.Module]
    blocks: tuple[ConvResidual | PaddedConv, ...] = ()
    accumulate: Literal["fp16", "fp32"] = "fp16"

    @property
    def name(self) -> str:
        return f"fused.{self.conv.conv.__name__.lower()[:44]}.{self.accumulate}"

    def contract(self) -> dict[str, object]:
        def named(item: object) -> str:
            return f"{getattr(item, '__module__', '')}:{getattr(item, '__qualname__', '')}"

        return {
            "conv": named(self.conv.conv),
            "padding": named(self.conv.padding),
            "norm": named(self.norm),
            "blocks": [
                {
                    "block": named(b.block),
                    "steps": [list(s) for s in b.steps],
                    "shortcut": b.shortcut,
                }
                if isinstance(b, ConvResidual)
                else {"block": named(b.block), "conv": b.conv, "pad": named(b.pad)}
                for b in self.blocks
            ],
            "accumulate": self.accumulate,
        }


@dataclass(frozen=True, slots=True)
class _ConvSite:
    """An installed encoder's declaration, on each of its convs and blocks."""

    layout: CausalConvEncoder
    index: int
    #: a ConvResidual's (norm, conv) modules and shortcut; a PaddedConv's conv and pad
    steps: tuple[tuple[nn.Module | None, nn.Module], ...] = ()
    shortcut: nn.Module | None = None
    pad: tuple[int, int, int, int] = (0, 0, 0, 0)


def _conv_kernels(site: _ConvSite, x: Tensor) -> ModuleType | None | Literal[False]:
    """The encoder kernels for `x`, None where only the norm and pad pass serves (fp32 accumulation), and False where
    the eager forward serves: not fp16 on CUDA, or the kernels not serving here."""
    if not (x.is_cuda and x.dtype is torch.float16):
        return False
    kernels = _conv.kernels(site.index)
    if kernels is None:
        return False
    return kernels if site.layout.accumulate == "fp16" else None


def _norm_of(module: nn.Module | None) -> _conv.Norm | None:
    if module is None:
        return None
    weight, bias = getattr(module, "weight"), getattr(module, "bias")  # an affine GroupNorm's
    return weight, bias, int(getattr(module, "num_groups")), float(getattr(module, "eps"))


def _causal(
    site: _ConvSite,
    kernels: ModuleType | None,
    conv: nn.Module,
    x: Tensor,
    *,
    norm: nn.Module | None = None,
    extra: tuple[int, int, int, int] = (0, 0, 0, 0),
    residual: Tensor | None = None,
) -> Tensor:
    """`conv(pad(silu(norm(x))))` [+ residual]: the pass that normalizes and pads, then the conv. A lone frame (a
    picture) meets only the filter's last temporal tap, its causal zero frames the others: the pass writes no zero
    frames and the conv runs on that tap alone (cr-323)."""
    (left, right, top, bottom), front, fill = site.layout.conv.padding(conv)
    fused = cast("_FusedConv", conv)
    lone = _lone_frame(x, fused, front)
    padding: Padding = (
        (left + extra[0], right + extra[1], top + extra[2], bottom + extra[3]),
        0 if lone else front,
        fill,
    )
    module = kernels if kernels is not None else _conv.kernels(site.index)
    if norm is not None or any(padding[0]) or padding[1]:
        assert module is not None  # `_conv_kernels` served this call
        x = _conv.norm_pad(module, x, _norm_of(norm), padding, silu=norm is not None)
    stride = cast("tuple[int, int, int]", tuple(fused.stride))
    return _conv.conv3d(kernels, x, fused.weight, fused.bias, residual, stride, last_tap=lone)


def _lone_frame(x: Tensor, conv: _FusedConv, front: int) -> bool:
    """`x` is one frame and `conv` pads exactly its other temporal taps with zero frames before it."""
    return int(x.shape[2]) == 1 and front > 0 and front == int(conv.kernel_size[0]) - 1


def _causal_forward(self: nn.Module, x: Tensor, *args: object, **kwargs: object) -> Tensor:
    site: _ConvSite = vars(self)["_cozy_conv"]
    kernels = _conv_kernels(site, x)
    if kernels is False or args or kwargs:
        return cast("Tensor", cast("_FusedConvBlock", self)._cozy_eager(x, *args, **kwargs))
    return _causal(site, kernels, self, x)


def _residual_forward(self: nn.Module, x: Tensor, *args: object, **kwargs: object) -> Tensor:
    site: _ConvSite = vars(self)["_cozy_conv"]
    kernels = _conv_kernels(site, x)
    if kernels is False or args or kwargs:
        return cast("Tensor", cast("_FusedConvBlock", self)._cozy_eager(x, *args, **kwargs))
    h = x
    for at, (norm, conv) in enumerate(site.steps):
        residual = None
        if at == len(site.steps) - 1:
            residual = x if site.shortcut is None else cast("Tensor", site.shortcut(x))
        h = _causal(site, kernels, conv, h, norm=norm, residual=residual)
    return h


def _padded_forward(self: nn.Module, x: Tensor, *args: object, **kwargs: object) -> Tensor:
    site: _ConvSite = vars(self)["_cozy_conv"]
    kernels = _conv_kernels(site, x)
    if kernels is False or args or kwargs:
        return cast("Tensor", cast("_FusedConvBlock", self)._cozy_eager(x, *args, **kwargs))
    ((_, conv),) = site.steps
    return _causal(site, kernels, conv, x, extra=site.pad)


def install_encoder(plan: Plan, layout: CausalConvEncoder, *roots: nn.Module) -> str:
    """`layout` on every declared conv and block under `roots`: the plan's identity, or "" when the eager modules serve
    (no CUDA sm80+, no kernels in this wheel, or a module that is not the declaration; reported). The kernels pass
    their probe on this card before any call serves fused (`accel.fusion._conv`)."""
    device = torch.device(plan.device)
    document: dict[str, object] = {
        "conv": layout.conv.conv.__qualname__,
        "accumulate": layout.accumulate,
        "lone_frame": _LONE_FRAME,
    }

    def report(reason: str = "", **counts: int) -> str:
        outcome = {**document, "applied": not reason, **({"reason": reason} if reason else counts)}
        plan.report(layout.name, outcome)
        print(f"[cozy] {layout.name}: {json.dumps(outcome, sort_keys=True)}", file=sys.stderr)
        return ""

    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 8:
        return report(f"fused convs serve CUDA sm80+, not {device}")
    missing = _kernels_absent()
    if missing:
        return report(f"kernels_absent: {missing}")
    index = device.index if device.index is not None else torch.cuda.current_device()
    found = [
        (f"{i}.{path}", module)
        for i, root in enumerate(roots)
        for path, module in root.named_modules()
    ]
    convs = [(path, m) for path, m in found if type(m) is layout.conv.conv]
    if not convs:
        if any(getattr(type(m), "_cozy_fused", None) == "causal-conv" for _, m in found):
            return _encoder_identity(layout)  # installed already
        return report(f"no {layout.conv.conv.__qualname__}")
    sites: list[tuple[nn.Module, str, _ConvSite]] = []
    try:
        for path, conv in convs:
            _check_conv(layout, conv, path)
            sites.append((conv, "causal-conv", _ConvSite(layout, index)))
        for declared in layout.blocks:
            for path, block in found:
                if type(block) is not declared.block or "forward" in vars(block):
                    continue
                sites.append((block, *_block_site(layout, declared, block, path, index)))
    except _Mismatch as exc:
        return report(str(exc))
    # A block's own hooks run around its fused forward (the memory manager pages a resnet block in by
    # them); the norms and convs a fused block reads instead of calling would skip theirs.
    skipped = [m for _, _, site in sites for step in site.steps for m in step if m is not None]
    if any(_hooked(m) for m in skipped):
        return report("a hook on a norm or conv the fused blocks read instead of calling")
    before = [_census(root) for root in roots]
    eager = [(module, type(module)) for module, _, _ in sites]
    for module, kind, site in sites:
        module.__class__ = _fused(type(module), kind)
        cast("_FusedConvBlock", module)._cozy_conv = site  # its class is the fused one now
    if [_census(root) for root in roots] != before:
        raise RuntimeError("the fused substitution moved a parameter or buffer")
    # Opened here, off any request: its probe runs now, and a refusal leaves every call eager.
    name = f"cozy conv cuda:{index}"
    kernel_ready.ready(name, partial(_conv._open, index))
    refused = kernel_ready.failed(name)
    if refused is not None:
        for module, cls in eager:
            module.__class__ = cls
        return report(f"kernels_failed: {refused}")
    counts = Counter(kind for _, kind, _ in sites)
    report(
        convs=counts["causal-conv"], residuals=counts["conv-residual"], padded=counts["padded-conv"]
    )
    return _encoder_identity(layout)


def _encoder_identity(layout: CausalConvEncoder) -> str:
    document = {
        "kernels": prebuilt.artifact("_conv"),
        "layout": layout.contract(),
        "lone_frame": _LONE_FRAME,
    }
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(b"cozy.fusion.causal-conv-encoder\0" + encoded).hexdigest()


def _kernels_absent() -> str:
    from cozy_runtime import _kernels as wheel

    return wheel.ABSENT or getattr(wheel, "NO_CONV", "")


def _check_conv(layout: CausalConvEncoder, conv: nn.Module, path: str) -> None:
    if not isinstance(conv, torch.nn.Conv3d):
        raise _Mismatch(f"{path}: not a Conv3d")
    if (
        tuple(conv.padding) != (0, 0, 0)
        or tuple(conv.dilation) != (1, 1, 1)
        or conv.groups != 1
        or "forward" in vars(conv)
    ):
        raise _Mismatch(f"{path}: a Conv3d with its own padding, dilation or groups")
    try:
        (pad, front, fill) = layout.conv.padding(conv)
    except (AttributeError, TypeError, ValueError) as exc:
        raise _Mismatch(f"{path}: its padding: {exc}") from exc
    if fill not in ("reflect", "zeros") or len(pad) != 4 or min(*pad, front) < 0:
        raise _Mismatch(f"{path}: padding {pad}, {front} frames, {fill!r}")


def _block_site(
    layout: CausalConvEncoder,
    declared: ConvResidual | PaddedConv,
    block: nn.Module,
    path: str,
    index: int,
) -> tuple[str, _ConvSite]:
    def child(name: str) -> nn.Module | None:
        try:
            return block.get_submodule(name)
        except AttributeError:
            if name in vars(block) or getattr(block, name, 0) is None:
                return None
            raise _Mismatch(f"{path}: no {name}") from None

    if isinstance(declared, PaddedConv):
        conv = child(declared.conv)
        if conv is None or type(conv) is not layout.conv.conv:
            raise _Mismatch(f"{path}.{declared.conv}: not a {layout.conv.conv.__qualname__}")
        pad = tuple(int(v) for v in declared.pad(block))
        if len(pad) != 4 or min(pad) < 0 or (any(pad) and any(layout.conv.padding(conv)[0])):
            raise _Mismatch(f"{path}: pads {pad} before a conv that pads in space too")
        return "padded-conv", _ConvSite(layout, index, ((None, conv),), pad=pad)
    steps: list[tuple[nn.Module | None, nn.Module]] = []
    for norm_name, conv_name in declared.steps:
        norm, conv = child(norm_name), child(conv_name)
        if conv is None or type(norm) is not layout.norm or type(conv) is not layout.conv.conv:
            raise _Mismatch(
                f"{path}: {norm_name}, {conv_name} are not a {layout.norm.__qualname__} and a conv"
            )
        group = cast("torch.nn.GroupNorm", norm)
        if not isinstance(norm, torch.nn.GroupNorm) or not group.affine:
            raise _Mismatch(f"{path}.{norm_name}: not an affine GroupNorm")
        steps.append((norm, conv))
    shortcut = None if declared.shortcut is None else child(declared.shortcut)
    if not steps:
        raise _Mismatch(f"{path}: no steps")
    return "conv-residual", _ConvSite(layout, index, tuple(steps), shortcut)


@dataclass(frozen=True)
class ConvBlocks:
    """A conv network's residual blocks on int8-convrot convs, NDHWC from one to the next (cr-327): each block's convs
    are the int8 conv leaves of an int8 lane (`encoding.leaves.Int8ConvRotConvLeaf`), and each `silu(norm(x))` in front
    of one is a single pass that also rotates and quantizes it (`accel.fusion._conv8`): a GroupNorm over the whole
    sample (all its frames), its affine and any modulation folded into one per-channel affine. A residual rides the
    conv's epilogue. Each conv runs in bands of frames where the room is short (`_conv8.cut`), as the Conv3d it stands
    for is cut, and a step's output goes over the intermediate it read. `blocks` declare the forwards Runtime takes over: `ConvResidual` (with a `ConvModulation`, its
    forward takes `(x, emb)`) and `TemporalMix`. A block whose convs are not int8 leaves (a 16-bit lane), a card or
    shape the kernels do not serve, runs eager."""

    blocks: tuple[ConvResidual | TemporalMix, ...]

    @property
    def name(self) -> str:
        return "fused.conv-blocks.int8"

    def contract(self) -> dict[str, object]:
        def named(item: object) -> str:
            return f"{getattr(item, '__module__', '')}:{getattr(item, '__qualname__', '')}"

        return {
            "blocks": [
                {
                    "block": named(b.block),
                    "steps": [list(st) for st in b.steps],
                    "shortcut": b.shortcut,
                    "modulation": None
                    if b.modulation is None
                    else {"step": b.modulation.step, "rows": b.modulation.rows},
                }
                if isinstance(b, ConvResidual)
                else {
                    "block": named(b.block),
                    "norm": b.norm,
                    "depthwise": b.depthwise,
                    "pointwise": b.pointwise,
                }
                for b in self.blocks
            ]
        }


@dataclass(frozen=True, slots=True)
class _BlocksSite:
    """An installed `ConvBlocks` block: its declaration, the device it serves on and its path (its cuts' sites)."""

    declared: ConvResidual | TemporalMix
    index: int
    path: str


def _int8_leaf(module: nn.Module | None) -> bool:
    return getattr(module, "provider", None) == "cozy.int8-convrot.conv-leaf/1"


def _blocks_kernels(x: Tensor, site: _BlocksSite) -> ModuleType | None:
    """The int8 conv kernels for this call, None where the eager forward serves: not half NDHWC-able 512 channels on
    CUDA, or the kernels not serving this card."""
    if not (x.is_cuda and x.dtype in (torch.float16, torch.bfloat16) and x.dim() == 5):
        return None
    if int(x.shape[1]) != _conv8.CHANNELS:
        return None
    return _conv8.kernels(site.index)


def _rows(x: Tensor) -> Tensor:
    """`x` [N, C, D, H, W] as its NDHWC rows [N, D, H, W, C] (a view of `channels_last_3d` memory)."""
    return x.contiguous(memory_format=torch.channels_last_3d).permute(0, 2, 3, 4, 1)


def _int8_residual_forward(self: nn.Module, x: Tensor, *args: object, **kwargs: object) -> Tensor:
    site: _BlocksSite = vars(self)["_cozy_blocks"]
    declared = cast("ConvResidual", site.declared)
    eager = cast("_FusedConvBlock", self)._cozy_eager
    modulated = declared.modulation is not None
    module = None if kwargs or len(args) != int(modulated) else _blocks_kernels(x, site)
    steps = [
        (cast("torch.nn.GroupNorm", self.get_submodule(n)), cast("_Int8Conv", self.get_submodule(c)))
        for n, c in declared.steps
    ]
    if module is None or not all(_int8_leaf(conv) and conv.served(x) for _, conv in steps):
        return cast("Tensor", eager(x, *args, **kwargs))
    rows = _rows(x)
    h = rows
    for at, (norm, conv) in enumerate(steps):
        scale = shift = None
        if declared.modulation is not None and at == declared.modulation.step:
            emb = cast("Tensor", args[0])
            made = cast("Tensor", self.get_submodule(declared.modulation.rows)(emb)).to(x.dtype)
            scale, shift = made.reshape(made.shape[0], -1).chunk(2, dim=1)
        mean, rstd = _conv8.stats(module, h, norm.num_groups, norm.eps)
        a, b = _conv8.affine(mean, rstd, norm.weight, norm.bias, scale, shift)
        residual = None
        if at == len(steps) - 1:
            shortcut = None if declared.shortcut is None else self.get_submodule(declared.shortcut)
            residual = rows
            if shortcut is not None and type(shortcut) is not torch.nn.Identity:
                residual = _rows(cast("Tensor", shortcut(x)))
        # Cut by frames as the Conv3d it stands for is; a step's own intermediate is dead once read, so the next
        # step's output goes over it.
        out = _conv8.cut(f"{site.path}:frames#{at}", module, h, a, b, conv.encoded(), x.dtype,
                         residual=residual, into=None if h is rows else h)  # fmt: skip
        if out is None:
            raise RuntimeError(f"cozy conv8: a served conv of {type(self).__name__} was refused")
        h = out
    return h.permute(0, 4, 1, 2, 3)


def _int8_temporal_forward(self: nn.Module, x: Tensor, *args: object, **kwargs: object) -> Tensor:
    site: _BlocksSite = vars(self)["_cozy_blocks"]
    declared = cast("TemporalMix", site.declared)
    eager = cast("_FusedConvBlock", self)._cozy_eager
    module = None if args or kwargs else _blocks_kernels(x, site)
    norm = cast("torch.nn.GroupNorm", self.get_submodule(declared.norm))
    depthwise = cast("torch.nn.Conv3d", self.get_submodule(declared.depthwise))
    pointwise = cast("_Int8Conv", self.get_submodule(declared.pointwise))
    if module is None or not (_int8_leaf(pointwise) and pointwise.served(x)):
        return cast("Tensor", eager(x, *args, **kwargs))
    rows = _rows(x)
    mean, rstd = _conv8.stats(module, rows, norm.num_groups, norm.eps)
    a, b = _conv8.affine(mean, rstd, norm.weight, norm.bias)
    taps = depthwise.weight.float().reshape(_conv8.CHANNELS, _conv8.TEMPORAL_TAPS)
    bias = None if depthwise.bias is None else depthwise.bias.float()
    out = _conv8.cut(f"{site.path}:frames", module, rows, a, b, pointwise.encoded(), x.dtype, mix=(taps, bias),
                     residual=rows)  # fmt: skip
    if out is None:
        raise RuntimeError(f"cozy conv8: the pointwise conv of {type(self).__name__} was refused")
    return out.permute(0, 4, 1, 2, 3)


def _check_blocks(declared: ConvResidual | TemporalMix, block: nn.Module, path: str) -> None:
    def child(name: str) -> nn.Module:
        try:
            return block.get_submodule(name)
        except AttributeError:
            raise _Mismatch(f"{path}: no {name}") from None

    def group(name: str) -> None:
        norm = child(name)
        if not isinstance(norm, torch.nn.GroupNorm) or not norm.affine:
            raise _Mismatch(f"{path}.{name}: not an affine GroupNorm")
        if norm.num_channels != _conv8.CHANNELS or (_conv8.CHANNELS // norm.num_groups) % 8:
            raise _Mismatch(f"{path}.{name}: {norm.num_channels} channels in {norm.num_groups} groups")

    if isinstance(declared, TemporalMix):
        group(declared.norm)
        dw = child(declared.depthwise)
        if not (
            isinstance(dw, torch.nn.Conv3d)
            and tuple(dw.kernel_size) == (_conv8.TEMPORAL_TAPS, 1, 1)
            and dw.groups == _conv8.CHANNELS
            and tuple(dw.padding) == (_conv8.TEMPORAL_TAPS // 2, 0, 0)
            and tuple(dw.stride) == (1, 1, 1)
            and dw.padding_mode == "zeros"
        ):
            raise _Mismatch(f"{path}.{declared.depthwise}: not a depthwise (5, 1, 1) conv over time")
        child(declared.pointwise)
        return
    for norm, conv in declared.steps:
        group(norm)
        child(conv)
    if declared.modulation is not None:
        if not 0 <= declared.modulation.step < len(declared.steps):
            raise _Mismatch(f"{path}: modulation of step {declared.modulation.step}")
        child(declared.modulation.rows)
    if declared.shortcut is not None:
        child(declared.shortcut)


def install_conv_blocks(plan: Plan, layout: ConvBlocks, *roots: nn.Module) -> str:
    """`layout` on every declared block under `roots`: the plan's identity, or "" when the eager blocks serve (no int8
    conv kernels on this card, no int8 conv leaves under `roots`, or a block that is not the declaration; reported).
    The kernels pass their probe on this card before a call serves fused (`accel.fusion._conv8`)."""
    device = torch.device(plan.device)
    document: dict[str, object] = {"blocks": [b.block.__qualname__ for b in layout.blocks]}

    def report(reason: str = "", **counts: int) -> str:
        outcome = {**document, "applied": not reason, **({"reason": reason} if reason else counts)}
        plan.report(layout.name, outcome)
        print(f"[cozy] {layout.name}: {json.dumps(outcome, sort_keys=True)}", file=sys.stderr)
        return ""

    if device.type != "cuda":
        return report(f"int8 convs serve CUDA, not {device}")
    missing = _kernels_absent()
    if missing:
        return report(f"kernels_absent: {missing}")
    index = device.index if device.index is not None else torch.cuda.current_device()
    found = [(f"{i}.{path}", m) for i, root in enumerate(roots) for path, m in root.named_modules()]
    if not any(_int8_leaf(m) for _, m in found):
        return report("no int8 conv leaves: a 16-bit lane runs eager")
    sites: list[tuple[nn.Module, str, _BlocksSite]] = []
    try:
        for declared in layout.blocks:
            kind = "int8-temporal" if isinstance(declared, TemporalMix) else "int8-residual"
            for path, block in found:
                if getattr(type(block), "_cozy_fused", None) == kind:
                    continue  # installed already
                if type(block) is not declared.block or "forward" in vars(block):
                    continue
                _check_blocks(declared, block, path)
                sites.append((block, kind, _BlocksSite(declared, index, path)))
    except _Mismatch as exc:
        return report(str(exc))
    read = [
        block.get_submodule(name)
        for block, _, site in sites
        for name in (
            [n for step in site.declared.steps for n in step]
            if isinstance(site.declared, ConvResidual)
            else [site.declared.norm, site.declared.depthwise, site.declared.pointwise]
        )
    ]
    if any(_hooked(m) for m in read):
        return report("a hook on a norm or conv the fused blocks read instead of calling")
    name = f"cozy conv8 cuda:{index}"
    kernel_ready.ready(name, partial(_conv8._open, index))
    refused = kernel_ready.failed(name)
    if refused is not None:
        return report(f"kernels_failed: {refused}")
    before = [_census(root) for root in roots]
    for module, kind, site in sites:
        module.__class__ = _fused(type(module), kind)
        cast("_FusedConvBlock", module)._cozy_blocks = site  # its class is the fused one now
    if [_census(root) for root in roots] != before:
        raise RuntimeError("the fused substitution moved a parameter or buffer")
    counts = Counter(kind for _, kind, _ in sites)
    report(residuals=counts["int8-residual"], temporal=counts["int8-temporal"])
    document = {"kernels": prebuilt.artifact("_conv"), "layout": layout.contract()}
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(b"cozy.fusion.conv-blocks\0" + encoded).hexdigest()


__all__ = [
    "CausalConv",
    "CausalConvEncoder",
    "ChannelNorm",
    "ConvBlocks",
    "ConvModulation",
    "ConvResidual",
    "DiTBlock",
    "GatedMLP",
    "LoneFrame",
    "Modulation",
    "PaddedConv",
    "Padding",
    "Rope",
    "TemporalMix",
    "install",
    "install_conv_blocks",
    "install_encoder",
    "install_lone_frame",
    "install_norms",
]
