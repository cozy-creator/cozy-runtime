"""Model weights: Runtime builds each model on meta, and its local residency module
fills ordinary Torch tensors from TensorFS at declared component/block boundaries.

`Backend` is the loader's backend. `fit` judges, `materialize` keeps weights on meta and derived
buffers real, `fill` checks each destination against its stored row, and `commit` installs
encoded leaves, loads each component (`Memory.load`) and puts the execution layer's catch on it.
A stored tensor becomes the module's through its route (`_Routes`: as stored, decoded, or a
native leaf's buffers); a LoRA'd linear bakes on page-in (`_Bakes`), named by its fill identity.
`Placement` is what Runtime mechanisms reach a placed component through: graph pins, KV caches
and notes.
"""

from __future__ import annotations

import contextvars
import functools
import hashlib
import time
import warnings
import zlib
from collections import Counter
from collections.abc import Callable, Collection, Hashable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

from cozy_runtime import graphs
from cozy_runtime.author._errors import CapabilityError
from cozy_runtime.author._loader import (
    TENSORFS_NAMES,
    Census,
    TensorLike,
    TensorSpec,
    _members,
    canonical_dtype,
)
from cozy_runtime.author._model import PLACED, LoRAServing
from cozy_runtime.internal import decode_kernels, execution, lora_bake
from cozy_runtime.internal.accel import ResidencyError, StaleBinding
from cozy_runtime.internal.encoding.formats import TORCH_DTYPES, Leaf, LeafProvider, is_conv_declared
from cozy_runtime.internal.encoding.adapters import CoreDequant
from cozy_runtime.internal.encoding.leaves import GgmlNativeLeaf
from cozy_runtime.internal.encoding.leaves import sites as leaf_sites
from cozy_runtime.internal.encoding.selection import (
    DeviceFacts,
    Selection,
    admit,
    device_line,
    implementation_digest,
    launch_providers,
)
from cozy_runtime.internal.fill import (
    Checkpoint,
    FitVerdict,
    PlanRow,
    TensorRequirement,
    _refuse,
    dtype_name,
    servability,
)
from cozy_runtime.internal.fill import fit as fill_fit
from cozy_runtime.internal.parallel import ulysses  # noqa: F401 (Ulysses' torch side, served)
from cozy_runtime.internal.residency import (
    Binding,
    Declared,
    Hold,
    Level,
    Memory,
    Model,
    Placeholder,
    Region,
    Request,
    TensorLayout,
    Weights,
    _unit,
    paging,
    split,
    uncached,
)
from cozy_runtime.internal.resolution import ResolvedModelPlan, TensorResolution

if TYPE_CHECKING:
    import torch
    from torch import Tensor

    class _Adopting(Protocol):
        """An svdq leaf (`SvdqLinear.adopt`): told its LoRAs' factors as it runs, or None."""

        def adopt(self, lora: Callable[[], list[tuple[object, Tensor, Tensor, float]]] | None) -> None: ...
    from torch.nn import Linear, Module


# ---------------------------------------------------------------------------- the backend


class Backend:
    """The loader's `Backend` (§1.1's one fill path): construction on meta, then each component
    registered with the executor's `Memory`."""

    def __init__(
        self,
        checkpoints: Mapping[str, Checkpoint],
        rows: Sequence[PlanRow],
        *,
        torch: ModuleType,
        plan: ResolvedModelPlan,
        memory: Memory,
        device: torch.device,
        construction: str,
        device_facts: DeviceFacts,
        release: str,
        custody: str = "canonical",
    ) -> None:
        self.memory = memory
        self.device = device
        self.release = release
        self.torch = torch
        self.construction = construction
        self.checkpoints = dict(checkpoints)
        self.plan = {row.key: row for row in rows}
        self.custody = custody
        self.state = "open"
        self.expected: dict[str, frozenset[str]] = {}
        #: component -> stored tensors the code does not build: never read or mapped
        self.skipped: dict[str, list[str]] = {}
        self.enqueued: dict[str, TensorLike] = {}
        self.roots: dict[str, Module] = {}
        #: each component's loaded model, and its LoRA bakes
        self.models: dict[str, Model] = {}
        self.bakes: dict[str, _Bakes] = {}
        #: id(module) -> the loaded model (of any construction) and path holding it, and the module
        self.owned: dict[int, tuple[Model, str, object]] = {}
        self.indexed: tuple[int, ...] = ()
        #: its construction's key: a bake reads only that construction's models (`_owner`)
        self.key = construction.partition("#")[0]
        self.derived: dict[str, dict[tuple[Module, str], Tensor]] = {}
        #: Persistent buffers the checkpoint does not store (full keys): they keep their values.
        self.unstored: set[str] = set()
        self.stats: dict[str, float] = {}
        #: the registration's own legs (leaves installed, each component's load and catch), in
        #: execution order: what the construction's `fill` leg spent beside validation
        self.legs: list[tuple[str, float]] = []
        self.device_facts = device_facts
        self.providers = launch_providers()
        self.execution = plan
        self.resolved: dict[str, TensorResolution] = plan.by_key()
        planned, held = set(self.resolved), set(self.plan)
        if planned != held:
            raise _refuse(
                "plan_divergence",
                f"the resolved plan [{plan.digest()[:19]}…] names {len(planned)} destinations "
                f"and this checkpoint set supplies {len(held)}: missing from the plan "
                f"{sorted(held - planned)[:3]}, absent from the checkpoint "
                f"{sorted(planned - held)[:3]}",
                sorted(planned ^ held)[:6],
            )
        self.servability = servability(rows, plan)
        self.selected: dict[str, Selection] = {
            key: self._select(key, row) for key, row in self.plan.items()
        }
        if device.type == "cuda":
            # The decode cores' sets this load decodes with build beside its fill: each decoded
            # float tensor's, and each ggml leaf's (its token-table lookup and fallback decode).
            cores = {
                s.provider.encoding
                for s in self.selected.values()
                if isinstance(s.provider, (CoreDequant, GgmlNativeLeaf))
            }
            decode_kernels.prime(torch, device.index or 0, cores)
        self.encoded_leaves = "refuse"
        #: contract key -> (installed leaf, replaced module, derived roles)
        self.leaves: dict[str, tuple[Leaf, object, tuple[str, ...]]] = {}
        #: (component, provider) -> installed leaves, counted when they install (`gemm.selected`)
        self.gemm_sites: Counter[tuple[str, str]] = Counter()
        #: component -> its 16-bit stored float dtypes, which a CPU executor computes in float32
        self.widened: dict[str, tuple[str, ...]] = {}

    def _select(self, key: str, row: PlanRow) -> Selection:
        """The plan's provider for one destination, matched by digest against this build and
        admitted on this device. Anything else is `plan_divergence`, never a re-selection."""
        resolved = self.resolved.get(key)
        if resolved is None:
            raise _refuse("plan_divergence", f"{key}: the plan names no such destination", [key])
        actual = (row.encoded.scheme, tuple(row.shape), dtype_name(row.dtype))
        planned = (resolved.encoding, tuple(resolved.geometry), resolved.output_dtype)
        if actual != planned:
            raise _refuse(
                "plan_divergence",
                f"{key}: the plan priced encoding/geometry/dtype {planned} and the checkpoint "
                f"holds {actual}",
                [key],
            )
        provider = next(
            (
                c
                for c in self.providers.get(row.encoded.scheme, ())
                if implementation_digest(c) == resolved.implementation_digest
            ),
            None,
        )
        if provider is None or str(provider.route) != resolved.route:
            raise _refuse(
                "plan_divergence",
                f"{key}: the plan executes {resolved.implementation} "
                f"[{resolved.implementation_digest[:19]}…, {resolved.route}] and this build "
                + (
                    "carries no implementation with that digest"
                    if provider is None
                    else f"has it on route {provider.route!r}"
                ),
                [key],
            )
        why = admit(provider, self.device_facts, resolved.output_dtype, row.encoded)
        if why:
            raise _refuse(
                "plan_divergence",
                f"{key}: {device_line(self.device_facts)} does not serve "
                f"{resolved.implementation}: {why}",
                [key],
            )
        return Selection(provider, row.encoded, resolved.reason)

    # -- the Backend protocol

    @property
    def bound(self) -> frozenset[str]:
        """The components the binding selects; the construction's others stay on meta."""
        return frozenset(self.checkpoints)

    def expect(self, sets: Mapping[str, Sequence[str]]) -> None:
        """Completeness sets: a destination the census never reaches refuses the commit."""
        self.expected = {name: frozenset(keys) for name, keys in sets.items()}

    def fit(self, walked: Census, *, encoded_leaves: str) -> FitVerdict | None:
        """`fill.fit` over the serving census, per checkpoint the census reads."""
        by_checkpoint: dict[str, tuple[Checkpoint, list[str]]] = {}
        for component in walked.components:
            checkpoint = self.checkpoints.get(component)
            if checkpoint is None:
                raise _refuse(
                    "destination_absent",
                    f"the construction built component {component!r} and the binding names "
                    f"no checkpoint for it (bound: {', '.join(sorted(self.checkpoints))})",
                    [component],
                )
            by_checkpoint.setdefault(checkpoint.id, (checkpoint, []))[1].append(component)
        verdict: FitVerdict | None = None
        ignored: list[str] = []
        unstored: list[str] = []
        warnings: list[str] = []
        routes = {"verbatim": 0, "decoded_float": 0, "encoded_gemm": 0}
        planned = {key: t.route for key, t in self.resolved.items()}
        for checkpoint, constructed in by_checkpoint.values():
            members = set(constructed)
            requirements = [
                TensorRequirement(
                    component=d.component,
                    key=d.key[len(d.component) + 1 :],
                    shape=list(d.spec.shape),
                    logical_dtype=d.spec.dtype,
                    buffer=d.buffer,
                )
                for d in walked.destinations
                if d.component in members
            ]
            fit = fill_fit(
                requirements,
                checkpoint,
                planned=planned,
                encoded_leaves=encoded_leaves == "accept",
                custody=self.custody,
                device=self.device_facts.predicate,
            )
            if not fit.get("ok"):
                return fit
            verdict = fit
            extras = [str(k) for k in fit.get("ignored", ())]
            ignored.extend(extras)
            if extras:
                warnings.append(str(fit.get("warning") or self._skipped_line(extras)))
            unstored.extend(str(k) for k in fit.get("unstored", ()))
            counted: Mapping[str, int] = fit.get("routes", {})
            for route in routes:
                routes[route] += int(counted.get(route, 0))
        if verdict is None:
            return None
        for full in ignored:
            component, _, key = full.partition("/")
            self.skipped.setdefault(component, []).append(key)
            if component in self.expected:
                self.expected[component] -= {f"{component}.{key}"}
        self.unstored = {full.replace("/", ".", 1) for full in unstored}
        if unstored:
            more = f", and {len(unstored) - 5} more" if len(unstored) > 5 else ""
            warnings.append(
                f"{len(unstored)} persistent buffer(s) the checkpoint does not store keep their "
                f"constructed values: {', '.join(unstored[:5])}{more}"
            )
        if len(by_checkpoint) > 1:
            verdict = {**verdict, "ignored": ignored, "routes": routes}
        return {**verdict, "unstored": unstored, "warnings": warnings}

    def _skipped_line(self, extras: Sequence[str]) -> str:
        """TensorFS 0.3.90's warning for the stored tensors fit skipped: how many, how many
        bytes, and the first five."""
        rows = (self.plan.get(full.replace("/", ".", 1)) for full in extras)
        nbytes = sum(row.stored_nbytes for row in rows if row is not None)
        more = f", and {len(extras) - 5} more" if len(extras) > 5 else ""
        return (
            f"{len(extras)} stored tensor(s) the code does not build were skipped, not "
            f"loaded: {nbytes} B ({', '.join(extras[:5])}{more})"
        )

    def materialize(
        self, obj: object, walked: Census, *, encoded_leaves: str = "refuse"
    ) -> Mapping[str, TensorLike]:
        """Weights go to meta, persistent buffers the checkpoint stores included, so varena binds
        every stored tensor at every name and a read anywhere gets the checkpoint's value.
        Derived (non-persistent) buffers, and persistent ones the checkpoint does not store, move
        to the device with the values their construction computed."""
        self.encoded_leaves = encoded_leaves
        native = sorted(k for k, t in self.resolved.items() if t.route == "encoded_gemm")
        if native and encoded_leaves != "accept":
            raise _refuse(
                "leaf_unconsented",
                f"{len(native)} of this artifact's tensors ({', '.join(native[:3])}…) serve "
                f"through a native encoded leaf on {device_line(self.device_facts)}, and this "
                f"package declares encoded_leaves={encoded_leaves!r}: the leaf replaces the "
                'linear op, so the package must state `encoded_leaves="accept"`',
                native[:6],
            )
        roots = dict(_members(obj))
        live = dict(walked.live)
        stored = {d.key for d in walked.destinations if d.buffer}
        for name in walked.components:
            member = roots.get(name)
            if not isinstance(member, self.torch.nn.Module):
                continue
            self.roots[name] = member
            live.update(_weightless_buffers(member, name, stored))
            self.derived[name] = _derived_values(member, name, self.unstored)
            _restore_derived(self.derived[name], self.device)
        return live

    def fill(self, key: str, spec: TensorSpec, destination: TensorLike) -> None:
        """Validate one destination against its stored row. Nothing moves."""
        row = self.plan.get(key)
        if row is None:
            raise _refuse(
                "destination_absent",
                f"{key!r} is not a destination this checkpoint supplies",
                [key],
            )
        shape = tuple(destination.shape)
        conv = row.encoded.scheme == "int8.convrot" and is_conv_declared(row.shape, shape)
        if (shape != tuple(row.shape) and not conv) or (spec.nbytes and spec.nbytes != row.nbytes):
            raise _refuse(
                "length_mismatch",
                f"{key}: the destination is {shape} and the checkpoint supplies {row.shape} "
                f"({row.nbytes} B)",
                [key],
            )
        if dtype_name(destination.dtype) != dtype_name(row.dtype):
            raise _refuse(
                "dtype_mismatch",
                f"{key}: the checkpoint's logical dtype is {row.dtype} and the destination is "
                f"{dtype_name(destination.dtype)}",
                [key],
            )
        self.enqueued[key] = destination
        self.state = "staging"

    def commit(self) -> None:
        """Install encoded leaves on meta, then register every component with the memory."""
        missing = sorted(
            key
            for name, keys in self.expected.items()
            if name in self.roots
            for key in keys
            if key not in self.enqueued
        )
        if missing:
            raise _refuse(
                "incomplete_fill",
                f"{len(missing)} destination(s) never reached the fill plane "
                f"({', '.join(missing[:4])}): a component's destinations all fill or none commits",
                missing[:6],
            )
        started = leg = time.perf_counter()
        order = list(self.enqueued)
        self.leaves = {
            key: self._install_leaf(key) for key in order if self._route(key) == "encoded_gemm"
        }
        self.gemm_sites = leaf_sites(self.leaves)
        leg = self._leg("leaves", leg)
        for name, root in self.roots.items():
            uncached(root)  # every component the loader built, weights or none
            keys = [key for key in order if self.plan[key].component == name]
            if keys:
                self.models[name] = self._register(name, root, keys)
        if self.device.type == "cuda" and any(b.bakes for b in self.bakes.values()):
            lora_bake.warm(self.torch, self.device.index or 0)  # built since the start
            self._leg("lora_warm", leg)
        self.stats["register_ms"] = round((time.perf_counter() - started) * 1000, 2)
        self.state = "ready"

    def poison(self, keys: Sequence[str]) -> None:
        """Abort: every registered model goes."""
        self.close()
        self.state = "poisoned"

    def close(self) -> None:
        for model in self.models.values():
            for _, release in graphs.DECODERS:
                release(model.module)
            graphs.release(self.torch, model.module)
            model.close()
        self.models.clear()
        self.owned, self.indexed = {}, ()

    def sizes(self) -> dict[str, int]:
        """Each loaded component's stored bytes."""
        held: dict[str, int] = {}
        for row in self.plan.values():
            if row.component in self.models:
                held[row.component] = held.get(row.component, 0) + row.stored_nbytes
        return held

    # -- construction internals

    def _owner(self, module: object) -> tuple[Model, str] | None:
        """The loaded model and module path that hold `module`: one of this construction's, its
        own or another slot's (H3's turbo overlay beside its base); None for tensors the package
        holds itself. Weights of a model another construction loaded, or of one no longer loaded,
        refuse: a call reads only what its construction loaded, so a release takes nothing one
        reads. Indexed once per set of loaded models: a fill asks for every hooked linear of every
        block it fills."""
        models = list(self.memory.models.values())
        loaded = tuple(map(id, models))
        if loaded != self.indexed:  # a model loaded, closed or reloaded since
            self.indexed = loaded
            self.owned = {
                id(sub): (model, path, sub)
                for model in models
                for path, sub in model.module.named_modules()
            }
        held = self.owned.get(id(module))
        if held is not None and held[2] is module:
            if held[0].construction != self.key:
                raise CapabilityError(
                    f"LoRA factors at {held[1]} are weights of {held[0].name}, which another "
                    "construction loaded: a call reads only the models its own construction loaded",
                    code="model_not_in_construction",
                )
            return held[0], held[1]
        if isinstance(module, self.torch.nn.Module) and any(
            isinstance(t, Placeholder) for t in module.parameters()
        ):
            raise CapabilityError(
                "LoRA factors are weights of a model no longer loaded (its construction was "
                "released): a call reads only the models its own construction loaded",
                code="model_not_loaded",
            )
        return None

    @contextmanager
    def _reading(self, module: object) -> Iterator[None]:
        """`module`'s stored tensors bound while a fill reads them outside its model's forward
        (a LoRA source's factors): only the piece of that model which holds `module` (its
        block, with the model's common), released once read."""
        owned = self._owner(module)
        if owned is None:  # not a loaded model's: its tensors are its own
            yield
            return
        binding = owned[0].retain((owned[1],))
        try:
            with binding.prepare():
                yield
        finally:
            binding.close()

    def merge_ahead(self) -> list[dict[str, object]]:
        """This construction's LoRAs merged ahead of any request (cl-1318; Paul, 11-19: "if you have
        to do a LoRA merge, do it as soon as possible, prior to receiving a request"): each LoRA'd
        component's every block filled once, on the GPU, under the fill its request will ask (its
        declared LoRAs, and an overlay's arming read off the loaded models, `_Bakes.ahead`). Each
        merged page stays in the host tier and is written to the OS's temporary storage (TensorFS
        `derived`), where a later load, in this process or another, reads it at the disk's bound.
        A call that comes meanwhile waits for it, as for any `map`. What each merge did."""
        merged: list[dict[str, object]] = []
        torch = self.torch
        group = torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1
        for name, bakes in self.bakes.items():
            model = self.models.get(name)
            if model is None or model.closed or bakes.gpu is None:
                continue
            arming = bakes.ahead()
            if not arming and not bakes.merges():
                continue
            how: lora_bake.How = "eager" if group else lora_bake.served(torch, bakes.gpu)
            try:
                context = contextvars.copy_context()
                facts: dict[str, object] = context.run(self._merge, bakes, model, arming, how)
            except Exception as exc:  # its request merges what this didn't, as before
                facts = {"how": how, "error": f"{type(exc).__name__}: {exc}"[:300]}
            merged.append({"component": name, "armed": len(arming), **facts})
        return merged

    def _merge(
        self,
        bakes: _Bakes,
        model: Model,
        arming: dict[LoRASource, Factors],
        how: lora_bake.How,
    ) -> dict[str, object]:
        """`model`'s merge, in a context of its own: its fill choice and arming are this thread's
        alone. The overlay's factors are held for it whole, one read, as each block's bake reads
        them."""
        bakes.choose("bake", how=how)
        _AHEAD.set(arming)
        overlays = {owned[0] for f in arming.values() if (owned := self._owner(f)) is not None}
        with ExitStack() as held:
            for overlay in overlays:
                binding = overlay.retain(("",))
                held.callback(binding.close)
                held.enter_context(binding.prepare())
            return {"how": bakes.how, **self.memory.fill_each(model)}

    def _route(self, key: str) -> str:
        return str(self.selected[key].provider.route)

    def _register(self, name: str, root: Module, keys: list[str]) -> Model:
        """One component loaded into the memory: its stored tensors, bound through their
        routes, its LoRAs baked on page-in, under the execution layer's catch. Served in eval
        mode: a model built in training mode would apply its dropouts to every request."""
        leg = time.perf_counter()
        root.eval()
        rows = {self.plan[key].name: self.plan[key] for key in keys}
        checkpoint = self.checkpoints[name]
        bound = {stored: row.key.partition(".")[2] for stored, row in rows.items()}
        # The paging blocks, found once and split where a unit is too large: residency, the bakes
        # and the execution catch all read these (`Declared.blocks`).
        rule, found = paging(root)
        sizes = {bound[stored]: row.stored_nbytes for stored, row in rows.items()}
        blocks = split(root, found, sizes)
        rule = rule if blocks == found else f"{rule}+split"
        bakes = self.bakes[name] = _Bakes(self, root, rows, set(blocks))
        routes = _Routes(self, rows)
        leg = self._leg(f"{name}.routes", leg)
        vars(root)["_cozy_weights"] = Declared(
            Weights(
                checkpoint.ck,
                name,
                release=self.release,
                keys=tuple(rows),
                bound={stored: path for stored, path in bound.items() if path != stored},
            ),
            blocks=blocks,
            fill=bakes if bakes.bakes else None,
            bind=routes,
            finals=routes,
            rule=rule,
        )
        # At RAM: pages reach the device through placement (passes, the plan, an explicit warm),
        # never at construction (v6 13633 filled the card with H3's transformer before its TE).
        model = self.memory.load(root, Level.RAM)
        model.construction = self.key
        if self.device.type == "cpu":
            self.widened[name] = tuple(sorted({r.dtype for r in rows.values()} & {"f16", "bf16"}))
            _float32(self.torch, root)
        self._leg(f"{name}.load", leg)
        return model

    def install_execution(self) -> None:
        """Runtime's pure cuts and block names on every registered component, after the
        construction's execution plan (its fused blocks and glue stand). Arbitrary package code
        is never replayed."""
        for name in self.models:
            execution.install(self.roots[name])

    def _leg(self, name: str, since: float) -> float:
        now = time.perf_counter()
        self.legs.append((name, round((now - since) * 1000, 1)))
        return now

    def _install_leaf(self, key: str) -> tuple[Leaf, object, tuple[str, ...]]:
        """Replace the linear op that owns `key` with its encoded leaf, on meta. Returns the
        leaf, the replaced module, and the roles the provider derives from stored bytes."""
        torch = self.torch
        row = self.plan[key]
        component, _, local = key.partition(".")
        owner_path, _, attribute = local.removesuffix(".weight").rpartition(".")
        root = self.roots.get(component)
        owner = root.get_submodule(owner_path) if root is not None and owner_path else root
        replaced = getattr(owner, attribute, None) if attribute else None
        weight = getattr(replaced, "weight", None)
        linear = weight is not None and len(row.shape) == 2 and tuple(weight.shape) == tuple(row.shape)
        conv = weight is not None and is_conv_declared(row.shape, weight.shape)
        if not local.endswith(".weight") or not (linear or conv):
            raise _refuse(
                "leaf_schema",
                f"{key}: the native route replaces a rank-2 linear op, or a conv whose filter is stored "
                "channels-last, named by its `.weight`; this destination has no such module",
                [key],
            )
        provider = self.selected[key].provider
        assert isinstance(provider, LeafProvider)
        parts = {
            part.role: torch.empty(
                part.shape, dtype=getattr(torch, TORCH_DTYPES[part.dtype]), device="meta"
            )
            for part in row.encoded.parts
        }
        leaf = provider.leaf(torch, parts, replaced, getattr(torch, TORCH_DTYPES[row.dtype]))
        for hooks in (
            "_forward_pre_hooks",
            "_forward_pre_hooks_with_kwargs",
            "_forward_hooks",
            "_forward_hooks_with_kwargs",
            "_forward_hooks_always_called",
        ):
            setattr(leaf, hooks, getattr(replaced, hooks))
        for name in leaf._non_persistent_buffers_set:
            held = leaf._buffers.get(name)
            if held is not None:
                leaf._buffers[name] = torch.empty_like(held, device=self.device)
        setattr(owner, attribute, leaf)
        return leaf, replaced, _derived(leaf, parts)


# ----------------------------------------------------------------- routes and LoRA bakes


class _Routes:
    """Bind stored parts as ordinary weights, decoded floats, or native leaf role buffers.

    Residency owns and caches the returned tensors with their block. Dropping that block
    releases its decoded storage too; active scopes and graph bindings keep their own owners.
    """

    encoded = True

    def __init__(self, backend: Backend, rows: Mapping[str, PlanRow]) -> None:
        self.torch = backend.torch
        self.rows = dict(rows)
        self.routes = {stored: backend._route(row.key) for stored, row in rows.items()}
        self.providers = {
            stored: backend.selected[row.key].provider for stored, row in rows.items()
        }
        self.leaves = {
            stored: backend.leaves[row.key]
            for stored, row in rows.items()
            if row.key in backend.leaves
        }
        self._layouts = {key: self._layout(key) for key in self.rows}
        # A digest: every binding reads it, and its text is 557 KB on Qwen's LoRA (cr-245).
        self._identity = hashlib.sha256(
            repr(
                tuple(
                    (
                        key,
                        implementation_digest(self.providers[key]),
                        self.providers[key].params,
                        None if layout is None else tuple(layout.items()),
                    )
                    for key, layout in sorted(self._layouts.items())
                )
            ).encode()
        ).hexdigest()

    @property
    def identity(self) -> str:
        return self._identity

    def layout(self, key: str) -> Mapping[str, TensorLayout] | None:
        return self._layouts[key]

    def _layout(self, key: str) -> Mapping[str, TensorLayout] | None:
        row = self.rows[key]
        name = row.key.partition(".")[2]
        route = self.routes[key]
        if route in ("verbatim", "decoded_float"):
            return MappingProxyType(
                {
                    name: TensorLayout(
                        TENSORFS_NAMES[row.dtype],
                        row.shape,
                        source="value" if route == "verbatim" else None,
                    )
                }
            )
        leaf, _, derived = self.leaves[key]
        targets = {}
        for part in row.encoded.parts:
            role = part.role
            if role not in leaf._cozy_roles:
                continue
            buffer = leaf.BUFFERS.get(role, role)
            value = leaf._buffers[buffer]
            if value is None:
                continue
            targets[f"{name.removesuffix('.weight')}.{buffer}"] = TensorLayout(
                TENSORFS_NAMES[canonical_dtype(value.dtype)],
                tuple(value.shape),
                tuple(value.stride()),
                role if role not in derived else None,
            )
        try:
            for target in targets.values():
                target.elements()
        except ResidencyError:
            return None  # e.g. a broadcast/overlapping view needs an explicit native recipe.
        return MappingProxyType(targets)

    def write(
        self, key: str, parts: Mapping[str, Tensor], destinations: Mapping[str, Tensor]
    ) -> None:
        """Cold final-byte fill. Warm residency never invokes provider code here.

        This Python writer is not an asynchronous/native-prefetch descriptor. A native
        handoff must name an implemented TensorFS read/decode operation explicitly.
        """
        route = self.routes[key]
        if route == "decoded_float":
            (destination,) = destinations.values()
            self.providers[key].decode(self.torch, parts, destination)
        elif route == "verbatim":
            for destination in destinations.values():
                destination.copy_(parts["value"])
        else:
            produced = self(key, parts)
            for name, destination in destinations.items():
                destination.copy_(produced[name])

    def __call__(self, key: str, parts: Mapping[str, Tensor]) -> Mapping[str, Tensor]:
        torch, row = self.torch, self.rows[key]
        name = row.key.partition(".")[2]
        route = self.routes[key]
        if route == "verbatim":
            return {name: parts["value"]}
        if route == "decoded_float":
            dtype = getattr(torch, TORCH_DTYPES[row.dtype])
            device = next(iter(parts.values())).device
            out = torch.empty(row.shape, dtype=dtype, device=device)
            self.providers[key].decode(torch, parts, out)
            return {name: out}
        leaf, replaced, derived = self.leaves[key]
        provider = cast(LeafProvider, self.providers[key])
        made = _bound(
            leaf, derived, parts, lambda: provider.leaf(torch, parts, replaced, leaf.out_dtype)
        )
        return {f"{name.removesuffix('.weight')}.{buffer}": t for buffer, t in made.items()}


class _PlainDtype:
    """An immutable cast of ordinary stored values into managed final buffers."""

    encoded = False

    def __init__(self, base: _Routes, dtype: str) -> None:
        if any(route != "verbatim" for route in base.routes.values()):
            raise StaleBinding("prepared dtype overrides require plain stored weights")
        self.base = base
        layouts: dict[str, Mapping[str, TensorLayout]] = {}
        for key in base.rows:
            original = base.layout(key)
            if original is None or any(value.source != "value" for value in original.values()):
                raise StaleBinding("prepared dtype overrides require ordinary value layouts")
            if any(
                value.dtype.startswith("F") and value.dtype not in {"F16", "F32"}
                for value in original.values()
            ):
                raise StaleBinding("prepared dtype overrides support F16, BF16 and F32 sources")
            layouts[key] = MappingProxyType(
                {
                    name: TensorLayout(
                        dtype if value.dtype in {"F16", "BF16", "F32"} else value.dtype,
                        value.shape,
                        value.strides,
                        value.source,
                    )
                    for name, value in original.items()
                }
            )
        self.layouts = MappingProxyType(layouts)
        unchanged = all(dict(row) == dict(base.layout(key) or {}) for key, row in layouts.items())
        self.identity = base.identity if unchanged else repr((base.identity, "plain-cast/1", dtype))

    def layout(self, key: str) -> Mapping[str, TensorLayout]:
        return self.layouts[key]

    def write(
        self, key: str, parts: Mapping[str, Tensor], destinations: Mapping[str, Tensor]
    ) -> None:
        # The original source remains in its stored dtype. copy_ casts directly into the
        # final region; no unowned full-weight temporary or rounded-source round trip.
        self.base.write(key, parts, destinations)
        torch, source = self.base.torch, parts["value"]
        for destination in destinations.values():
            if (
                destination.dtype == torch.float16
                and source.dtype != torch.float16
                and _overflows(torch, source, destination)
            ):
                raise StaleBinding(
                    f"{key}: a stored {source.dtype} value overflows float16 (beyond ±65504), so "
                    "this component cannot be held in float16"
                )


def _overflows(torch: ModuleType, source: Tensor, narrowed: Tensor) -> bool:
    """TensorFS import narrowing's rule: a finite stored value that rounds to ±inf in float16.
    One reduction over the narrowed copy; the exact check runs only when it holds an inf or NaN."""
    if narrowed.numel() == 0:
        return False
    low, high = torch.aminmax(narrowed)
    if bool(torch.isfinite(low) & torch.isfinite(high)):
        return False
    return bool((torch.isinf(narrowed) & torch.isfinite(source)).any())


def _float32(torch: ModuleType, root: Module) -> None:
    """A CPU computes 16-bit floats some two hundred times slower than float32 (torch's own CPU
    kernels: a 1024² matmul takes 2.0 s in bf16 and 9.5 ms in f32 on AVX2), so a CPU executor's
    module is float32: its placeholders convert, and each bound weight is converted while its
    block runs (varena's `module.to(dtype)`); the stored bytes stay as they are. Swapped, so a
    weight read outside its block's forward reads converted too. A package that casts its inputs
    to the 16-bit dtype it built in runs unchanged: each module owning float tensors widens its
    16-bit float inputs."""
    future = torch.__future__
    swapping = future.get_swap_module_params_on_conversion()
    future.set_swap_module_params_on_conversion(True)
    try:
        root.float()
    finally:
        future.set_swap_module_params_on_conversion(swapping)
    narrow = (torch.float16, torch.bfloat16)

    def widen(
        _: Module, args: tuple[object, ...], kwargs: dict[str, object]
    ) -> tuple[tuple[object, ...], dict[str, object]]:
        def up(value: object) -> object:
            if isinstance(value, torch.Tensor) and value.dtype in narrow:
                return value.float()
            return value

        widened: tuple[tuple[object, ...], dict[str, object]] = torch.utils._pytree.tree_map(
            up, (args, kwargs)
        )
        return widened

    for sub in root.modules():
        owned = (*sub._parameters.values(), *sub._buffers.values())
        if any(t is not None and t.is_floating_point() for t in owned):
            sub.register_forward_pre_hook(widen, with_kwargs=True)


def _derived(leaf: Leaf, parts: Mapping[str, Tensor]) -> tuple[str, ...]:
    """The stored roles `leaf` keeps as other bytes than the stored ones (cast, swizzled): a bind
    makes them again from the stored bytes. A role it keeps as a view of its stored bytes, in the
    stored dtype and shape, is stored (nvfp4's `view(uint8)` of its U8 payload was a second copy of
    every payload, 8 GiB on Qwen3.6-27B: cr-319). A stored role it does not read is neither."""
    kept = leaf.roles()
    derived = (role for role in kept if role in parts and not _same(kept[role], parts[role]))
    return tuple(sorted(derived))


def _same(kept: Tensor, stored: Tensor) -> bool:
    """`kept` is `stored`'s bytes as they are: one storage and offset, dtype, shape and strides."""
    return kept is stored or bool(
        kept.dtype == stored.dtype
        and kept.shape == stored.shape
        and kept.stride() == stored.stride()
        and kept.storage_offset() == stored.storage_offset()
        and kept.untyped_storage()._cdata == stored.untyped_storage()._cdata
    )


def _bound(
    leaf: Leaf, derived: Sequence[str], parts: Mapping[str, Tensor], fresh: Callable[[], Leaf]
) -> dict[str, Tensor]:
    """`leaf`'s role buffers, by buffer name, from one bind's stored `parts`: the roles it keeps
    as stored, and the `derived` ones from a fresh leaf of the same provider."""
    buffers = leaf.BUFFERS
    made = {
        buffers.get(r, r): t for r, t in parts.items() if r in leaf._cozy_roles and r not in derived
    }
    if derived:
        built = fresh()
        # cast: a derived role's buffer is one the fresh leaf made
        made.update({buffers.get(r, r): cast("Tensor", built._buffers[buffers.get(r, r)]) for r in derived})
    return made


@runtime_checkable
class LoRASource(Protocol):
    """A model's forward hook on a linear that adds a LoRA update the model owns (H3's turbo
    overlay). Its `lora_factors()` (identity, down, up, scale; None when it adds nothing now)
    are baked into the linear's bytes, and `_cozy_baked` is set while they hold it. The identity
    names the factors' content the same in every process (the package's declared source and the
    site), so pages baked with them are kept and found again."""

    _cozy_baked: bool

    def lora_factors(self) -> tuple[str, Tensor, Tensor, float] | None: ...


class Factors(Protocol):
    """One linear's factors in an overlay's own model (`cozy_runtime.accel.lora.Factors`)."""

    def factors(self) -> tuple[Tensor, Tensor, float]: ...


#: A merge ahead's arming (`Backend.merge_ahead`, cl-1318), on its own thread only: each overlay
#: hook's factors as the forward that arms them would serve them. Every other hook adds nothing
#: there, whatever another thread armed.
_AHEAD: ContextVar[Mapping[LoRASource, Factors] | None] = ContextVar(
    "cozy_lora_ahead", default=None
)


class KronLayer(Protocol):
    """A LoKr'd linear (`lora_composition._Kron`): each adapter's scale and rows of the product."""

    terms: Mapping[str, tuple[float, tuple[tuple[int, int], ...]]]
    _cozy_baked: bool


#: A LoKr factor's stored names: the whole matrix, or its `_a`, `_b` pair.
Factor = tuple[str] | tuple[str, str]


class LoRALayer(Protocol):
    active_adapters: Sequence[str]
    scaling: Mapping[str, float]
    lora_A: Mapping[str, Linear]
    lora_B: Mapping[str, Linear]
    _cozy_baked: bool


@dataclass(slots=True)
class _Bake:
    """One LoRA'd linear: its stored base weight, its PEFT layer with each adapter's factors
    (stored keys and scale), and the model's own hooks."""

    weight: str
    #: the stored weight's encoding: what the bake writes into
    encoding: str = ""
    layer: LoRALayer | None = None
    factors: list[tuple[str, str, float]] = field(default_factory=list)
    #: each DoRA pair's magnitude and (s, t), by its place in `factors` (`lora_bake.dora`)
    dora: dict[int, tuple[str, float, float]] = field(default_factory=dict)
    hooks: list[LoRASource] = field(default_factory=list)
    #: A LoKr'd linear and each adapter's (W1, W2, scale, rows): a dense delta (`lora_bake.Kron`)
    kron: KronLayer | None = None
    krons: list[tuple[Factor, Factor, float, tuple[tuple[int, int], ...]]] = field(
        default_factory=list
    )
    #: An svdq.nvfp4 leaf: its LoRAs join its low-rank branch as more ranks when it runs
    #: (`SvdqLinear.adopt`), never its bytes, so no page refills for them.
    leaf: _Adopting | None = None


class _Bakes:
    """A component's LoRA'd linears, baked into their weights' bytes as the pages arrive
    (`Declared.fill`), so a resident page carries its delta and an evicted one bakes again on
    its refault. `identity` and a block's `overlay` name what a bake writes the same in every
    process, and each weight's stochastic rounding is seeded from them: a re-bake is the kept
    page's bytes."""

    def __init__(
        self, backend: Backend, root: Module, rows: Mapping[str, PlanRow], blocks: set[str]
    ) -> None:
        self.torch, self.owner, self.reading = backend.torch, backend._owner, backend._reading
        device = backend.device
        self.gpu = (device.index or 0) if device.type == "cuda" else None
        self.bakes: dict[str, _Bake] = {}
        #: Each attempt chooses once; a kernel landing at a later step cannot change its fill.
        #: Concurrent attempts keep their own choice. Idle capture uses the last served one.
        self._choice: ContextVar[tuple[lora_bake.Strategy, lora_bake.How | None] | None] = (
            ContextVar("cozy_lora_fill", default=None)
        )
        self._last: tuple[lora_bake.Strategy, lora_bake.How | None] = ("per_step", None)
        self.baked = 0
        #: host time binding factors another model holds (`Filling.factors_ns`)
        self.factors_ns = 0
        #: block -> the package hooks its fill bakes (`overlay`)
        self._hooked: dict[str, tuple[LoRASource, ...]] = {}
        #: each baked hook's linear, by its path under the root (`ahead`)
        self.hooked_at: dict[LoRASource, str] = {}
        self.memory, self.key, self.root = backend.memory, backend.key, root
        names = {row.key.partition(".")[2]: stored for stored, row in rows.items()}
        for local, stored in names.items():
            encoded = rows[stored].encoded
            site = local.removesuffix(".weight")
            roles = {p.role: p.dtype for p in encoded.parts}
            try:
                module = root.get_submodule(site)
            except AttributeError:  # a tensor named `.weight` on no module of its own
                module = None
            leaf = cast("_Adopting | None", module if hasattr(module, "adopt") else None)  # cast: svdq's
            if site == local or not (
                leaf is not None or lora_bake.bakeable(encoded.scheme, dict(encoded.params), roles)
            ):
                continue
            bake = _Bake(stored, repr((encoded.scheme, encoded.params)), leaf=leaf)
            hooks: list[object] = list(module._forward_hooks.values()) if module is not None else []
            if _unit(site, blocks):  # a block holds it: a lookup per prefix, not a scan of them
                bake.hooks = [hook for hook in hooks if isinstance(hook, LoRASource)]
                self.hooked_at.update((hook, site) for hook in bake.hooks)
            target = site.removesuffix(".base_layer")
            kron = cast("KronLayer | None", root.get_submodule(target) if target != site else None)
            if kron is not None and getattr(type(kron), "_cozy_kron", False):
                # An svdq leaf adds its LoRAs as more ranks: a LoKr's dense delta stays per step.
                if leaf is None and (krons := _krons(names, target, kron)) is not None:
                    bake.kron, bake.krons = kron, krons
            elif target != site:
                layer = cast(LoRALayer, root.get_submodule(target))
                dora = getattr(layer, "_cozy_dora", {})
                for adapter in getattr(layer, "active_adapters", ()):
                    a = names.get(f"{target}.lora_A.{adapter}.weight")
                    b = names.get(f"{target}.lora_B.{adapter}.weight")
                    m = names.get(f"{target}.lora_magnitude_vector.{adapter}.weight")
                    if a is None or b is None or (adapter in dora and m is None):
                        break
                    if adapter in dora:
                        bake.dora[len(bake.factors)] = (cast(str, m), *dora[adapter])
                    bake.factors.append((a, b, float(layer.scaling[adapter])))
                else:
                    if bake.factors:
                        bake.layer = layer
                if bake.dora and (leaf is not None or bake.layer is None):
                    raise CapabilityError(
                        f"{target}: a DoRA on a weight stored {encoded.scheme} that serves through "
                        "its own low-rank branch",
                        code="adapter_dora_target",
                    )
            if bake.layer is not None or bake.hooks or bake.kron is not None:
                self.bakes[stored] = bake
        held = {b.weight for b in self.bakes.values() if b.dora}
        for path, module in root.named_modules():
            if getattr(module, "_cozy_dora", None) and not any(
                rows[w].key.partition(".")[2].startswith(path + ".") for w in held
            ):
                raise CapabilityError(
                    f"{path}: a DoRA applies to a weight stored plain, fp8.rowwise, int8.convrot "
                    "or nvfp4, and this one is stored otherwise",
                    code="adapter_dora_target",
                )
        #: a fill identity names `lora_bake.DORA` when a DoRA's rows fill by its rule
        self.dora = bool(held)
        if self.bakes:
            self.choose("bake")  # A lazily constructed model's first attempt uses the default.

    def choose(self, strategy: lora_bake.Strategy, *, how: lora_bake.How | None = None) -> None:
        """Choose the attempt's serving recipe once, before its first component scope."""
        if not self.bakes:
            return
        gpu = self.gpu if strategy == "bake" else None
        # Rank-local compilation can finish at different times, and the cards may differ.
        # A group uses the reference implementation on every rank until a common fused
        # readiness contract exists. This choice is fixed before any scope binds its weights.
        group = (
            self.torch.distributed.is_initialized() and self.torch.distributed.get_world_size() > 1
        )
        chosen: lora_bake.How | None = (
            how
            if how is not None
            else ("eager" if gpu is None or group else lora_bake.serving(self.torch, gpu))
        )
        self._choice.set((strategy if chosen is not None else "per_step", chosen))

    @property
    def serving(self) -> lora_bake.Strategy:
        return (self._choice.get() or self._last)[0]

    @property
    def how(self) -> lora_bake.How | None:
        return (self._choice.get() or self._last)[1]

    @property
    def identity(self) -> str | None:
        """What every page's bake shares, the same in every process (`Filling.identity`): the
        strategy and recipe (`lora_bake.recipe`), torch and the GPU's architecture, and each
        baked weight's stored name and encoding with its stored factor pairs and scales. What a
        package hook arms is each page's own (`overlay`). The attempt's serving recipe is fixed
        by `choose`: a kernel becoming ready affects the next attempt, never a refault halfway
        through this one."""
        self._last = self._choice.get() or self._last
        baked = self.serving == "bake"
        for bake in self.bakes.values():  # each LoRA'd linear told whether its bytes carry it
            if bake.layer is not None:
                bake.layer._cozy_baked = baked
            if bake.kron is not None:
                bake.kron._cozy_baked = baked
            for hook in bake.hooks:
                hook._cozy_baked = baked
            if bake.leaf is not None:
                bake.leaf.adopt(functools.partial(_deltas, bake) if baked else None)
        return self._described(armed=False)

    def overlay(self, block: str, keys: Collection[str]) -> Hashable:
        """What a fill of `block` (its stored `keys`) bakes beyond `identity` now: each of its
        hooks' armed factors, named as `identity` names a delta (None where none is armed).
        Residency serves a page only to a use that wants the overlay it was filled with, so a
        block filled outside a LoRA'd forward never stands in for one, nor the reverse."""
        if self.serving != "bake":
            return ()
        hooks = self._hooked.get(block)
        if hooks is None:
            hooks = self._hooked[block] = tuple(
                hook
                for stored, bake in sorted(self.bakes.items())
                if stored in keys and bake.leaf is None
                for hook in bake.hooks
            )
        return tuple(self._delta(hook) for hook in hooks)

    def _delta(self, hook: LoRASource) -> object:
        """One hook's armed delta by its content: its factors' checkpoint and component (not the
        package that loaded them: a published package and its source installed locally bake the
        same bytes), path, dtypes and scale. Factors no loaded model holds have no name: a fresh
        object, equal to no other."""
        got = self._factors(hook)
        if got is None:
            return None
        named = self.owner(got[0])
        if named is None:
            return object()
        model, path = named
        return (model.content, path, str(got[1].dtype), str(got[2].dtype), repr(float(got[3])))

    @staticmethod
    def _factors(hook: LoRASource) -> tuple[object, Tensor, Tensor, float] | None:
        """`hook.lora_factors()`, or under a merge ahead the factors its arming gives (`_AHEAD`)."""
        ahead = _AHEAD.get()
        if ahead is None:
            return hook.lora_factors()
        factors = ahead.get(hook)
        return None if factors is None else (factors, *factors.factors())

    def ahead(self) -> dict[LoRASource, Factors]:
        """What this component's overlay hooks would serve in the forward that arms them, read off
        the loaded models (cl-1318), so their merge needs no request: the factors of the one other
        model of this construction whose factor modules (`lora.Factors`) each sit at a path of this
        root, one of them at a baked hook's, armed on the root's first set of overlay sites
        (`lora.Sites`: a component that takes several arms its own overlay on the first, as
        Qwen-Image's Turbo `sites` before its `adapters`). Empty where no model, or more than one,
        fits (H3's two trunks' overlays beside both DiTs): its merge then waits for the forward
        that arms it. A page is served only to a use wanting the overlay it was made under
        (`overlay`), so a reading this got wrong costs its merge, never an output."""
        first = next((bake.hooks[0] for bake in self.bakes.values() if bake.hooks), None)
        if first is None:
            return {}
        sites = getattr(first, "sites", first)
        hooked = {
            hook: path
            for hook, path in self.hooked_at.items()
            if getattr(hook, "sites", hook) is sites
        }
        paths = set(hooked.values())
        modules = {path for path, _ in self.root.named_modules()}
        found: list[dict[str, Factors]] = []
        for model in list(self.memory.models.values()):
            if model.construction != self.key or model.closed or model.module is self.root:
                continue
            factors = {
                path: cast(Factors, sub)
                for path, sub in model.module.named_modules()
                if path and callable(getattr(sub, "factors", None))
            }
            if factors and factors.keys() <= modules and factors.keys() & paths:
                found.append(factors)
        if len(found) != 1:
            return {}
        return {hook: found[0][path] for hook, path in hooked.items() if path in found[0]}

    def merges(self) -> bool:
        """Whether a fill of this component bakes without its forward: a LoRA it declared."""
        return any(b.layer is not None or b.kron is not None for b in self.bakes.values())

    def _described(self, *, armed: bool) -> str | None:
        """`identity`, or with `armed` each hook's armed delta too: what seeds a bake's rounding."""
        torch = self.torch
        if self.serving != "bake":
            return repr((self.serving, lora_bake.DORA) if self.dora else (self.serving,))
        held: list[object] = [lora_bake.recipe(self.how == "fused"), torch.__version__]
        if self.dora:
            held.append(lora_bake.DORA)
        held.append(torch.cuda.get_device_capability(self.gpu) if self.gpu is not None else "cpu")
        for stored, bake in sorted(self.bakes.items()):
            if bake.leaf is not None:
                continue
            deltas: list[object] = [
                (a, b, repr(scale), *map(repr, bake.dora.get(i, ())))
                for i, (a, b, scale) in enumerate(bake.factors)
            ]
            deltas += [(w1, w2, repr(scale), rows) for w1, w2, scale, rows in bake.krons]
            for hook in bake.hooks if armed else ():
                delta = self._delta(hook)
                if delta is None:
                    continue
                if not isinstance(delta, tuple):
                    return None
                deltas.append(delta)
            held.append((stored, bake.encoding, deltas))
        return repr(held)

    def _dora(
        self, bake: _Bake, weight: Mapping[str, Tensor], parts: Mapping[str, Mapping[str, Tensor]]
    ) -> tuple[Tensor, dict[int, Tensor]]:
        """`bake`'s DoRA terms from the stored bytes: its row gain and each DoRA pair's B scale."""
        value = {name: roles["value"] for name, roles in parts.items() if "value" in roles}
        terms = [
            (value[bake.factors[i][0]], value[bake.factors[i][1]], value[m], s, t)
            for i, (m, s, t) in bake.dora.items()
        ]
        gain, scales = lora_bake.dora(self.torch, weight, terms)
        return gain, dict(zip(bake.dora, scales, strict=True))

    def _per_step(self, parts: Mapping[str, Mapping[str, Tensor]]) -> bool:
        """A per-step fill of a DoRA's rows: each weight's rows times its gain and each DoRA pair's
        B times its scale, in the page, so its forward adds `B' @ A` at scale 1."""
        changed = False
        for stored, bake in self.bakes.items():
            weight = parts.get(stored)
            if not bake.dora or weight is None or not all(n in parts for n in self._held(bake)):
                continue
            gain, scales = self._dora(bake, weight, parts)
            lora_bake.gain_rows(self.torch, dict(weight), gain)
            for i, c in scales.items():
                up = parts[bake.factors[i][1]]["value"]
                up.copy_(up.float().mul_(c[:, None]))
            changed = True
        return changed

    @staticmethod
    def _held(bake: _Bake) -> list[str]:
        """The stored factor tensors (and magnitudes) a bake of `bake` reads."""
        factors = [n for a, b, _ in bake.factors for n in (a, b)]
        krons = [n for w1, w2, _, _ in bake.krons for n in (*w1, *w2)]
        return factors + krons + [m for m, _, _ in bake.dora.values()]

    def __call__(self, block: object, parts: Mapping[str, Mapping[str, Tensor]]) -> bool:
        """Bake `block`'s LoRA'd weights in place; whether any was baked."""
        if self.serving != "bake":
            return self._per_step(parts)
        baked = self.baked
        identity = self._described(armed=True)
        for stored, bake in self.bakes.items():
            weight = parts.get(stored)
            if bake.leaf is not None or weight is None:
                continue
            if any(n not in parts for n in self._held(bake)):
                continue
            downs = [parts[a]["value"] for a, _, _ in bake.factors]
            ups = [parts[b]["value"] * scale for _, b, scale in bake.factors]
            gain = None
            if bake.dora:
                gain, scales = self._dora(bake, weight, parts)
                for i, c in scales.items():
                    ups[i] = parts[bake.factors[i][1]]["value"].float() * c[:, None]
            torch, named, got = self.torch, None, None
            # A hook's factors are another model's tensors, read here outside its forward: each
            # bound as its own piece only while copied (a few MB each, not the source whole),
            # then asked for again, as the bound tensors.
            with ExitStack() as reading:
                for hook in bake.hooks:
                    named = self._factors(hook)
                    if named is None:
                        continue
                    bound = time.perf_counter_ns()
                    reading.enter_context(self.reading(named[0]))
                    self.factors_ns += time.perf_counter_ns() - bound
                    got = self._factors(hook)
                    assert got is not None
                    downs.append(got[1])
                    ups.append(got[2] * got[3])
                terms = [_kron(torch, parts, *k) for k in bake.krons]
                more = lora_bake.dense(terms)
                delta = bool(downs or terms)
                if downs:
                    kind = downs[0].dtype
                    down = torch.cat([d.to(kind) for d in downs])
                    up = torch.cat([u.to(kind) for u in ups], dim=1)
                elif terms:  # a LoKr alone: rank-0 factors beside its dense rows
                    first = terms[0]
                    inner = first.w1.shape[1] * first.w2.shape[1]
                    down = torch.zeros(0, inner, device=first.w1.device)
                    up = torch.zeros(first.index.numel(), 0, device=first.w1.device)
                del named, got, downs, ups, terms  # no view of a source outlives its piece's bind
            if not delta:
                continue
            lora_bake.bake(
                torch,
                dict(weight),
                down,  # type: ignore[possibly-undefined]  # set where `delta` is, and it is
                up,  # type: ignore[possibly-undefined]
                seed=zlib.crc32(f"{identity}\0{stored}".encode()),
                how=self.how,
                gain=gain,
                more=more,
            )
            self.baked += 1
        return self.baked > baked


def _krons(
    names: Mapping[str, str], target: str, layer: KronLayer
) -> list[tuple[Factor, Factor, float, tuple[tuple[int, int], ...]]] | None:
    """A LoKr'd linear's stored factors by adapter, as `_Bake.krons`; None where one is missing."""
    out: list[tuple[Factor, Factor, float, tuple[tuple[int, int], ...]]] = []
    for adapter, (scale, rows) in layer.terms.items():
        factors: list[Factor] = []
        for w in ("w1", "w2"):
            whole = names.get(f"{target}.lokr_{w}.{adapter}.weight")
            a = names.get(f"{target}.lokr_{w}_a.{adapter}.weight")
            b = names.get(f"{target}.lokr_{w}_b.{adapter}.weight")
            if whole is not None:
                factors.append((whole,))
            elif a is not None and b is not None:
                factors.append((a, b))
            else:
                return None
        out.append((factors[0], factors[1], scale, rows))
    return out


def _kron(
    torch: ModuleType,
    parts: Mapping[str, Mapping[str, Tensor]],
    w1: Factor,
    w2: Factor,
    scale: float,
    rows: tuple[tuple[int, int], ...],
) -> lora_bake.Kron:
    """One LoKr adapter's dense delta from its stored factors (a pair multiplied in f32)."""

    def factor(names: Factor) -> Tensor:
        held = [parts[n]["value"] for n in names]
        return held[0] if len(held) == 1 else held[0].float() @ held[1].float()

    first, second = factor(w1), factor(w2)
    every = ((0, first.shape[0] * second.shape[0]),)
    index = torch.cat([torch.arange(a, b, device=first.device) for a, b in rows or every])
    return lora_bake.Kron(first, second, scale, index)


def _deltas(bake: _Bake) -> list[tuple[object, Tensor, Tensor, float]]:
    """An svdq leaf's LoRAs as it runs: each `(identity, down, up, scale)`, the bound factors of
    its PEFT layer's active adapters, then its model's hooks'."""
    out: list[tuple[object, Tensor, Tensor, float]] = []
    layer = bake.layer
    if layer is not None:
        for adapter in layer.active_adapters:
            down, up = layer.lora_A[adapter], layer.lora_B[adapter]
            out.append((down, down.weight, up.weight, float(layer.scaling[adapter])))
    for hook in bake.hooks:
        got = hook.lora_factors()
        if got is not None:
            out.append((got[0], got[1], got[2], float(got[3])))
    return out


# ------------------------------------------------------------------------- the placement


class Placement:
    """A placed component's Runtime-owned residency, graph/cache lifetime, and LoRA choice."""

    def __init__(self, memory: Memory, backend: Backend) -> None:
        self.memory = memory
        self.torch = backend.torch
        self.models = dict(backend.models)
        self.bakes = dict(backend.bakes)
        # Retain the requested mode even for a component hosted entirely on a follower.
        self._lora_mode: ContextVar[lora_bake.Strategy] = ContextVar(
            "cozy_lora_mode", default="bake"
        )
        self.notes: dict[str, str] = {}
        self.attempts = 0
        #: the request's plan (`ctx.plan`): the components each step runs together
        self.steps: list[frozenset[str]] = []
        #: components whose blocks are held bound, with the stream their binds queued on, and
        #: those this step found no free room to hold
        self.holds: dict[str, tuple[Hold, torch.cuda.Stream | None]] = {}
        self.unheld: set[str] = set()
        for name, model in self.models.items():
            PLACED[model.module] = (self, name)
            # A cached graph owns its exact weight tensors. Residency may ask this owner
            # to retire it only when the model is idle and a later scope actually needs room.
            model.retire_graphs = functools.partial(self._retire_graphs, name)

    def _retire_graphs(self, component: str) -> None:
        root = self.models[component].module
        for _, release in graphs.DECODERS:
            release(root)
        graphs.retire(self.torch, root)

    def open_attempt(self) -> None:
        self.attempts += 1
        self.notes.clear()
        self.steps = []
        self.release()
        self.unheld.clear()  # A previous request's failed whole-model hold is not a future limit.
        self._lora_mode.set("bake")
        for bakes in self.bakes.values():
            bakes.choose("bake")  # Followers open here; the invoke may then select per_step.
        for model in self.models.values():
            graphs.mark(model.module)

    def plan(self, steps: Sequence[str | Collection[str]], request: Request | None = None) -> None:
        self.steps = [frozenset([step] if isinstance(step, str) else step) for step in steps]
        if request is not None:
            request.resolve(self.models)

    @contextmanager
    def using(self, method: str, components: tuple[str, ...]) -> Iterator[None]:
        """A local scope (`_ComponentScope`): one residency pass per component for the call, its
        forwards nested in it, and its blocks held bound from free bytes while its plan step
        lasts. A hold never outlives the step: a later step's activations cannot evict pinned
        pages (S3). A component with no free room binds per block."""
        entering = {name for name in components if name in self.models}
        self.release(keep=entering.union(*(s for s in self.steps if s & entering)))
        # Graphs of another fill go before this one binds.
        graphs.retire_stale(self.torch, *(self.models[name].module for name in sorted(entering)))
        stream = self.torch.cuda.current_stream() if self.memory.cuda else None
        for name in sorted(entering - self.holds.keys() - self.unheld):
            shed = functools.partial(self._shed, name)
            hold = self.models[name].hold(shed, free_only=True)
            if hold is None:
                self.unheld.add(name)
            else:
                self.holds[name] = (hold, stream)
        with ExitStack() as passes:
            for name in sorted(entering):
                passes.enter_context(self.models[name].passing(method))
            yield

    def release(self, keep: Collection[str] = ()) -> None:
        """The holds of components outside `keep`: all of them at the request's end."""
        for name in [name for name in self.holds if name not in keep]:
            self.holds.pop(name)[0].release()
            self.unheld.clear()  # room came back

    def _shed(self, component: str) -> None:
        self.holds.pop(component, None)

    def graph_held(self, component: str) -> torch.cuda.Stream | None:
        """The stream `component`'s held blocks bound on, or None when they are not held."""
        held = self.holds.get(component)
        return None if held is None else held[1]

    def serve_lora(self, strategy: lora_bake.Strategy) -> None:
        """Fix the request's LoRA serving (`lora_mode`) and implementation before its scopes."""
        self._lora_mode.set(strategy)
        for bakes in self.bakes.values():
            bakes.choose(strategy)
        if (
            strategy == "bake"
            and self.torch.distributed.is_initialized()
            and self.torch.distributed.get_world_size() > 1
        ):
            self.note("lora.bake", "eager reference on every executor rank")

    def lora_choices(self, components: tuple[str, ...]) -> dict[str, LoRAServing]:
        """The choice in this attempt's context, including entirely remote components."""
        return {
            name: (bakes._choice.get() or bakes._last)
            if (bakes := self.bakes.get(name)) is not None and bakes.bakes
            else ("bake", "eager")
            if bakes is not None
            else (self._lora_mode.get(), "eager")
            for name in components
        }

    @contextmanager
    def mirrored_lora(self, choices: Mapping[str, LoRAServing]) -> Iterator[None]:
        """A follower uses the transmitted recipe, never its own kernel-readiness timing."""
        with ExitStack() as stack:
            for name, choice in choices.items():
                if choice[1] == "fused":
                    raise ValueError("a mirrored LoRA scope requires the common eager recipe")
                if (bakes := self.bakes.get(name)) is not None:
                    token = bakes._choice.set(choice)
                    stack.callback(bakes._choice.reset, token)
            yield

    def retain(self, component: str, paths: tuple[str, ...]) -> Binding:
        """The region's address ownership, independent of its physical replay lease."""
        return self.models[component].retain(paths)

    def keep(self, component: str, since_ns: int, reserve: int) -> tuple[Binding, int, int] | None:
        return self.models[component].keep(since_ns, reserve)

    def gathering(self, component: str) -> AbstractContextManager[None]:
        return self.models[component].gathering()

    def represent(
        self, component: str, dtype: torch.dtype, *, resident_only: bool = False
    ) -> Callable[[], None]:
        """Preflight every requested cast before capture applies any representation change. A CPU
        executor serves every component in float32 (`_float32`), so a hold there changes nothing."""
        if dtype not in (self.torch.float16, self.torch.bfloat16, self.torch.float32):
            raise StaleBinding("prepared weight dtype must be float16, bfloat16 or float32")
        if self.memory.device.type == "cpu":
            return lambda: None
        model = self.models[component]
        base = model.declared_finals
        if not isinstance(base, _Routes):
            raise StaleBinding("prepared dtype overrides require the ordinary weight routes")
        layout = _PlainDtype(base, TENSORFS_NAMES[canonical_dtype(dtype)])
        return self.memory._configure_binding(model, layout, resident_only=resident_only)

    def graph_accounted(self) -> bool:
        return bool(self.memory.cuda)

    def graph_domain(self, component: str) -> graphs.domain.Domain:
        return graphs.capture_device(self.torch, self.memory)

    def region(
        self,
        owner: str,
        kind: str,
        sets: Module | Sequence[Module],
        *,
        release: Callable[[], None] | None = None,
        shrink: Callable[[], bool] | None = None,
    ) -> Region:
        """An explicitly owned cache. Its owner releases entries at safe scope boundaries."""
        return self.memory.region(owner, release=release, shrink=shrink)

    def graph_pool(self, component: str) -> graphs.domain.Pool:
        """Stock Torch owns the graph pool; the recording retains its binding and tensors."""
        return graphs.domain.Pool(self.torch.cuda.graph_pool_handle())

    def graph_pass(self, component: str, entry: str) -> AbstractContextManager[Model]:
        return self.models[component].passing(entry, executing=True)

    def graph_idle(self) -> AbstractContextManager[object]:
        """An idle capture's request: it fills free bytes only and never evicts."""
        return self.memory.request(graphs.IDLE_REQUEST, idle=True)

    def graph_resident(self, binding: Binding) -> bool:
        """Every page `binding` covers is on the device now (an idle capture never fills one)."""
        return binding.resident()

    def graph_weights(self) -> dict[str, tuple[Module, int]]:
        return {
            name: (model.module, sum(block.allocation_bytes for block in model.groups()))
            for name, model in self.models.items()
        }

    def note(self, key: str, value: str) -> None:
        self.notes[key] = value

    def document(self) -> dict[str, dict[str, object]]:
        """Aggregate at the request boundary; replay updates only constant-size counters."""
        return {
            "notes": dict(self.notes),
            "graphs": {name: graphs.describe(model.module) for name, model in self.models.items()},
        }

    def baked(self) -> int:
        return sum(bakes.baked for bakes in self.bakes.values())


def _derived_values(
    root: Module, component: str, unstored: Collection[str]
) -> dict[tuple[Module, str], Tensor]:
    """Buffers with their constructed values: non-persistent ones, which no checkpoint supplies,
    and the persistent ones this checkpoint does not store (`unstored`, full keys). One built
    on meta has no value, and a read of it refuses: each is named in a warning now."""
    held: dict[tuple[Module, str], Tensor] = {}
    unvalued: list[str] = []
    for path, sub in root.named_modules(remove_duplicate=False):
        for local, value in sub._buffers.items():
            key = f"{component}.{path}.{local}" if path else f"{component}.{local}"
            derived = local in getattr(sub, "_non_persistent_buffers_set", ()) or key in unstored
            if not derived or value is None:
                continue
            if str(value.device) == "meta":
                unvalued.append(key)
            else:
                held[(sub, local)] = value.detach()
    if unvalued:
        more = f", and {len(unvalued) - 3} more" if len(unvalued) > 3 else ""
        warnings.warn(
            f"{len(unvalued)} buffer(s) no checkpoint stores were built on meta and have no "
            f"value, so a read refuses: {', '.join(unvalued[:3])}{more}. Compute them from "
            "config or a constant, or store them",
            RuntimeWarning,
            stacklevel=2,
        )
    return held


def _weightless_buffers(root: Module, component: str, stored: Collection[str]) -> dict[str, Tensor]:
    """Every persistent buffer the checkpoint stores goes to meta at each of its names, as a
    parameter is built: varena binds a meta tensor only, and a construction value left in place
    would be what a read outside the module's forward sees (Klein's VAE batch norm, se-074).
    Returns the destinations' new meta tensors by key."""
    made: dict[int, Tensor] = {}
    live: dict[str, Tensor] = {}
    for path, sub in root.named_modules(remove_duplicate=False):
        for local, value in list(sub._buffers.items()):
            key = f"{component}.{path}.{local}" if path else f"{component}.{local}"
            if value is None or value.device.type == "meta":
                continue
            if key not in stored and id(value) not in made:
                continue
            meta = made.setdefault(id(value), value.detach().to("meta"))
            sub._buffers[local] = meta
            if key in stored:
                live[key] = meta
    return live


def _restore_derived(held: Mapping[tuple[Module, str], Tensor], device: torch.device) -> None:
    for (sub, local), value in held.items():
        sub._buffers[local] = value.to(device, copy=True)
