"""The Runtime-owned operations an attempt may call: `Start.call_interfaces` rows marked
`builtin`, bound from the Runtime's own code."""

from __future__ import annotations

from cozy_runtime.author._errors import ConformanceError

#: Each module's operations: quantize, and the release gate's exercisers (`cozy_runtime.bench`, unstable): the attention
#: bench (xs-171), the GEMM bench (xs-177), and the kernels suite.
EXPORTS = {
    "cozy_runtime.derive.operations": ("quantize",),
    "cozy_runtime.bench": (
        "attention_inventory",
        "attention_speed",
        "attention_quality",
        "gemm_speed",
        "ggml_batch_shapes",
        "host_calibrate",
        "kernels_inventory",
        "kernel_check",
        "lm_opening_kernel",
    ),
}


def validate_binding(module: str, export: str) -> None:
    if export not in EXPORTS.get(module, ()):
        raise ConformanceError("unknown Runtime operation", code="builtin_operation")
