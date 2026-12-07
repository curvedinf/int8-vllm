"""Process-start compatibility patches for the local MI100 vLLM stack."""

from __future__ import annotations

import json
from typing import Any


def _json_safe(value: Any) -> Any:
    if isinstance(value, set):
        return sorted((_json_safe(item) for item in value), key=repr)
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if callable(value):
        module = getattr(value, "__module__", type(value).__module__)
        qualname = getattr(
            value,
            "__qualname__",
            getattr(value, "__name__", type(value).__name__),
        )
        return f"{module}.{qualname}"
    try:
        json.dumps(value)
        return value
    except TypeError:
        return repr(value)


def _patch_dynamo_metrics_config_logging() -> None:
    try:
        import torch._dynamo.config as dynamo_config
        import torch._dynamo.utils as dynamo_utils
    except Exception:
        return

    original = getattr(dynamo_utils, "_get_dynamo_config_for_logging", None)
    if original is None or getattr(original, "_vllm_json_safe", False):
        return

    blocklist = {
        "TYPE_CHECKING",
        "log_file_name",
        "verbose",
        "repro_after",
        "repro_level",
        "repro_forward_only",
        "repro_tolerance",
        "repro_ignore_non_fp",
        "same_two_models_use_fp64",
        "base_dir",
        "debug_dir_root",
        "_save_config_ignore",
        "log_compilation_metrics",
        "inject_BUILD_SET_unimplemented_TESTING_ONLY",
        "_autograd_backward_strict_mode_banned_ops",
        "reorderable_logging_functions",
        "ignore_logger_methods",
        "ignore_logging_functions",
        "traceable_tensor_subclasses",
        "nontraceable_tensor_subclasses",
        "_custom_ops_profile",
    }

    def _get_dynamo_config_for_logging_json_safe() -> str | None:
        try:
            return original()
        except TypeError:
            config_dict = {
                key: _json_safe(value)
                for key, value in dynamo_config.get_config_copy().items()
                if key not in blocklist
            }
            return json.dumps(config_dict, sort_keys=True)

    _get_dynamo_config_for_logging_json_safe._vllm_json_safe = True  # type: ignore[attr-defined]
    dynamo_utils._get_dynamo_config_for_logging = (  # type: ignore[attr-defined]
        _get_dynamo_config_for_logging_json_safe
    )


def _drop_rocprofiler_register_for_kineto() -> None:
    """Drop the inherited ROCPROFILER_REGISTER_LIBRARY on profiling boots.

    The ROCm SDK's HIP bootstrap exports ROCPROFILER_REGISTER_LIBRARY (and
    HSA_TOOLS_ROCPROFILER_V1_TOOLS=0) with setenv() when a device is
    initialised. The engine core and worker processes are exec'd from the API
    server, so they start with the variable already set, and in that state
    kineto records no GPU activity: every per-rank trace comes out empty
    (~1.3 KB). Setting it after process start, which HIP does again here on
    its own initialisation, does not interfere. Opt in per boot with
    VLLM_KINETO_ROCM_TRACE=1 on the launcher.

    Known limit (2026-12-07): this makes torch.profiler record kernels,
    including inside HIP-graph replays, in a single process; on the TP4
    serving engine the profiler start then hung all four workers (16
    requests stuck, GPUs spinning in the all-reduce). Use it for
    single-process kernel timing, not for serving traces until that is
    understood.
    """
    import os

    if os.environ.get("VLLM_KINETO_ROCM_TRACE") != "1":
        return
    os.environ.pop("ROCPROFILER_REGISTER_LIBRARY", None)


_patch_dynamo_metrics_config_logging()

_drop_rocprofiler_register_for_kineto()
