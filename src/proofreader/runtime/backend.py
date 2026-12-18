from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata as importlib_metadata
import os
from pathlib import Path
import sys
from typing import Any, Literal, Optional
import warnings

try:
    import onnxruntime as ort
except ImportError as exc:
    raise ImportError(
        "ONNX Runtime is not installed. Install an execution provider extra matching your hardware, e.g.: "
        'pip install "rbx-proofreader[cpu]" or pip install "rbx-proofreader[cuda]"'
    ) from exc

from ..config import get_cache_dir

_DLL_HANDLES: list[Any] = []
_DLLS_PREPARED = False
_ORT_PACKAGES = frozenset(
    {
        "onnxruntime",
        "onnxruntime-gpu",
        "onnxruntime-directml",
        "onnxruntime-openvino",
    }
)


def _check_conflicting_ort_installs() -> list[str]:
    """Warn if multiple onnxruntime distributions share/overwrite the same namespace."""
    found: set[str] = set()
    try:
        for dist in importlib_metadata.distributions():
            meta = getattr(dist, "metadata", None)
            raw_name = meta.get("Name") if meta is not None else None
            if not raw_name:
                continue
            norm_name = str(raw_name).lower().replace("_", "-")
            if norm_name in _ORT_PACKAGES:
                found.add(norm_name)
    except Exception:
        return []

    installed = sorted(found)
    if len(installed) > 1:
        warnings.warn(
            f"Multiple conflicting ONNX Runtime packages detected ({', '.join(installed)}). "
            "Because they overwrite the same 'onnxruntime' directory, this can cause silent CPU "
            "fallback or DLL load failures. Uninstall all onnxruntime packages and reinstall only one.",
            RuntimeWarning,
            stacklevel=2,
        )
    return installed


def _prepare_gpu_dll_paths() -> None:
    """Register CUDA/cuDNN/TensorRT DLL directories shipped via Python wheels on Windows."""
    global _DLLS_PREPARED
    if _DLLS_PREPARED:
        return
    _DLLS_PREPARED = True

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass

    if sys.platform != "win32":
        return

    site_pkg = Path(ort.__file__).resolve().parent.parent
    candidate_dirs = [site_pkg / "tensorrt_libs", site_pkg / "torch" / "lib"]
    nvidia_root = site_pkg / "nvidia"
    if nvidia_root.is_dir():
        candidate_dirs.extend(p / "bin" for p in nvidia_root.iterdir() if (p / "bin").is_dir())

    current_path = os.environ.get("PATH", "")
    path_parts = [p for p in current_path.split(os.pathsep) if p]
    for dll_dir in candidate_dirs:
        if not dll_dir.is_dir():
            continue
        dir_str = str(dll_dir)
        if hasattr(os, "add_dll_directory"):
            try:
                _DLL_HANDLES.append(os.add_dll_directory(dir_str))
            except OSError:
                pass
        if dir_str not in path_parts:
            path_parts.insert(0, dir_str)
    os.environ["PATH"] = os.pathsep.join(path_parts)

PrecisionMode = Literal["fp16", "int8", "fp32"]

_PROVIDER_WATERFALL: list[tuple[str, PrecisionMode]] = [
    ("TensorrtExecutionProvider", "fp16"),
    ("CUDAExecutionProvider", "fp16"),
    ("CoreMLExecutionProvider", "fp16"),
    ("DmlExecutionProvider", "fp16"),
    ("OpenVINOExecutionProvider", "int8"),
    ("CPUExecutionProvider", "int8"),
]

_DEVICE_ALIASES: dict[str, list[tuple[str, PrecisionMode]]] = {
    "tensorrt": [("TensorrtExecutionProvider", "fp16"), ("CUDAExecutionProvider", "fp16"), ("CPUExecutionProvider", "int8")],
    "trt": [("TensorrtExecutionProvider", "fp16"), ("CUDAExecutionProvider", "fp16"), ("CPUExecutionProvider", "int8")],
    "cuda": [("CUDAExecutionProvider", "fp16"), ("CPUExecutionProvider", "int8")],
    "gpu": [("CUDAExecutionProvider", "fp16"), ("CPUExecutionProvider", "int8")],
    "coreml": [("CoreMLExecutionProvider", "fp16"), ("CPUExecutionProvider", "int8")],
    "directml": [("DmlExecutionProvider", "fp16"), ("CPUExecutionProvider", "int8")],
    "dml": [("DmlExecutionProvider", "fp16"), ("CPUExecutionProvider", "int8")],
    "openvino": [("OpenVINOExecutionProvider", "int8"), ("CPUExecutionProvider", "int8")],
    "cpu": [("CPUExecutionProvider", "int8")],
}


def _physical_cpu_count() -> int:
    try:
        import psutil
        cores = psutil.cpu_count(logical=False)
        if cores and cores > 0:
            return int(cores)
    except Exception:
        pass
    logical = os.cpu_count() or 4
    return max(1, logical // 2)


@dataclass
class ProviderSelection:
    provider: str
    bundle_precision: PrecisionMode
    provider_options: dict[str, Any]
    fallback_chain: list[str]


class RuntimeBackend:
    """Cross-platform ONNX Runtime Execution Provider selector and session factory."""

    def __init__(
        self,
        device: str = "auto",
        precision: str = "auto",
        cache_dir: Optional[Path] = None,
    ):
        self.device = device.lower().strip()
        self.precision = precision.lower().strip()
        self.cache_dir = cache_dir or get_cache_dir()
        _check_conflicting_ort_installs()
        if self.device != "cpu":
            _prepare_gpu_dll_paths()
        self.available_providers = set(ort.get_available_providers())
        self.selection = self._select_provider()

    def _provider_options(self, provider: str) -> dict[str, Any]:
        if provider == "TensorrtExecutionProvider":
            trt_cache = self.cache_dir / "trt_cache"
            trt_cache.mkdir(parents=True, exist_ok=True)
            return {
                "trt_fp16_enable": True,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(trt_cache),
                "trt_timing_cache_enable": True,
            }
        if provider == "CUDAExecutionProvider":
            return {
                "cudnn_conv_algo_search": "HEURISTIC",
                "do_copy_in_default_stream": True,
            }
        return {}

    def _select_provider(self) -> ProviderSelection:
        if self.device == "auto":
            candidates = _PROVIDER_WATERFALL
        elif self.device in _DEVICE_ALIASES:
            candidates = _DEVICE_ALIASES[self.device]
        else:
            raise ValueError(
                f"Unsupported device '{self.device}'. Choose from: auto, {', '.join(sorted(_DEVICE_ALIASES))}"
            )

        chain = [
            (prov, prec)
            for prov, prec in candidates
            if prov in self.available_providers
        ]
        if not chain:
            chain = [("CPUExecutionProvider", "int8")]

        chosen_provider, default_prec = chain[0]
        if self.precision in ("fp16", "int8", "fp32"):
            bundle_prec: PrecisionMode = self.precision  # type: ignore[assignment]
        elif self.precision == "auto":
            bundle_prec = default_prec
        else:
            raise ValueError(
                f"Unsupported precision '{self.precision}'. Choose from: auto, fp16, int8, fp32"
            )

        return ProviderSelection(
            provider=chosen_provider,
            bundle_precision=bundle_prec,
            provider_options=self._provider_options(chosen_provider),
            fallback_chain=[p for p, _ in chain],
        )

    @staticmethod
    def _peek_input_name(model_path: Path) -> str:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        return sess.get_inputs()[0].name

    def create_session(
        self,
        model_path: Path,
        trt_shape_profile: Optional[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = None,
        trt_input_name: Optional[str] = None,
    ) -> tuple[ort.InferenceSession, str]:
        """Instantiate an InferenceSession, falling back down the EP chain if init fails."""
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = _physical_cpu_count()
        sess_opts.inter_op_num_threads = 1

        trt_profile_opts: dict[str, Any] = {}
        if trt_shape_profile is not None and "TensorrtExecutionProvider" in self.selection.fallback_chain:
            min_s, opt_s, max_s = trt_shape_profile
            inp_name = trt_input_name
            if not inp_name:
                try:
                    import onnx  # optional lightweight metadata read when onnx is installed

                    model_proto = onnx.load(str(model_path), load_external_data=False)
                    inp_name = model_proto.graph.input[0].name
                except Exception:
                    inp_name = self._peek_input_name(model_path)
            trt_profile_opts = {
                "trt_profile_min_shapes": f"{inp_name}:{'x'.join(map(str, min_s))}",
                "trt_profile_opt_shapes": f"{inp_name}:{'x'.join(map(str, opt_s))}",
                "trt_profile_max_shapes": f"{inp_name}:{'x'.join(map(str, max_s))}",
            }

        last_error: Optional[Exception] = None
        for provider in self.selection.fallback_chain:
            opts = self._provider_options(provider)
            if provider == "TensorrtExecutionProvider" and trt_profile_opts:
                opts = {**opts, **trt_profile_opts}
            providers_arg: list[Any] = [(provider, opts)] if opts else [provider]
            if provider != "CPUExecutionProvider":
                providers_arg.append("CPUExecutionProvider")
            try:
                session = ort.InferenceSession(
                    str(model_path),
                    sess_options=sess_opts,
                    providers=providers_arg,
                )
                active = session.get_providers()[0]
                return session, active
            except Exception as exc:
                last_error = exc
                continue

        raise RuntimeError(
            f"Failed to load ONNX model {model_path} with providers {self.selection.fallback_chain}: {last_error}"
        )
