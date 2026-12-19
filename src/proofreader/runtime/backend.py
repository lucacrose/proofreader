from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata as importlib_metadata
import os
from pathlib import Path
import sys
from typing import Any, Literal, Optional
import warnings

import numpy as np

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
    ("XNNPACKExecutionProvider", "int8"),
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
    "openvino": [("OpenVINOExecutionProvider", "int8"), ("XNNPACKExecutionProvider", "int8"), ("CPUExecutionProvider", "int8")],
    "xnnpack": [("XNNPACKExecutionProvider", "int8"), ("CPUExecutionProvider", "int8")],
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
        cudnn_search: str = "HEURISTIC",
    ):
        self.device = device.lower().strip()
        self.precision = precision.lower().strip()
        self.cache_dir = cache_dir or get_cache_dir()
        self.cudnn_search = cudnn_search.upper().strip() or "HEURISTIC"
        _check_conflicting_ort_installs()
        if self.device != "cpu":
            _prepare_gpu_dll_paths()
        self.available_providers = set(ort.get_available_providers())
        self.selection = self._select_provider()

    def _provider_options(
        self,
        provider: str,
        precision: Optional[str] = None,
        enable_cuda_graph: bool = False,
    ) -> dict[str, Any]:
        if provider == "TensorrtExecutionProvider":
            trt_cache = self.cache_dir / "trt_cache"
            trt_cache.mkdir(parents=True, exist_ok=True)
            opts: dict[str, Any] = {
                "trt_fp16_enable": True,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(trt_cache),
                "trt_timing_cache_enable": True,
            }
            if (precision or self.precision) == "int8":
                opts["trt_int8_enable"] = True
            return opts
        if provider == "CUDAExecutionProvider":
            opts = {
                "cudnn_conv_algo_search": getattr(self, "cudnn_search", "HEURISTIC"),
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_use_max_workspace": "1",
                "do_copy_in_default_stream": True,
            }
            if enable_cuda_graph:
                opts["enable_cuda_graph"] = "1"
            return opts
        if provider == "OpenVINOExecutionProvider":
            ov_cache = self.cache_dir / "ov_cache"
            ov_cache.mkdir(parents=True, exist_ok=True)
            return {
                "device_type": "CPU_FP32" if (precision or self.precision) == "fp32" else "CPU",
                "num_of_threads": _physical_cpu_count(),
                "cache_dir": str(ov_cache),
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
            provider_options=self._provider_options(chosen_provider, precision=bundle_prec),
            fallback_chain=[p for p, _ in chain],
        )

    @staticmethod
    def _peek_input_meta(model_path: Path) -> tuple[str, bool]:
        try:
            import onnx  # optional lightweight metadata read when onnx is installed

            model_proto = onnx.load(str(model_path), load_external_data=False)
            inp = model_proto.graph.input[0]
            dims = inp.type.tensor_type.shape.dim
            is_nhwc = len(dims) == 4 and (dims[3].dim_value == 3 or "uint8" in str(inp.type.tensor_type.elem_type))
            if inp.type.tensor_type.elem_type == 2:  # TensorProto.UINT8
                is_nhwc = True
            return inp.name, is_nhwc
        except Exception:
            pass

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        meta = sess.get_inputs()[0]
        is_nhwc = "uint8" in meta.type or (len(meta.shape) == 4 and meta.shape[3] == 3)
        return meta.name, is_nhwc

    @staticmethod
    def _nchw_to_nhwc_profile(shape: tuple[int, ...]) -> tuple[int, ...]:
        if len(shape) == 4 and shape[1] == 3:
            return (shape[0], shape[2], shape[3], shape[1])
        return shape

    def create_session(
        self,
        model_path: Path,
        trt_shape_profile: Optional[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = None,
        trt_input_name: Optional[str] = None,
        trt_input_layout: Optional[str] = None,
        enable_cuda_graph: bool = False,
    ) -> tuple[ort.InferenceSession, str]:
        """Instantiate an InferenceSession, falling back down the EP chain if init fails."""
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.enable_mem_pattern = True
        sess_opts.intra_op_num_threads = _physical_cpu_count()
        sess_opts.inter_op_num_threads = 1

        trt_profile_opts: dict[str, Any] = {}
        if trt_shape_profile is not None and "TensorrtExecutionProvider" in self.selection.fallback_chain:
            min_s, opt_s, max_s = trt_shape_profile
            if trt_input_name and trt_input_layout:
                inp_name = trt_input_name
                is_nhwc = "nhwc" in trt_input_layout.lower()
            else:
                inspected_name, inspected_nhwc = self._peek_input_meta(model_path)
                inp_name = trt_input_name or inspected_name
                is_nhwc = (
                    "nhwc" in trt_input_layout.lower()
                    if trt_input_layout
                    else inspected_nhwc
                )
            if is_nhwc:
                min_s = self._nchw_to_nhwc_profile(min_s)
                opt_s = self._nchw_to_nhwc_profile(opt_s)
                max_s = self._nchw_to_nhwc_profile(max_s)

            trt_profile_opts = {
                "trt_profile_min_shapes": f"{inp_name}:{'x'.join(map(str, min_s))}",
                "trt_profile_opt_shapes": f"{inp_name}:{'x'.join(map(str, opt_s))}",
                "trt_profile_max_shapes": f"{inp_name}:{'x'.join(map(str, max_s))}",
            }

        last_error: Optional[Exception] = None
        for provider in self.selection.fallback_chain:
            opts = self._provider_options(
                provider,
                precision=self.selection.bundle_precision,
                enable_cuda_graph=enable_cuda_graph,
            )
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


class IOBindingSession:
    """Persistent IOBinding wrapper reusing GPU inputs and host/GPU output buffers across calls."""

    _ORT_TYPE_TO_DTYPE: dict[str, Any] = {
        "tensor(float)": np.float32,
        "tensor(float16)": np.float16,
        "tensor(int64)": np.int64,
        "tensor(int32)": np.int32,
        "tensor(uint8)": np.uint8,
    }

    def __init__(
        self,
        session: ort.InferenceSession,
        provider: str,
        *,
        use_gpu_output: bool = False,
    ):
        self.session = session
        self.provider = provider
        self.use_gpu_output = bool(use_gpu_output)
        outputs = session.get_outputs() if hasattr(session, "get_outputs") else []
        inputs = session.get_inputs() if hasattr(session, "get_inputs") else []
        # Keep TensorRT on direct session.run (lower single-image P50 & stream latency than IOBinding).
        self.use_iobinding = (
            provider == "CUDAExecutionProvider"
            and hasattr(session, "io_binding")
            and hasattr(ort, "OrtValue")
            and bool(outputs)
            and bool(inputs)
        )
        self._input_name = inputs[0].name if inputs else ""
        self._output_name = outputs[0].name if outputs else ""
        self._output_meta = outputs[0] if outputs else None
        self._bindings: dict[tuple[tuple[int, ...], Any], tuple[Any, ...]] = {}

    def _infer_static_output_spec(
        self, input_shape: tuple[int, ...]
    ) -> Optional[tuple[list[int], Any]]:
        if self._output_meta is None:
            return None
        raw_shape = getattr(self._output_meta, "shape", None)
        raw_type = str(getattr(self._output_meta, "type", ""))
        out_dtype = self._ORT_TYPE_TO_DTYPE.get(raw_type)
        if not raw_shape or out_dtype is None:
            return None
        out_shape: list[int] = []
        for idx, dim in enumerate(raw_shape):
            if isinstance(dim, int) and dim > 0:
                out_shape.append(int(dim))
            elif idx == 0:
                out_shape.append(int(input_shape[0]))
            else:
                return None
        return out_shape, out_dtype

    def run(self, feed_array: np.ndarray) -> np.ndarray:
        if not self.use_iobinding:
            return self.session.run(None, {self._input_name: feed_array})[0]
        arr_in = feed_array if feed_array.flags["C_CONTIGUOUS"] else np.ascontiguousarray(feed_array)
        try:
            key = (tuple(arr_in.shape), arr_in.dtype)
            entry = self._bindings.get(key)
            if entry is not None:
                mode, dev_in, out_buf, out_ov, iob = entry
                dev_in.update_inplace(arr_in)
                self.session.run_with_iobinding(iob)
                if mode == "gpu":
                    return out_ov.numpy()
                return out_buf.copy()

            if len(self._bindings) >= 32:
                self._bindings.clear()

            dev_in = ort.OrtValue.ortvalue_from_shape_and_type(
                list(arr_in.shape), arr_in.dtype, "cuda", 0
            )
            dev_in.update_inplace(arr_in)

            if self.use_gpu_output:
                spec = self._infer_static_output_spec(tuple(arr_in.shape))
                if spec is None:
                    tmp_iob = self.session.io_binding()
                    tmp_iob.bind_ortvalue_input(self._input_name, dev_in)
                    tmp_iob.bind_output(self._output_name, "cpu")
                    self.session.run_with_iobinding(tmp_iob)
                    first_arr = tmp_iob.get_outputs()[0].numpy()
                    out_shape, out_dtype = list(first_arr.shape), first_arr.dtype
                else:
                    out_shape, out_dtype = spec
                dev_out = ort.OrtValue.ortvalue_from_shape_and_type(
                    out_shape, out_dtype, "cuda", 0
                )
                piob = self.session.io_binding()
                piob.bind_ortvalue_input(self._input_name, dev_in)
                piob.bind_ortvalue_output(self._output_name, dev_out)
                self._bindings[key] = ("gpu", dev_in, None, dev_out, piob)
                self.session.run_with_iobinding(piob)
                return dev_out.numpy()

            # Discovery pass via direct host output binding, then cache reusable CPU host buffer
            tmp_iob = self.session.io_binding()
            tmp_iob.bind_ortvalue_input(self._input_name, dev_in)
            tmp_iob.bind_output(self._output_name, "cpu")
            self.session.run_with_iobinding(tmp_iob)
            first_arr = tmp_iob.get_outputs()[0].numpy()
            host_buf = np.empty(first_arr.shape, dtype=first_arr.dtype)
            host_ov = ort.OrtValue.ortvalue_from_numpy(host_buf, "cpu", 0)
            piob = self.session.io_binding()
            piob.bind_ortvalue_input(self._input_name, dev_in)
            piob.bind_ortvalue_output(self._output_name, host_ov)
            self._bindings[key] = ("cpu", dev_in, host_buf, host_ov, piob)
            return first_arr
        except Exception:
            out = self.session.run(None, {self._input_name: arr_in})[0]
            self.use_iobinding = False
            return out
