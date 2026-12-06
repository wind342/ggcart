"""ABI-exact ctypes bridge to official llama.cpp shared library (build b13030, Windows x64).

Supports:
- Untouched 4-bit/quantized GGUF model loading (Vulkan GPU offload or CPU)
- Mixed-batch forward pass: continuous float32 prefix P_phi followed by discrete prompt tokens
  via the official Extended Batch API (`llama_batch_ext_add_embd` + `llama_batch_ext_add_token` + `llama_process`)
- Simultaneous extraction of final hidden state h (`llama_get_embeddings_ith(ctx, -1)`)
  and native vocabulary logits z_0 (`llama_get_logits_ith(ctx, -1)`) on every decode step
- Native GGUF LoRA adapter loading (`llama_adapter_lora_init` + `llama_set_adapters_lora`) for head-to-head comparison
"""

from __future__ import annotations

import ctypes
from ctypes import (
    POINTER,
    Structure,
    c_bool,
    c_char_p,
    c_float,
    c_int8,
    c_int32,
    c_int64,
    c_size_t,
    c_uint32,
    c_void_p,
)
import os
from pathlib import Path
import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


llama_pos = c_int32
llama_token = c_int32
llama_seq_id = c_int32
llama_memory_t = c_void_p

LLAMA_PROCESS_TYPE_ENCODE = 0
LLAMA_PROCESS_TYPE_DECODE = 1
LLAMA_POOLING_TYPE_NONE = 0

LOG_CALLBACK_TYPE = ctypes.CFUNCTYPE(None, c_int32, c_char_p, c_void_p)


@LOG_CALLBACK_TYPE
def _silent_log_callback(level: int, text: bytes, user_data: int) -> None:
    return


class LlamaEmbd(Structure):
    _fields_ = [
        ("data", POINTER(c_float)),
        ("n_rows", c_size_t),
        ("n_embd", c_size_t),
    ]


class LlamaModelParams(Structure):
    _fields_ = [
        ("devices", c_void_p),
        ("tensor_buft_overrides", c_void_p),
        ("n_gpu_layers", c_int32),
        ("split_mode", c_int32),
        ("load_mode", c_int32),
        ("lazy_mode", c_int32),
        ("main_gpu", c_int32),
        ("tensor_split", POINTER(c_float)),
        ("progress_callback", c_void_p),
        ("progress_callback_user_data", c_void_p),
        ("kv_overrides", c_void_p),
        ("vocab_only", c_bool),
        ("check_tensors", c_bool),
        ("use_extra_bufts", c_bool),
        ("no_host", c_bool),
        ("no_alloc", c_bool),
        ("load_mtp", c_bool),
    ]


class LlamaContextParams(Structure):
    _fields_ = [
        ("n_ctx", c_uint32),
        ("n_batch", c_uint32),
        ("n_ubatch", c_uint32),
        ("n_seq_max", c_uint32),
        ("n_rs_seq", c_uint32),
        ("n_outputs_max", c_uint32),
        ("n_outputs_max_per_seq", c_uint32),
        ("n_threads", c_int32),
        ("n_threads_batch", c_int32),
        ("ctx_type", c_int32),
        ("rope_scaling_type", c_int32),
        ("pooling_type", c_int32),
        ("attention_type", c_int32),
        ("flash_attn_type", c_int32),
        ("rope_freq_base", c_float),
        ("rope_freq_scale", c_float),
        ("yarn_ext_factor", c_float),
        ("yarn_attn_factor", c_float),
        ("yarn_beta_fast", c_float),
        ("yarn_beta_slow", c_float),
        ("yarn_orig_ctx", c_uint32),
        ("cb_eval", c_void_p),
        ("cb_eval_user_data", c_void_p),
        ("type_k", c_int32),
        ("type_v", c_int32),
        ("moe_cache_size", c_size_t),
        ("moe_cache_cpu_share", c_float),
        ("abort_callback", c_void_p),
        ("abort_callback_data", c_void_p),
        ("embeddings", c_bool),
        ("offload_kqv", c_bool),
        ("no_perf", c_bool),
        ("op_offload", c_bool),
        ("swa_full", c_bool),
        ("kv_unified", c_bool),
        ("samplers", c_void_p),
        ("n_samplers", c_size_t),
        ("ctx_other", c_void_p),
    ]


class LlamaCppRuntime:
    """Thin, zero-overhead ctypes wrapper over official llama.dll."""

    def __init__(self, bin_dir: str | Path, quiet: bool = True) -> None:
        self.bin_dir = Path(bin_dir).resolve()
        if os.name == "nt":
            os.add_dll_directory(str(self.bin_dir))
            os.environ["PATH"] = str(self.bin_dir) + os.pathsep + os.environ.get("PATH", "")
            ggml_name, llama_name = "ggml.dll", "llama.dll"
        elif os.uname().sysname == "Darwin":
            ggml_name, llama_name = "libggml.dylib", "libllama.dylib"
        else:
            ggml_name, llama_name = "libggml.so", "libllama.so"

        # Preload ggml shared lib so backend discovery registers Vulkan / Metal / CUDA / CPU backends
        ggml_path = self.bin_dir / ggml_name
        if ggml_path.exists():
            self.ggml = ctypes.CDLL(str(ggml_path))
            if hasattr(self.ggml, "ggml_backend_load_all_from_path"):
                self.ggml.ggml_backend_load_all_from_path.argtypes = [c_char_p]
                self.ggml.ggml_backend_load_all_from_path.restype = None
                self.ggml.ggml_backend_load_all_from_path(str(self.bin_dir).encode("utf-8"))

        self.lib = ctypes.CDLL(str(self.bin_dir / llama_name))
        self._bind_signatures()
        if quiet and hasattr(self.lib, "llama_log_set"):
            self.lib.llama_log_set.argtypes = [LOG_CALLBACK_TYPE, c_void_p]
            self.lib.llama_log_set.restype = None
            self.lib.llama_log_set(_silent_log_callback, None)
        self.lib.llama_backend_init()

    def _bind_signatures(self) -> None:
        L = self.lib
        L.llama_version.argtypes = []
        L.llama_version.restype = c_char_p

        L.llama_backend_init.argtypes = []
        L.llama_backend_init.restype = None

        L.llama_backend_free.argtypes = []
        L.llama_backend_free.restype = None

        L.llama_supports_gpu_offload.argtypes = []
        L.llama_supports_gpu_offload.restype = c_bool

        L.llama_model_default_params.argtypes = []
        L.llama_model_default_params.restype = LlamaModelParams

        L.llama_context_default_params.argtypes = []
        L.llama_context_default_params.restype = LlamaContextParams

        L.llama_model_load_from_file.argtypes = [c_char_p, LlamaModelParams]
        L.llama_model_load_from_file.restype = c_void_p

        L.llama_model_free.argtypes = [c_void_p]
        L.llama_model_free.restype = None

        L.llama_init_from_model.argtypes = [c_void_p, LlamaContextParams]
        L.llama_init_from_model.restype = c_void_p

        L.llama_free.argtypes = [c_void_p]
        L.llama_free.restype = None

        L.llama_get_memory.argtypes = [c_void_p]
        L.llama_get_memory.restype = llama_memory_t

        L.llama_memory_clear.argtypes = [llama_memory_t, c_bool]
        L.llama_memory_clear.restype = None

        L.llama_model_get_vocab.argtypes = [c_void_p]
        L.llama_model_get_vocab.restype = c_void_p

        L.llama_model_n_embd.argtypes = [c_void_p]
        L.llama_model_n_embd.restype = c_int32

        L.llama_model_n_embd_inp.argtypes = [c_void_p]
        L.llama_model_n_embd_inp.restype = c_int32

        L.llama_model_n_embd_out.argtypes = [c_void_p]
        L.llama_model_n_embd_out.restype = c_int32

        L.llama_model_n_layer.argtypes = [c_void_p]
        L.llama_model_n_layer.restype = c_int32

        L.llama_vocab_n_tokens.argtypes = [c_void_p]
        L.llama_vocab_n_tokens.restype = c_int32

        L.llama_vocab_eos.argtypes = [c_void_p]
        L.llama_vocab_eos.restype = llama_token

        L.llama_vocab_eot.argtypes = [c_void_p]
        L.llama_vocab_eot.restype = llama_token

        L.llama_tokenize.argtypes = [c_void_p, c_char_p, c_int32, POINTER(llama_token), c_int32, c_bool, c_bool]
        L.llama_tokenize.restype = c_int32

        L.llama_detokenize.argtypes = [c_void_p, POINTER(llama_token), c_int32, ctypes.c_char_p, c_int32, c_bool, c_bool]
        L.llama_detokenize.restype = c_int32

        # Extended batch API
        L.llama_batch_ext_init.argtypes = [c_void_p]
        L.llama_batch_ext_init.restype = c_void_p

        L.llama_batch_ext_free.argtypes = [c_void_p]
        L.llama_batch_ext_free.restype = None

        L.llama_batch_ext_clear.argtypes = [c_void_p]
        L.llama_batch_ext_clear.restype = None

        L.llama_batch_ext_add_token.argtypes = [c_void_p, llama_seq_id, llama_token]
        L.llama_batch_ext_add_token.restype = c_int32

        L.llama_batch_ext_add_embd.argtypes = [c_void_p, llama_seq_id, LlamaEmbd]
        L.llama_batch_ext_add_embd.restype = c_int32

        L.llama_batch_ext_set_pos.argtypes = [c_void_p, c_int32, POINTER(llama_pos)]
        L.llama_batch_ext_set_pos.restype = c_bool

        L.llama_batch_ext_set_output_logits.argtypes = [c_void_p, c_int32, c_bool]
        L.llama_batch_ext_set_output_logits.restype = c_bool

        L.llama_process.argtypes = [c_void_p, c_int32, c_void_p]
        L.llama_process.restype = c_int32

        # Outputs
        L.llama_get_logits_ith.argtypes = [c_void_p, c_int32]
        L.llama_get_logits_ith.restype = POINTER(c_float)

        L.llama_get_embeddings_ith.argtypes = [c_void_p, c_int32]
        L.llama_get_embeddings_ith.restype = POINTER(c_float)

        # LoRA comparator APIs
        L.llama_adapter_lora_init.argtypes = [c_void_p, c_char_p]
        L.llama_adapter_lora_init.restype = c_void_p

        L.llama_adapter_lora_free.argtypes = [c_void_p]
        L.llama_adapter_lora_free.restype = None

        L.llama_set_adapters_lora.argtypes = [c_void_p, POINTER(c_void_p), c_size_t, POINTER(c_float)]
        L.llama_set_adapters_lora.restype = c_int32


class GGUFModelEngine:
    """Untouched GGUF model runner supporting zero-drift Append-Only Capability Cartridges."""

    def __init__(
        self,
        runtime: LlamaCppRuntime,
        gguf_path: str | Path,
        n_gpu_layers: int = -1,
        n_ctx: int = 2048,
        n_batch: int = 512,
        n_threads: int = 8,
    ) -> None:
        self.rt = runtime
        self.L = runtime.lib
        self.gguf_path = Path(gguf_path).resolve()

        mparams = self.L.llama_model_default_params()
        mparams.n_gpu_layers = n_gpu_layers
        self.model = self.L.llama_model_load_from_file(str(self.gguf_path).encode("utf-8"), mparams)
        if not self.model:
            raise RuntimeError(f"Failed to load GGUF model: {self.gguf_path}")

        cparams = self.L.llama_context_default_params()
        cparams.n_ctx = n_ctx
        cparams.n_batch = n_batch
        cparams.n_ubatch = n_batch
        cparams.n_threads = n_threads
        cparams.n_threads_batch = n_threads
        cparams.embeddings = True
        cparams.pooling_type = LLAMA_POOLING_TYPE_NONE

        self.ctx = self.L.llama_init_from_model(self.model, cparams)
        if not self.ctx:
            raise RuntimeError("Failed to create llama_context")

        self.vocab = self.L.llama_model_get_vocab(self.model)
        self.n_embd = int(self.L.llama_model_n_embd(self.model))
        self.n_embd_out = int(self.L.llama_model_n_embd_out(self.model))
        self.n_vocab = int(self.L.llama_vocab_n_tokens(self.vocab))
        self.eos_id = int(self.L.llama_vocab_eos(self.vocab))
        self.eot_id = int(self.L.llama_vocab_eot(self.vocab))
        self.stop_ids = {t for t in (self.eos_id, self.eot_id, 151645, 151643) if t >= 0}
        self.batch_ext = self.L.llama_batch_ext_init(self.ctx)

    def clear_kv(self) -> None:
        mem = self.L.llama_get_memory(self.ctx)
        if mem:
            self.L.llama_memory_clear(mem, False)

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = True) -> list[int]:
        raw = text.encode("utf-8")
        cap = len(raw) + 16
        buf = (llama_token * cap)()
        n = self.L.llama_tokenize(self.vocab, raw, len(raw), buf, cap, add_special, parse_special)
        if n < 0:
            cap = -n + 4
            buf = (llama_token * cap)()
            n = self.L.llama_tokenize(self.vocab, raw, len(raw), buf, cap, add_special, parse_special)
        return [int(buf[i]) for i in range(n)]

    def detokenize(self, token_ids: list[int]) -> str:
        if not token_ids:
            return ""
        arr = (llama_token * len(token_ids))(*token_ids)
        cap = max(256, len(token_ids) * 16)
        buf = ctypes.create_string_buffer(cap)
        n = self.L.llama_detokenize(self.vocab, arr, len(token_ids), buf, cap, False, False)
        if n < 0:
            cap = -n + 8
            buf = ctypes.create_string_buffer(cap)
            n = self.L.llama_detokenize(self.vocab, arr, len(token_ids), buf, cap, False, False)
        return buf.raw[:n].decode("utf-8", errors="replace")

    def forward_prefill(
        self,
        token_ids: list[int],
        prefix_embd: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Run prefill with optional continuous prefix P_phi [n_prefix, n_embd] + token_ids.

        Returns (final_hidden_state [n_embd_out], final_native_logits [n_vocab], next_pos).
        """
        self.clear_kv()
        self.L.llama_batch_ext_clear(self.batch_ext)

        pos_cursor = 0
        embd_keepalive = None
        pos_keepalive = []

        if prefix_embd is not None and prefix_embd.shape[0] > 0:
            embd_f32 = np.ascontiguousarray(prefix_embd, dtype=np.float32)
            embd_keepalive = embd_f32
            n_pref = embd_f32.shape[0]
            for r in range(n_pref):
                row_ptr = embd_f32[r].ctypes.data_as(POINTER(c_float))
                le = LlamaEmbd(data=row_ptr, n_rows=1, n_embd=self.n_embd)
                idx = self.L.llama_batch_ext_add_embd(self.batch_ext, 0, le)
                if idx < 0:
                    raise RuntimeError(f"llama_batch_ext_add_embd failed: {idx}")
                p_val = llama_pos(pos_cursor)
                pos_keepalive.append(p_val)
                self.L.llama_batch_ext_set_pos(self.batch_ext, idx, ctypes.byref(p_val))
                self.L.llama_batch_ext_set_output_logits(self.batch_ext, idx, False)
                pos_cursor += 1

        n_tok = len(token_ids)
        for i, tid in enumerate(token_ids):
            idx = self.L.llama_batch_ext_add_token(self.batch_ext, 0, tid)
            if idx < 0:
                raise RuntimeError(f"llama_batch_ext_add_token failed: {idx}")
            p_val = llama_pos(pos_cursor)
            pos_keepalive.append(p_val)
            self.L.llama_batch_ext_set_pos(self.batch_ext, idx, ctypes.byref(p_val))
            self.L.llama_batch_ext_set_output_logits(self.batch_ext, idx, i == n_tok - 1)
            pos_cursor += 1

        rc = self.L.llama_process(self.ctx, LLAMA_PROCESS_TYPE_DECODE, self.batch_ext)
        if rc != 0:
            raise RuntimeError(f"llama_process prefill failed with code {rc}")

        h, z = self._read_last_outputs()
        return h, z, pos_cursor

    def forward_step(self, token_id: int, pos: int) -> tuple[np.ndarray, np.ndarray]:
        self.L.llama_batch_ext_clear(self.batch_ext)
        idx = self.L.llama_batch_ext_add_token(self.batch_ext, 0, token_id)
        p_val = llama_pos(pos)
        self.L.llama_batch_ext_set_pos(self.batch_ext, idx, ctypes.byref(p_val))
        self.L.llama_batch_ext_set_output_logits(self.batch_ext, idx, True)
        rc = self.L.llama_process(self.ctx, LLAMA_PROCESS_TYPE_DECODE, self.batch_ext)
        if rc != 0:
            raise RuntimeError(f"llama_process step failed with code {rc}")
        return self._read_last_outputs()

    def _read_last_outputs(self) -> tuple[np.ndarray, np.ndarray]:
        h_ptr = self.L.llama_get_embeddings_ith(self.ctx, -1)
        z_ptr = self.L.llama_get_logits_ith(self.ctx, -1)
        if not h_ptr or not z_ptr:
            raise RuntimeError("Null pointer from llama_get_embeddings_ith / llama_get_logits_ith")
        h = np.ctypeslib.as_array(h_ptr, shape=(self.n_embd_out,)).copy()
        z = np.ctypeslib.as_array(z_ptr, shape=(self.n_vocab,)).copy()
        return h, z

    def load_lora(self, lora_gguf_path: str | Path) -> c_void_p:
        ptr = self.L.llama_adapter_lora_init(self.model, str(Path(lora_gguf_path).resolve()).encode("utf-8"))
        if not ptr:
            raise RuntimeError(f"Failed to load GGUF LoRA adapter: {lora_gguf_path}")
        return ptr

    def set_lora(self, adapter_ptr: c_void_p | None, scale: float = 1.0) -> None:
        if adapter_ptr is None:
            rc = self.L.llama_set_adapters_lora(self.ctx, None, 0, None)
        else:
            arr = (c_void_p * 1)(adapter_ptr)
            sc = (c_float * 1)(float(scale))
            rc = self.L.llama_set_adapters_lora(self.ctx, arr, 1, sc)
        if rc != 0:
            raise RuntimeError(f"llama_set_adapters_lora failed with code {rc}")

    def free_lora(self, adapter_ptr: c_void_p) -> None:
        if adapter_ptr:
            self.L.llama_adapter_lora_free(adapter_ptr)

    def close(self) -> None:
        if getattr(self, "batch_ext", None):
            self.L.llama_batch_ext_free(self.batch_ext)
            self.batch_ext = None
        if getattr(self, "ctx", None):
            self.L.llama_free(self.ctx)
            self.ctx = None
        if getattr(self, "model", None):
            self.L.llama_model_free(self.model)
            self.model = None
