"""Train 3 sequential GGUF Capability Cartridges (.ggcart) vs Sequential Shared Internal LoRA
on Qwen2.5-1.5B-Instruct, then evaluate EVERYTHING live inside official `llama.cpp` (`llama.dll`)
on the untouched 4-bit `qwen2.5-1.5b-instruct-q4_k_m.gguf`!
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
from pathlib import Path
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from cartridge import CapabilityCartridge, generate_with_cartridge, sha256_file
from gguf_lora_export import export_qwen2_lora_to_gguf
from llama_cpp_bridge import GGUFModelEngine, LlamaCppRuntime
from tasks import (
    build_native_probes,
    build_task1_json_iot,
    build_task2_incident_triage,
    build_task3_symbolic_ops,
    eval_task1_json_iot,
)

ROOT = Path(os.environ.get("GGCART_ROOT", Path(__file__).resolve().parents[1])).resolve()
HF_DIR = Path(os.environ.get("GGCART_HF_DIR", ROOT / "models" / "Qwen2.5-1.5B-Instruct")).resolve()
HF_MODEL_ID = os.environ.get("GGCART_HF_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
HF_SOURCE = str(HF_DIR) if HF_DIR.exists() else HF_MODEL_ID
GGUF_PATH = Path(
    os.environ.get("GGCART_GGUF", ROOT / "models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf")
).resolve()
BIN_DIR = Path(os.environ.get("GGCART_LLAMA_BIN", ROOT / "bin")).resolve()
CART_DIR = ROOT / "cartridges"
OUT_DIR = ROOT / "results"


class TorchCapabilityPath(nn.Module):
    """Trainable (P_phi, H_psi) around frozen Qwen2ForCausalLM matching .ggcart exactly."""

    def __init__(
        self,
        n_embd: int,
        n_embd_out: int,
        active_token_ids: list[int],
        n_prefix: int = 4,
        rank_h: int = 4,
        init_embd_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.n_prefix = n_prefix
        self.rank_h = rank_h
        self.register_buffer("active_ids", torch.tensor(active_token_ids, dtype=torch.long))
        n_act = len(active_token_ids)

        self.prefix_embd = nn.Parameter(torch.randn(n_prefix, n_embd) * init_embd_std)
        self.head_A = nn.Parameter(torch.randn(n_embd_out, rank_h) * (1.0 / np.sqrt(n_embd_out)))
        self.head_V = nn.Parameter(torch.zeros(n_act, rank_h))
        self.head_b = nn.Parameter(torch.zeros(n_act))

    def forward_loss(
        self,
        frozen_model: AutoModelForCausalLM,
        prompt_ids_list: list[list[int]],
        target_ids_list: list[list[int]],
        pad_id: int,
    ) -> torch.Tensor:
        device = self.prefix_embd.device
        bsz = len(prompt_ids_list)
        seqs = [p + t for p, t in zip(prompt_ids_list, target_ids_list)]
        max_len = max(len(s) for s in seqs)

        inp_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        labels = torch.full((bsz, self.n_prefix + max_len), -100, dtype=torch.long, device=device)
        attn_mask = torch.zeros((bsz, self.n_prefix + max_len), dtype=torch.long, device=device)

        for i, (p, t) in enumerate(zip(prompt_ids_list, target_ids_list)):
            tot = len(p) + len(t)
            inp_ids[i, :tot] = torch.tensor(p + t, dtype=torch.long, device=device)
            attn_mask[i, : self.n_prefix + tot] = 1
            # Next-token prediction: token at index (n_prefix + len(p) - 1 + j) predicts t[j]
            start_pred = self.n_prefix + len(p) - 1
            for j, tid in enumerate(t):
                labels[i, start_pred + j] = tid

        with torch.no_grad():
            tok_emb = frozen_model.model.embed_tokens(inp_ids)  # [B, L, D]

        pref = self.prefix_embd.to(tok_emb.dtype).unsqueeze(0).expand(bsz, -1, -1)
        full_emb = torch.cat([pref, tok_emb], dim=1)
        out = frozen_model.model(inputs_embeds=full_emb, attention_mask=attn_mask)
        h = out.last_hidden_state  # [B, n_prefix+L, D] bf16

        # Gather supervised positions FIRST before calling lm_head (saves >2.5 GiB VRAM!)
        mask = labels != -100
        h_sup_bf16 = h[mask]        # [N_sup, D] bf16
        with torch.no_grad():
            z0_sup = frozen_model.lm_head(h_sup_bf16).float()  # [N_sup, V]
        h_sup = h_sup_bf16.float()  # [N_sup, D]
        y_sup = labels[mask]        # [N_sup]

        proj = h_sup @ self.head_A              # [N_sup, r]
        delta = proj @ self.head_V.T + self.head_b  # [N_sup, |S|]
        z_sup = z0_sup.clone()
        z_sup[:, self.active_ids] = z_sup[:, self.active_ids] + delta
        return F.cross_entropy(z_sup, y_sup)

    def to_cartridge(self, name: str, desc: str, restrict_to_active: bool = False) -> CapabilityCartridge:
        return CapabilityCartridge(
            name=name,
            description=desc,
            base_model="Qwen/Qwen2.5-1.5B-Instruct (GGUF Q4_K_M compatible)",
            n_embd=int(self.prefix_embd.shape[1]),
            n_embd_out=int(self.head_A.shape[0]),
            prefix_embd=self.prefix_embd.detach().float().cpu().numpy(),
            active_token_ids=self.active_ids.detach().cpu().numpy().astype(np.int32),
            head_A=self.head_A.detach().float().cpu().numpy(),
            head_V=self.head_V.detach().float().cpu().numpy(),
            head_b=self.head_b.detach().float().cpu().numpy(),
            restrict_to_active=restrict_to_active,
        )


class LinearWithLoRA(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.randn(rank, base.in_features, device=device, dtype=torch.float32) * (1.0 / np.sqrt(base.in_features)))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        dx = (x.float() @ self.lora_A.T @ self.lora_B.T) * self.scale
        return y + dx.to(y.dtype)


def attach_internal_lora(model: AutoModelForCausalLM, layer_indices: list[int], rank: int = 8, alpha: float = 16.0) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for li in layer_indices:
        attn = model.model.layers[li].self_attn
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            wrapped = LinearWithLoRA(getattr(attn, attr), rank=rank, alpha=alpha)
            setattr(attn, attr, wrapped)
            params.extend([wrapped.lora_A, wrapped.lora_B])
    return params


def collect_lora_gguf_tensors(model: AutoModelForCausalLM, layer_indices: list[int]) -> dict[str, np.ndarray]:
    mapping = {
        "q_proj": "attn_q",
        "k_proj": "attn_k",
        "v_proj": "attn_v",
        "o_proj": "attn_output",
    }
    tensors: dict[str, np.ndarray] = {}
    for li in layer_indices:
        attn = model.model.layers[li].self_attn
        for py_name, gg_name in mapping.items():
            mod: LinearWithLoRA = getattr(attn, py_name)
            tensors[f"blk.{li}.{gg_name}.weight.lora_a"] = mod.lora_A.detach().float().cpu().numpy()
            tensors[f"blk.{li}.{gg_name}.weight.lora_b"] = mod.lora_B.detach().float().cpu().numpy()
    return tensors


def collect_active_vocab(tok: AutoTokenizer, pairs: list[tuple[str, str]], eos_id: int) -> list[int]:
    ids = {eos_id}
    for _p, t in pairs:
        for tid in tok.encode(t, add_special_tokens=False):
            ids.add(tid)
    return sorted(ids)


def train_cartridge_for_task(
    name: str,
    desc: str,
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    train_pairs: list[tuple[str, str]],
    eos_id: int,
    n_prefix: int = 4,
    rank_h: int = 4,
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 1.5e-2,
    seed: int = 101,
) -> CapabilityCartridge:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    active_ids = collect_active_vocab(tok, train_pairs, eos_id)
    path_mod = TorchCapabilityPath(
        n_embd=model.config.hidden_size,
        n_embd_out=model.config.hidden_size,
        active_token_ids=active_ids,
        n_prefix=n_prefix,
        rank_h=rank_h,
    ).to("cuda")

    opt = torch.optim.AdamW(path_mod.parameters(), lr=lr, weight_decay=1e-4)
    encoded = [
        (tok.encode(p, add_special_tokens=False), tok.encode(t, add_special_tokens=False) + [eos_id])
        for p, t in train_pairs
    ]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    t0 = time.perf_counter()
    for ep in range(epochs):
        rng.shuffle(encoded)
        losses = []
        for i in range(0, len(encoded), batch_size):
            batch = encoded[i : i + batch_size]
            opt.zero_grad()
            loss = path_mod.forward_loss(model, [ b[0] for b in batch ], [ b[1] for b in batch ], pad_id)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
    dt = time.perf_counter() - t0
    print(f"  [Cartridge {name}] params={path_mod.to_cartridge(name, desc).num_parameters:,} | active_vocab={len(active_ids)} | final_loss={np.mean(losses):.4f} | {dt:.1f}s")
    return path_mod.to_cartridge(name, desc, restrict_to_active=False)


def train_lora_epoch_stage(
    task_name: str,
    model: AutoModelForCausalLM,
    lora_params: list[nn.Parameter],
    tok: AutoTokenizer,
    train_pairs: list[tuple[str, str]],
    eos_id: int,
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 1e-3,
    seed: int = 101,
) -> None:
    rng = random.Random(seed)
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=1e-4)
    encoded = [
        (tok.encode(p, add_special_tokens=False), tok.encode(t, add_special_tokens=False) + [eos_id])
        for p, t in train_pairs
    ]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    t0 = time.perf_counter()
    for _ep in range(epochs):
        rng.shuffle(encoded)
        losses = []
        for i in range(0, len(encoded), batch_size):
            batch = encoded[i : i + batch_size]
            bsz = len(batch)
            seqs = [p + t for p, t in batch]
            max_len = max(len(s) for s in seqs)
            inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device="cuda")
            lbl = torch.full((bsz, max_len), -100, dtype=torch.long, device="cuda")
            msk = torch.zeros((bsz, max_len), dtype=torch.long, device="cuda")
            for r, (p, t) in enumerate(batch):
                tot = len(p) + len(t)
                inp[r, :tot] = torch.tensor(p + t, dtype=torch.long, device="cuda")
                msk[r, :tot] = 1
                for j, tid in enumerate(t):
                    lbl[r, len(p) - 1 + j] = tid
            opt.zero_grad()
            out = model.model(input_ids=inp, attention_mask=msk)
            sup = lbl != -100
            logits_sup = model.lm_head(out.last_hidden_state[sup]).float()
            loss = F.cross_entropy(logits_sup, lbl[sup])
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
    print(f"  [Seq-LoRA stage {task_name}] final_loss={np.mean(losses):.4f} | {time.perf_counter()-t0:.1f}s")


def eval_suite_in_llamacpp(
    eng: GGUFModelEngine,
    t1_test: list[tuple[str, str]],
    t2_test: list[tuple[str, str]],
    t3_test: list[tuple[str, str]],
    cartridges: tuple[CapabilityCartridge | None, CapabilityCartridge | None, CapabilityCartridge | None] = (None, None, None),
) -> dict:
    c1, c2, c3 = cartridges
    h1 = sum(
        eval_task1_json_iot(generate_with_cartridge(eng, p, cartridge=c1, max_new_tokens=32)[0], g)
        for p, g in t1_test
    )
    h2 = sum(
        generate_with_cartridge(eng, p, cartridge=c2, max_new_tokens=12)[0].strip() == g.strip()
        for p, g in t2_test
    )
    h3 = sum(
        generate_with_cartridge(eng, p, cartridge=c3, max_new_tokens=8)[0].strip() == g.strip()
        for p, g in t3_test
    )
    return {
        "T1_json_iot": round(h1 / len(t1_test), 4),
        "T2_incident_route": round(h2 / len(t2_test), 4),
        "T3_symbolic_ops": round(h3 / len(t3_test), 4),
        "mean_3task": round((h1 / len(t1_test) + h2 / len(t2_test) + h3 / len(t3_test)) / 3.0, 4),
    }


def main() -> None:
    CART_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    gguf_sha_before = sha256_file(GGUF_PATH)
    print(f"Base 4-bit GGUF SHA-256 (before): {gguf_sha_before}")

    t1_train, t1_test = build_task1_json_iot(101)
    t2_train, t2_test = build_task2_incident_triage(202)
    t3_train, t3_test = build_task3_symbolic_ops(303)
    native_probes = build_native_probes()

    tok = AutoTokenizer.from_pretrained(HF_SOURCE)
    eos_id = 151645  # <|im_end|>

    print("\n=== Phase 1: Training 3 Independent Append-Only Cartridges on Frozen Qwen2.5-1.5B ===")
    model = AutoModelForCausalLM.from_pretrained(
        HF_SOURCE,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to("cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)

    cart1 = train_cartridge_for_task("T1_json_iot", "IoT natural language -> strict compact JSON compiler", model, tok, t1_train, eos_id, n_prefix=4, rank_h=4, epochs=8, batch_size=8, lr=1.5e-2, seed=101)
    torch.cuda.empty_cache()
    cart2 = train_cartridge_for_task("T2_incident_route", "Production alert -> 6-class incident routing tag", model, tok, t2_train, eos_id, n_prefix=4, rank_h=4, epochs=8, batch_size=8, lr=1.5e-2, seed=202)
    torch.cuda.empty_cache()
    cart3 = train_cartridge_for_task("T3_symbolic_ops", "Unseen @/#/$ symbolic operators on held-out pairs", model, tok, t3_train, eos_id, n_prefix=6, rank_h=6, epochs=10, batch_size=16, lr=1.2e-2, seed=303)
    torch.cuda.empty_cache()

    for cart in (cart1, cart2, cart3):
        cart.metadata = {
            "base_gguf_sha256": gguf_sha_before,
            "llama_cpp_build": "b13030",
            "format_revision": "1-checksummed",
        }
    c1_bytes = cart1.save(CART_DIR / "T1_json_iot.ggcart")
    c2_bytes = cart2.save(CART_DIR / "T2_incident_route.ggcart")
    c3_bytes = cart3.save(CART_DIR / "T3_symbolic_ops.ggcart")
    print(f"Saved .ggcart files: T1={c1_bytes:,} B ({c1_bytes/1024:.1f} KB), T2={c2_bytes:,} B ({c2_bytes/1024:.1f} KB), T3={c3_bytes:,} B ({c3_bytes/1024:.1f} KB)")

    # The comparator is attached to a freshly loaded model instance. The frozen
    # computation used to train the cartridges never contains LoRA modules.
    del model
    torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(
        HF_SOURCE,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to("cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)

    print("\n=== Phase 2: Training Isolated Sequential Shared Internal LoRA Comparator (rank-8 across layers 20..27) ===")
    lora_layers = list(range(20, 28))
    lora_alpha = 16.0
    lora_params = attach_internal_lora(model, lora_layers, rank=8, alpha=lora_alpha)
    lora_param_count = sum(p.numel() for p in lora_params)
    print(f"  Sequential internal LoRA trainable parameters: {lora_param_count:,}")

    train_lora_epoch_stage("Stage1_T1", model, lora_params, tok, t1_train, eos_id, epochs=8, batch_size=8, lr=1e-3, seed=101)
    torch.cuda.empty_cache()
    lora_s1_bytes = export_qwen2_lora_to_gguf(OUT_DIR / "lora_after_T1.gguf", collect_lora_gguf_tensors(model, lora_layers), lora_alpha=lora_alpha)

    train_lora_epoch_stage("Stage2_T2", model, lora_params, tok, t2_train, eos_id, epochs=8, batch_size=8, lr=1e-3, seed=202)
    torch.cuda.empty_cache()
    lora_s2_bytes = export_qwen2_lora_to_gguf(OUT_DIR / "lora_after_T2.gguf", collect_lora_gguf_tensors(model, lora_layers), lora_alpha=lora_alpha)

    train_lora_epoch_stage("Stage3_T3", model, lora_params, tok, t3_train, eos_id, epochs=10, batch_size=16, lr=1e-3, seed=303)
    torch.cuda.empty_cache()
    lora_s3_bytes = export_qwen2_lora_to_gguf(OUT_DIR / "lora_after_T3_final.gguf", collect_lora_gguf_tensors(model, lora_layers), lora_alpha=lora_alpha)
    print(f"Exported GGUF LoRA adapter: {lora_s3_bytes:,} B ({lora_s3_bytes/1024:.1f} KB)")

    del model
    torch.cuda.empty_cache()

    print("\n=== Phase 3: Live Continual Evaluation Inside Official `llama.cpp` (`Q4_K_M.gguf` on RTX 4060 Ti Vulkan) ===")
    rt = LlamaCppRuntime(BIN_DIR, quiet=True)
    eng = GGUFModelEngine(rt, GGUF_PATH, n_gpu_layers=-1)

    # 3A. Record original untouched native Q4_K_M outputs & logits
    base_native = [generate_with_cartridge(eng, p, cartridge=None, max_new_tokens=20) for p in native_probes]

    # 3B. Zero-shot Q4_K_M
    res_zeroshot = eval_suite_in_llamacpp(eng, t1_test, t2_test, t3_test, (None, None, None))
    print("  Zero-shot Q4_K_M          :", res_zeroshot)

    # 3C. Reload .ggcart files from disk and benchmark hot-swap latency + accuracy
    t_swap0 = time.perf_counter()
    c1_disk = CapabilityCartridge.load(CART_DIR / "T1_json_iot.ggcart")
    c2_disk = CapabilityCartridge.load(CART_DIR / "T2_incident_route.ggcart")
    c3_disk = CapabilityCartridge.load(CART_DIR / "T3_symbolic_ops.ggcart")
    disk_load_ms = (time.perf_counter() - t_swap0) * 1000.0 / 3.0

    # Verify T1 output before and after using T2 & T3 cartridges (exact invariance)
    sample_t1_before = generate_with_cartridge(eng, t1_test[0][0], cartridge=c1_disk, max_new_tokens=32)
    res_cartridges = eval_suite_in_llamacpp(eng, t1_test, t2_test, t3_test, (c1_disk, c2_disk, c3_disk))
    sample_t1_after = generate_with_cartridge(eng, t1_test[0][0], cartridge=c1_disk, max_new_tokens=32)
    t1_path_max_drift = float(np.max(np.abs(sample_t1_after[2] - sample_t1_before[2])))
    print("  Append-Only .ggcart Bank  :", res_cartridges, f"| prior-path drift={t1_path_max_drift}")

    # Verify native retention when unplugged after running all cartridges
    unplugged_native = [generate_with_cartridge(eng, p, cartridge=None, max_new_tokens=20) for p in native_probes]
    cart_native_exact = sum(u[1] == b[1] for u, b in zip(unplugged_native, base_native)) / len(native_probes)
    cart_native_max_drift = max(float(np.max(np.abs(u[2] - b[2]))) for u, b in zip(unplugged_native, base_native))

    # Measure tok/s for Native vs Cartridge vs GGUF LoRA inside llama.cpp
    speed_prompt = native_probes[4]
    generate_with_cartridge(eng, speed_prompt, cartridge=None, max_new_tokens=8)
    ts0 = time.perf_counter()
    _, s_ids_base, _ = generate_with_cartridge(eng, speed_prompt, cartridge=None, max_new_tokens=32)
    tps_native = len(s_ids_base) / (time.perf_counter() - ts0)

    ts0 = time.perf_counter()
    _, s_ids_cart, _ = generate_with_cartridge(eng, t1_test[0][0], cartridge=c1_disk, max_new_tokens=32)
    tps_cart = len(s_ids_cart) / (time.perf_counter() - ts0)

    # 3D. Evaluate Sequential Shared LoRA stages inside llama.cpp (`llama_adapter_lora_init`)
    lora_stage_results = {}
    for label, lfile in [
        ("after_T1", OUT_DIR / "lora_after_T1.gguf"),
        ("after_T2", OUT_DIR / "lora_after_T2.gguf"),
        ("after_T3_final", OUT_DIR / "lora_after_T3_final.gguf"),
    ]:
        t_l0 = time.perf_counter()
        lptr = eng.load_lora(lfile)
        eng.set_lora(lptr, scale=1.0)
        lora_load_ms = (time.perf_counter() - t_l0) * 1000.0
        r = eval_suite_in_llamacpp(eng, t1_test, t2_test, t3_test, (None, None, None))
        lora_stage_results[label] = r
        print(f"  Seq-LoRA ({label:14s}):", r)
        if label == "after_T3_final":
            ts0 = time.perf_counter()
            _, s_ids_lora, _ = generate_with_cartridge(eng, speed_prompt, cartridge=None, max_new_tokens=32)
            tps_lora = len(s_ids_lora) / (time.perf_counter() - ts0)

            lora_native = [generate_with_cartridge(eng, p, cartridge=None, max_new_tokens=20) for p in native_probes]
            lora_native_exact = sum(u[1] == b[1] for u, b in zip(lora_native, base_native)) / len(native_probes)
            lora_native_max_drift = max(float(np.max(np.abs(u[2] - b[2]))) for u, b in zip(lora_native, base_native))
        eng.set_lora(None)
        eng.free_lora(lptr)

    # Collect qualitative side-by-side examples
    examples = {}
    for tname, sample_pair, cart_obj, mtok in [
        ("T1_json_iot", t1_test[1], c1_disk, 32),
        ("T2_incident_route", t2_test[1], c2_disk, 12),
        ("T3_symbolic_ops", t3_test[1], c3_disk, 8),
    ]:
        z_out = generate_with_cartridge(eng, sample_pair[0], cartridge=None, max_new_tokens=mtok)[0]
        c_out = generate_with_cartridge(eng, sample_pair[0], cartridge=cart_obj, max_new_tokens=mtok)[0]
        lptr = eng.load_lora(OUT_DIR / "lora_after_T3_final.gguf")
        eng.set_lora(lptr, scale=1.0)
        l_out = generate_with_cartridge(eng, sample_pair[0], cartridge=None, max_new_tokens=mtok)[0]
        eng.set_lora(None)
        eng.free_lora(lptr)
        examples[tname] = {
            "prompt": sample_pair[0],
            "gold": sample_pair[1],
            "zeroshot_q4_k_m": z_out,
            "ggcart_plugged": c_out,
            "seq_lora_final": l_out,
        }

    eng.close()
    gguf_sha_after = sha256_file(GGUF_PATH)

    total_cart_bytes = c1_bytes + c2_bytes + c3_bytes
    total_cart_params = c1_disk.num_parameters + c2_disk.num_parameters + c3_disk.num_parameters

    summary = {
        "engine": "ggml-org/llama.cpp b13030 (Vulkan RTX 4060 Ti)",
        "base_gguf": "qwen2.5-1.5b-instruct-q4_k_m.gguf (1,065.6 MiB)",
        "gguf_sha256_before": gguf_sha_before,
        "gguf_sha256_after": gguf_sha_after,
        "gguf_sha256_identical": gguf_sha_before == gguf_sha_after,
        "storage_and_params": {
            "cartridges": {
                "T1_bytes": c1_bytes,
                "T2_bytes": c2_bytes,
                "T3_bytes": c3_bytes,
                "total_bank_bytes": total_cart_bytes,
                "total_bank_kb": round(total_cart_bytes / 1024.0, 2),
                "total_bank_params": total_cart_params,
            },
            "sequential_lora": {
                "gguf_bytes": lora_s3_bytes,
                "gguf_kb": round(lora_s3_bytes / 1024.0, 2),
                "trainable_params": lora_param_count,
                "size_ratio_vs_single_cart": round(lora_s3_bytes / ((c1_bytes + c2_bytes + c3_bytes) / 3.0), 2),
                "size_ratio_vs_full_bank": round(lora_s3_bytes / total_cart_bytes, 2),
                "param_ratio_vs_full_bank": round(lora_param_count / total_cart_params, 2),
            },
        },
        "accuracy_in_llamacpp_q4_k_m": {
            "zeroshot": res_zeroshot,
            "append_only_ggcart_bank": res_cartridges,
            "sequential_lora_trajectory": lora_stage_results,
        },
        "invariance_and_native_retention": {
            "ggcart_prior_path_max_logit_drift": t1_path_max_drift,
            "ggcart_unplugged_native_exact_match": round(cart_native_exact, 4),
            "ggcart_unplugged_native_max_logit_drift": cart_native_max_drift,
            "seq_lora_final_native_exact_match": round(lora_native_exact, 4),
            "seq_lora_final_native_max_logit_drift": round(lora_native_max_drift, 4),
        },
        "runtime_speed_in_llamacpp": {
            "matched_benchmark_file": "runtime_benchmark_matched.json",
            "legacy_single_run_measurement": {
                "status": "superseded_by_matched_benchmark",
                "native_q4_tok_per_sec": round(tps_native, 1),
                "ggcart_tok_per_sec": round(tps_cart, 1),
                "lora_gguf_tok_per_sec": round(tps_lora, 1),
                "ggcart_disk_load_ms": round(disk_load_ms, 3),
                "lora_gguf_load_attach_ms": round(lora_load_ms, 2),
            },
        },
        "side_by_side_examples": examples,
    }

    out_json = OUT_DIR / "benchmark_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALL DONE! Summary written to {out_json} ===")
    print(json.dumps(summary["accuracy_in_llamacpp_q4_k_m"], indent=2))
    print(json.dumps(summary["invariance_and_native_retention"], indent=2))
    print(json.dumps(summary["runtime_speed_in_llamacpp"], indent=2))


if __name__ == "__main__":
    main()
