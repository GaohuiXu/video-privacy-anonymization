"""Self-Reference Cross-Frame VACE LoRA Trainer (supports 14B NF4+FP8 hybrid & 1.3B bf16 + multi-GPU DDP).

Key features:
  1. 100% aligned with WanVACEPipeline inference protocol (frame 0 = pure-white self-reference cutout,
     frames 1..T_lat = [inactive background, reactive black+WholeBody-no-face skeleton, mask64]).
  2. Short-window curriculum (25f -> 49f).
  3. Single 24 GB GPU 14B training (--quant nf4): 40 frozen main blocks in NF4 double-quant +
     8 LoRA-targeted vace_blocks kept in native FP8 layerwise casting + save_on_cpu(pin_memory=True)
     with token cap <= 88,000 (~21.05 GiB peak VRAM).
  4. LightX2V early-step alignment (--t-mode lightx2v_early): samples {999, 937, 833}, never touching t=625.
"""
import argparse
import contextlib
import gc
import glob
import json
import math
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import lora as L
from pipeline.paths import RUNS, SELFREF_LATENTS_DIR, VACE_13B_DIR, VACE_14B_DIR, VACE_14B_FP8

MAX_TEXT = 512
SHIFT, N_TRAIN_T = 5.0, 1000
LIGHTX2V_4STEPS = [(999.0, 1.0), (937.0, 0.9376), (833.0, 0.8336), (625.0, 0.6259)]
LIGHTX2V_EARLY = [(999.0, 1.0), (937.0, 0.9376), (833.0, 0.8336)]


def init_dist():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, local_rank, world_size
    return 0, 0, 1


def flow_schedule():
    sigmas = torch.linspace(1.0, 0.0, N_TRAIN_T + 1)[:-1]
    sigmas = SHIFT * sigmas / (1.0 + (SHIFT - 1.0) * sigmas)
    timesteps = sigmas * 1000.0
    y = torch.exp(-2.0 * ((timesteps - N_TRAIN_T / 2.0) / N_TRAIN_T) ** 2)
    y = y - y.min()
    return sigmas, timesteps, y * (N_TRAIN_T / y.sum())


def quantize_linear_to_nf4_fast(module):
    import bitsandbytes as bnb
    n_q = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            with torch.device("meta"):
                q = bnb.nn.Linear4bit(
                    child.in_features, child.out_features,
                    bias=(child.bias is not None),
                    compute_dtype=torch.bfloat16,
                    compress_statistics=True,
                    quant_type="nf4",
                )
            q.weight = bnb.nn.Params4bit(
                child.weight.data.to(torch.bfloat16).cpu(),
                requires_grad=False,
                compress_statistics=True,
                quant_type="nf4",
            )
            if child.bias is not None:
                q.bias = nn.Parameter(child.bias.data.to(torch.bfloat16).cpu(), requires_grad=False)
            setattr(module, name, q)
            n_q += 1
        else:
            n_q += quantize_linear_to_nf4_fast(child)
    return n_q


def load_backbone(backbone: str, quant: str, rank: int, use_compile: bool, device: torch.device, is_main: bool):
    from diffusers import WanVACETransformer3DModel
    if backbone == "1.3b":
        model = WanVACETransformer3DModel.from_pretrained(
            os.path.join(VACE_13B_DIR, "transformer"), torch_dtype=torch.bfloat16
        ).to(device)
        model.requires_grad_(False)
        added = L.inject(model, rank=rank, alpha=float(rank))
    else:
        from diffusers.hooks import apply_layerwise_casting
        model = WanVACETransformer3DModel.from_single_file(
            VACE_14B_FP8, config=os.path.join(VACE_14B_DIR, "transformer"), torch_dtype=torch.bfloat16
        )
        model.requires_grad_(False)
        if quant == "nf4":
            n_main = quantize_linear_to_nf4_fast(model.blocks)
            for vb in model.vace_blocks:
                apply_layerwise_casting(vb, storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
            if is_main:
                print(f"  [14B NF4+FP8] Quantized {n_main} main Linear -> NF4; 8 vace_blocks -> FP8", flush=True)
        elif quant == "nf4_all":
            n_main = quantize_linear_to_nf4_fast(model.blocks)
            n_vace = quantize_linear_to_nf4_fast(model.vace_blocks)
            if is_main:
                print(f"  [14B NF4-ALL] Quantized {n_main}+{n_vace} Linear -> NF4", flush=True)
        else:
            model.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
            if is_main:
                print("  [14B FP8] Enabled full FP8 layerwise casting", flush=True)
        model.to(device)
        gc.collect()
        torch.cuda.empty_cache()
        added = L.inject(model, rank=rank, alpha=float(rank))

    params = L.lora_parameters(added)
    for p in params:
        p.data = p.data.float()
        p.requires_grad_(True)

    model.enable_gradient_checkpointing()
    if use_compile:
        if is_main:
            print("  Enabling torch.compile(mode=default, dynamic=True)...", flush=True)
        torch._dynamo.config.suppress_errors = True
        model = torch.compile(model, mode="default", dynamic=True)
    return model, added, params


def sample_timestep(t_mode: str, sigmas, timesteps, weights, gen, device):
    if t_mode == "lightx2v_early":
        u = float(torch.rand(1, generator=gen))
        if u < 0.40:
            ts_val, sig_val = 999.0, 1.0
        elif u < 0.80:
            ts_val, sig_val = 937.0, 0.9376
        else:
            ts_val, sig_val = 833.0, 0.8336
        return sig_val, torch.tensor([ts_val], device=device, dtype=torch.float32), 1.0
    if t_mode == "lightx2v":
        if float(torch.rand(1, generator=gen)) < 0.75:
            ci = int(torch.randint(0, len(LIGHTX2V_4STEPS), (1,), generator=gen))
            ts_val, sig_val = LIGHTX2V_4STEPS[ci]
        else:
            sig_val = 0.50 + 0.50 * float(torch.rand(1, generator=gen))
            ts_val = sig_val * 1000.0
        return sig_val, torch.tensor([ts_val], device=device, dtype=torch.float32), 1.0
    k = int(torch.randint(0, N_TRAIN_T, (1,), generator=gen))
    return float(sigmas[k]), timesteps[k:k + 1].to(device), float(weights[k])


def main():
    ap = argparse.ArgumentParser(description="Train Self-Reference VACE LoRA (14B NF4+FP8 or 1.3B bf16)")
    ap.add_argument("--backbone", choices=["1.3b", "14b"], default="14b")
    ap.add_argument("--quant", choices=["auto", "fp8", "nf4", "nf4_all"], default="auto")
    ap.add_argument("--t-mode", choices=["auto", "flow", "lightx2v", "lightx2v_early"], default="auto")
    ap.add_argument("--cache-dir", default=SELFREF_LATENTS_DIR)
    ap.add_argument("--out-dir", default=os.path.join(RUNS, "selfref_lora"))
    ap.add_argument("--tag", default="wan21_vace_14b_early")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--curric-steps", type=int, default=300, help="Initial steps using 25f (T_lat=7) before switching to 49f (T_lat=13)")
    ap.add_argument("--accum", type=int, default=2, help="Gradient accumulation steps per GPU")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=40)
    ap.add_argument("--cond-scale", type=float, default=None)
    ap.add_argument("--mask-weight", type=float, default=1.5)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--save-on-cpu-49f", action="store_true", default=True)
    ap.add_argument("--no-save-on-cpu-49f", dest="save_on_cpu_49f", action="store_false")
    ap.add_argument("--resume", default="")
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=20261125)
    args = ap.parse_args()

    rank_id, local_rank, world_size = init_dist()
    is_main = (rank_id == 0)
    device = torch.device(f"cuda:{local_rank}")

    quant = args.quant if args.quant != "auto" else ("nf4" if args.backbone == "14b" else "bf16")
    t_mode = args.t_mode if args.t_mode != "auto" else ("lightx2v_early" if args.backbone == "14b" else "flow")
    cond_scale = args.cond_scale if args.cond_scale is not None else (1.4 if args.backbone == "14b" else 1.0)

    save_dir = os.path.join(args.out_dir, args.tag)
    if is_main:
        os.makedirs(save_dir, exist_ok=True)
    pts = sorted(glob.glob(os.path.join(args.cache_dir, "*.pt")))
    if not pts:
        raise RuntimeError(f"No cached .pt files in {args.cache_dir}")

    if is_main:
        print(
            f"=== Self-Reference LoRA ({args.backbone}, quant={quant}, t_mode={t_mode}, cs={cond_scale}) "
            f"| world={world_size} accum={args.accum} (eff_bs={world_size*args.accum}) "
            f"| clips={len(pts)} | steps={args.steps} (curric25={args.curric_steps}) | rank={args.rank} | lr={args.lr} ===",
            flush=True,
        )

    model, added, params = load_backbone(args.backbone, quant, args.rank, args.compile, device, is_main)
    start_step = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu")
        L.load_lora(added, ck["lora"])
        start_step = int(ck.get("step", 0))
        if is_main:
            print(f"  Resumed LoRA from {args.resume} (start_step={start_step})", flush=True)

    if world_size > 1:
        for p in params:
            dist.broadcast(p.data, src=0)

    n_vace = len(model.config.vace_layers)
    n_lora = sum(p.numel() for p in params)
    if is_main:
        print(
            f"  Trainable LoRA params: {n_lora / 1e6:.2f}M across {n_vace} vace_blocks "
            f"| base VRAM={torch.cuda.memory_allocated(device)/1024**3:.2f} GiB",
            flush=True,
        )

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    sigmas, timesteps, weights = flow_schedule()
    gen = torch.Generator().manual_seed(args.seed + rank_id * 100003 + start_step * 31)

    losses = []
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats(device)

    for step in range(start_step + 1, args.steps + 1):
        if args.warmup_steps > 0 and step <= args.warmup_steps:
            lr_now = args.lr * (step / args.warmup_steps)
        else:
            prog = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
            lr_now = args.lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        t_lat_req = 7 if step <= args.curric_steps else 13
        use_cpu_save = (args.backbone == "14b" and args.save_on_cpu_49f)
        step_loss = 0.0
        t_lat = t_lat_req

        for _ in range(args.accum):
            idx = int(torch.randint(0, len(pts), (1,), generator=gen))
            it = torch.load(pts[idx], map_location=device)
            ref_lat = it["ref"].to(torch.bfloat16)
            _, _, lh, lw = ref_lat.shape
            if args.backbone == "14b":
                t_lat = max(5, min(t_lat_req, (88000 // max(1, lh * lw)) - 1))
            else:
                t_lat = t_lat_req
            tgt_lat = it["target"][:, :t_lat].to(torch.bfloat16)
            inact = it["inactive"][:, :t_lat].to(torch.bfloat16)
            react = it["reactive"][:, :t_lat].to(torch.bfloat16)
            m64 = it["mask64"][:, :t_lat].to(torch.bfloat16)

            ref_ctrl_vid = torch.cat([ref_lat, torch.zeros_like(ref_lat)], dim=0)
            vid_ctrl = torch.cat([inact, react], dim=0)
            ctrl_vid = torch.cat([ref_ctrl_vid, vid_ctrl], dim=1)
            ctrl_mask = torch.cat([torch.zeros_like(m64[:, :1]), m64], dim=1)
            control = torch.cat([ctrl_vid, ctrl_mask], dim=0).unsqueeze(0)

            x0 = torch.cat([ref_lat, tgt_lat], dim=1).float()
            text = F.pad(it["text"], (0, 0, 0, MAX_TEXT - it["text"].shape[0])).unsqueeze(0)

            sig_val, ts_tensor, w_t = sample_timestep(t_mode, sigmas, timesteps, weights, gen, device)
            noise = torch.randn(x0.shape, generator=gen).to(device)
            x_t = (1.0 - sig_val) * x0 + sig_val * noise

            scale_vec = torch.full((n_vace,), cond_scale, device=device, dtype=torch.bfloat16)
            save_ctx = torch.autograd.graph.save_on_cpu(pin_memory=True) if use_cpu_save else contextlib.nullcontext()
            with save_ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(
                        hidden_states=x_t.unsqueeze(0).to(torch.bfloat16).requires_grad_(True),
                        timestep=ts_tensor,
                        encoder_hidden_states=text,
                        control_hidden_states=control.requires_grad_(True),
                        control_hidden_states_scale=scale_vec,
                        return_dict=False,
                    )[0]
                diff2 = (pred[:, :, 1:].float() - (noise[:, 1:] - x0[:, 1:]).unsqueeze(0)) ** 2
                m_spatial = (m64.float().mean(dim=0, keepdim=True) > 0.25).float()
                w_spatial = 1.0 + (args.mask_weight - 1.0) * m_spatial.unsqueeze(0)
                loss = (diff2 * w_spatial).mean() * w_t / args.accum
            loss.backward()
            step_loss += float(loss.item())

        if world_size > 1:
            for p in params:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            loss_t = torch.tensor([step_loss], device=device)
            dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
            step_loss = float(loss_t.item())

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(step_loss)

        if is_main and (step % 10 == 0 or step == start_step + 1 or step == args.curric_steps + 1):
            avg_l = sum(losses[-20:]) / len(losses[-20:])
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            done_s = step - start_step
            print(
                f"  step {step:5d}/{args.steps} (T_lat={t_lat:2d}, cpu_off={int(use_cpu_save)}) "
                f"| loss={avg_l:.4f} | lr={lr_now:.2e} | {(time.time()-t0)/done_s:.2f}s/step | peak={peak_gb:.2f} GiB",
                flush=True,
            )
        if is_main and (step % args.save_every == 0 or step == args.steps):
            ck_p = os.path.join(save_dir, f"step_{step:05d}.pt")
            torch.save(
                {
                    "lora": L.lora_state_dict(added),
                    "step": step,
                    "backbone": args.backbone,
                    "quant": quant,
                    "t_mode": t_mode,
                    "cond_scale": cond_scale,
                    "rank": args.rank,
                    "clips": len(pts),
                },
                ck_p,
            )
            print(f"  Saved checkpoint -> {ck_p}", flush=True)

    if is_main:
        done_s = max(1, args.steps - start_step)
        summary = {
            "backbone": args.backbone, "quant": quant, "t_mode": t_mode, "cond_scale": cond_scale,
            "world_size": world_size, "accum": args.accum, "steps": args.steps, "curric_steps": args.curric_steps,
            "rank": args.rank, "lr": args.lr, "clips": len(pts),
            "init_loss": round(losses[0], 4) if losses else None,
            "final_loss20": round(sum(losses[-20:]) / len(losses[-20:]), 4) if losses else None,
            "sec_per_step": round((time.time() - t0) / done_s, 2),
            "peak_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
        }
        with open(os.path.join(save_dir, "train_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print("DONE:", summary, flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
