"""Unified Flagship Wan2.1-VACE-14B-LightX2V Inference Engine.

Core engineering invariants (do NOT break):
  1. Frozen FP8 e4m3fn base + lossless bypass bf16 LoRA (NEVER merge into base and re-quantize to FP8!).
  2. SageAttention 2.2 + optional torch.compile(mode="default", dynamic=True).
  3. Timestep-gated LoRA schedule: front [0.75, 0.75, 0, 0], three_quarter_back [0.85, 0.85, 0, 0],
     full_back [1.0, 1.0, 0, 0] — final 2 steps MUST stay at 0.0 to preserve LightX2V sharpness.
  4. 480p area cap (gen_size_480p) + AutoencoderKLWan tiling/slicing + per-window CUDA cache flush (<= 21.5 GiB).
  5. Skeleton-only view-mode classification (zero pixel access) + monochrome/low-saturation domain matching.
"""
import gc
import hashlib
import json
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from pipeline import lora as L
from pipeline.paths import DEFAULT_13B_LORA, DEFAULT_14B_LORA, VACE_13B_DIR, VACE_14B_DIR, VACE_14B_FP8
from pipeline.video_io import gen_size_480p, to_orig_bgr
from pipeline.wholebody_pose import estimate_shoulder_torso_ratio

BACKVIEW_PREFIX = (
    "Viewed from behind, rear back view of a person facing away from the camera, "
    "back of head and shoulders visible, face not visible. "
)
THREE_QUARTER_BACK_PREFIX = (
    "Three-quarter rear view of a person turned away from the camera, "
    "mostly back and side of head and shoulders visible. "
)


def prompt_prefix_for_view_mode(view_mode: str) -> str:
    if view_mode == "full_back":
        return BACKVIEW_PREFIX
    if view_mode == "three_quarter_back":
        return THREE_QUARTER_BACK_PREFIX
    return ""


def detect_view_mode(kpts_seq, scs_seq, thresh: float = 0.35) -> Tuple[str, float]:
    """Classify subject orientation purely from skeleton geometry: front / three_quarter_back / full_back."""
    vals = []
    hip_rev_list = []
    for kp, sc in zip(kpts_seq, scs_seq):
        if kp is None or len(kp) == 0:
            continue
        kp_arr = np.asarray(kp, dtype=np.float32)
        sc_arr = np.asarray(sc, dtype=np.float32)
        k0, s0 = (kp_arr[0], sc_arr[0]) if kp_arr.ndim == 3 else (kp_arr, sc_arr)
        if s0[5] >= 0.30 and s0[6] >= 0.30 and (s0[11] >= 0.30 or s0[12] >= 0.30):
            sh_dx = float(k0[6, 0] - k0[5, 0])
            sh_mid = (k0[5] + k0[6]) / 2.0
            hp_pts = [k0[j] for j in (11, 12) if s0[j] >= 0.30]
            hp_mid = np.mean(hp_pts, axis=0)
            th = max(10.0, float(np.linalg.norm(sh_mid - hp_mid)))
            arm_lens = [
                float(np.linalg.norm(k0[a] - k0[b]))
                for a, b in ((5, 7), (6, 8))
                if s0[a] >= 0.30 and s0[b] >= 0.30
            ]
            arm_len = max(arm_lens) if arm_lens else 0.0
            eff_th = max(th, 1.55 * arm_len) if arm_len > 8.0 else th
            vals.append(sh_dx / eff_th)
            if s0[11] >= 0.30 and s0[12] >= 0.30:
                hip_rev_list.append(1.0 if (k0[12, 0] > k0[11, 0]) else 0.0)
    if not vals:
        return "front", 0.0
    med_r = float(np.median(vals))
    hip_rev = float(np.mean(hip_rev_list)) if hip_rev_list else 0.0
    hip_ok = (hip_rev >= 0.50) if hip_rev_list else True
    if med_r >= thresh and hip_ok:
        return "full_back", round(med_r, 3)
    if 0.245 <= med_r < thresh and hip_rev >= 0.90:
        return "three_quarter_back", round(med_r, 3)
    return "front", round(med_r, 3)


def detect_back_view(kpts_seq, scs_seq, thresh: float = 0.35) -> Tuple[bool, float]:
    vm, med_r = detect_view_mode(kpts_seq, scs_seq, thresh=thresh)
    return bool(vm != "front"), med_r


def estimate_video_build(kpts_seq, scs_seq, lo: float = 0.40, hi: float = 0.56) -> Tuple[str, Optional[float]]:
    """Calibrated video-domain body-build bucketing (<0.40 slim / 0.40-0.56 medium / >=0.56 broad)."""
    st = estimate_shoulder_torso_ratio(kpts_seq, scs_seq)
    if st is None:
        return "medium", None
    if st < lo:
        return "slim", round(float(st), 3)
    if st >= hi:
        return "broad", round(float(st), 3)
    return "medium", round(float(st), 3)


def match_color_domain(gen_bgr: np.ndarray, orig_bgr: np.ndarray, mask_bool: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Adaptive monochrome/low-saturation domain matching (e.g., grayscale robot fisheye cameras)."""
    bg_mask = ~mask_bool
    if bg_mask.sum() < 200 or mask_bool.sum() < 50:
        return gen_bgr, False
    orig_hsv = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2HSV)
    bg_sat = float(orig_hsv[:, :, 1][bg_mask].mean())
    if bg_sat >= 10.0:
        return gen_bgr, False

    gen_hsv = cv2.cvtColor(gen_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    m_f = cv2.GaussianBlur(mask_bool.astype(np.float32), (11, 11), 3.0)
    if bg_sat < 3.0:
        gen_hsv[:, :, 1] = 0.0
    else:
        sat_ratio = min(1.0, bg_sat / 10.0) * 0.35
        gen_hsv[:, :, 1] = gen_hsv[:, :, 1] * (1.0 - m_f) + (gen_hsv[:, :, 1] * sat_ratio) * m_f

    bg_v_mean = float(orig_hsv[:, :, 2][bg_mask].mean())
    fg_v = gen_hsv[:, :, 2][mask_bool]
    if fg_v.size > 50:
        shift_v = np.clip((bg_v_mean - float(fg_v.mean())) * 0.25, -22.0, 22.0)
        gen_hsv[:, :, 2] = np.clip(gen_hsv[:, :, 2] + shift_v * m_f, 0, 255)
    out = cv2.cvtColor(gen_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return out, True


class Flagship14BEngine:
    """Single-GPU (RTX 4090 24 GB) Wan2.1-VACE-14B-LightX2V inference engine with lossless bf16 LoRA & gating."""

    def __init__(self, lora_ckpt: Optional[str] = DEFAULT_14B_LORA, use_compile: bool = True):
        self.lora_ckpt = lora_ckpt
        self.use_compile = use_compile
        self.pipe = None
        self.added = {}
        self.base_scale = 1.0
        self._compiled = False

    def encode_prompts_cached(self, prompts_dict: Dict[str, str], cache_path: Optional[str] = None) -> Dict[str, torch.Tensor]:
        """Encode prompts with UMT5 (skips loading 11.4 GB text encoder on full cache hit) and persist SHA-256 hashes."""
        from transformers import AutoTokenizer, UMT5EncoderModel

        cached_embeds: Dict[str, torch.Tensor] = {}
        cached_hashes: Dict[str, str] = {}
        hash_path = f"{cache_path}.hashes.json" if cache_path else None

        if cache_path and os.path.exists(cache_path):
            loaded = torch.load(cache_path, map_location="cpu")
            if isinstance(loaded, dict) and "embeds" in loaded and isinstance(loaded["embeds"], dict):
                cached_embeds = dict(loaded["embeds"])
            elif isinstance(loaded, dict):
                cached_embeds = dict(loaded)
        if hash_path and os.path.exists(hash_path):
            with open(hash_path, encoding="utf-8") as f:
                cached_hashes = json.load(f)

        pe_map: Dict[str, torch.Tensor] = {}
        missing: Dict[str, str] = {}
        for k, txt in prompts_dict.items():
            txt_hash = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            if k in cached_embeds and (not cached_hashes or cached_hashes.get(k) == txt_hash):
                pe_map[k] = cached_embeds[k].to(torch.bfloat16).cpu()
            else:
                missing[k] = txt

        if missing:
            te_dir = (
                VACE_14B_DIR
                if os.path.isfile(os.path.join(VACE_14B_DIR, "text_encoder", "config.json"))
                and os.path.isfile(os.path.join(VACE_14B_DIR, "tokenizer", "tokenizer_config.json"))
                else VACE_13B_DIR
            )
            if te_dir != VACE_14B_DIR:
                print(f"[14B Engine] Using shared UMT5 tokenizer/text_encoder from {te_dir}", flush=True)
            tok = AutoTokenizer.from_pretrained(te_dir, subfolder="tokenizer")
            te = UMT5EncoderModel.from_pretrained(te_dir, subfolder="text_encoder", torch_dtype=torch.bfloat16).to("cuda").eval()
            encoded_by_text: Dict[str, torch.Tensor] = {}
            with torch.no_grad():
                for k, txt in missing.items():
                    if txt not in encoded_by_text:
                        inputs = tok(
                            [txt], padding="max_length", max_length=512, truncation=True,
                            add_special_tokens=True, return_attention_mask=True, return_tensors="pt",
                        )
                        emb = te(inputs.input_ids.to("cuda"), attention_mask=inputs.attention_mask.to("cuda")).last_hidden_state
                        seq_len = int(inputs.attention_mask.sum().item())
                        if seq_len < emb.shape[1]:
                            emb[:, seq_len:] = 0
                        encoded_by_text[txt] = emb.to(torch.bfloat16).cpu()
                    pe = encoded_by_text[txt]
                    pe_map[k] = pe
                    cached_embeds[k] = pe
                    cached_hashes[k] = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            del te, tok
            gc.collect()
            torch.cuda.empty_cache()

            if cache_path:
                os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
                tmp_pt = f"{cache_path}.tmp"
                torch.save(cached_embeds, tmp_pt)
                os.replace(tmp_pt, cache_path)
                tmp_h = f"{hash_path}.tmp"
                with open(tmp_h, "w", encoding="utf-8") as f:
                    json.dump(cached_hashes, f, ensure_ascii=False, indent=2)
                os.replace(tmp_h, hash_path)

        return pe_map

    def load_gpu_only(self):
        """Load FP8 Transformer + bypass bf16 LoRA + tiled/sliced VAE on GPU without UMT5."""
        if self.pipe is not None:
            return
        from diffusers import UniPCMultistepScheduler, WanVACEPipeline, WanVACETransformer3DModel

        transformer = WanVACETransformer3DModel.from_single_file(
            VACE_14B_FP8, config=os.path.join(VACE_14B_DIR, "transformer"), torch_dtype=torch.bfloat16
        )
        transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
        if self.lora_ckpt:
            if not os.path.exists(self.lora_ckpt):
                raise FileNotFoundError(
                    f"14B LoRA checkpoint not found: {self.lora_ckpt} "
                    f"(set LORA_14B_PATH / --lora, or pass --lora '' to intentionally disable LoRA)"
                )
            ck = torch.load(self.lora_ckpt, map_location="cpu")
            st = ck["lora"]
            rk = int(ck.get("rank") or next(v.shape[0] for k, v in st.items() if k.endswith(".lora_down")))
            self.base_scale = float(st["scale"])
            self.added = L.inject(transformer, rank=rk, alpha=self.base_scale * rk)
            L.load_lora(self.added, st)
            for m in self.added.values():
                m.lora_down.to(torch.bfloat16)
                m.lora_up.to(torch.bfloat16)
            step_v = ck.get("step")
            print(f"[14B Engine] Attached lossless bf16 LoRA ({os.path.basename(self.lora_ckpt)}, step={step_v}, rank={rk})", flush=True)

        pipe_dir = (
            VACE_14B_DIR
            if os.path.isfile(os.path.join(VACE_14B_DIR, "model_index.json"))
            and os.path.isfile(os.path.join(VACE_14B_DIR, "vae", "config.json"))
            and os.path.isfile(os.path.join(VACE_14B_DIR, "scheduler", "scheduler_config.json"))
            else VACE_13B_DIR
        )
        if pipe_dir != VACE_14B_DIR:
            print(f"[14B Engine] Using shared VAE/scheduler pipeline root from {pipe_dir}", flush=True)
        pipe = WanVACEPipeline.from_pretrained(
            pipe_dir, transformer=transformer, text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16
        )
        pipe.vae.to(torch.bfloat16)
        if hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
        if hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=5.0)
        pipe.transformer.set_attention_backend("sage")
        pipe.to("cuda")

        if self.use_compile:
            print("[14B Engine] Enabling torch.compile(mode=default, dynamic=True)...", flush=True)
            torch._dynamo.config.suppress_errors = True
            pipe.transformer = torch.compile(pipe.transformer, mode="default", dynamic=True)
            self._compiled = True

        self.pipe = pipe

    def encode_prompts_and_load_gpu(self, prompts_dict: Dict[str, str], cache_path: Optional[str] = None) -> Dict[str, torch.Tensor]:
        pe_map = self.encode_prompts_cached(prompts_dict, cache_path=cache_path)
        self.load_gpu_only()
        return pe_map

    def _set_lora_mult(self, mult: float):
        s_val = self.base_scale * mult
        for m in self.added.values():
            m.scale = s_val

    def generate_window(
        self,
        conds: List[Image.Image],
        masks: List[Image.Image],
        ref_img: Image.Image,
        prompt_embed: torch.Tensor,
        H: int,
        W: int,
        orig_w: int,
        orig_h: int,
        seed: int = 100,
        is_back_view: bool = False,
        view_mode: Optional[str] = None,
        sched: Optional[List[float]] = None,
        steps: int = 4,
        cs: float = 1.4,
        orig_frames_bgr: Optional[List[np.ndarray]] = None,
        unions: Optional[List[np.ndarray]] = None,
        auto_grayscale: bool = True,
    ) -> Tuple[List[np.ndarray], bool]:
        if view_mode is None:
            view_mode = "full_back" if is_back_view else "front"
        if view_mode not in ("front", "three_quarter_back", "full_back"):
            raise ValueError(f"Unknown view_mode: {view_mode}")
        if sched is None:
            if view_mode == "full_back":
                sched = [1.0, 1.0, 0.0, 0.0]
            elif view_mode == "three_quarter_back":
                sched = [0.85, 0.85, 0.0, 0.0]
            else:
                sched = [0.75, 0.75, 0.0, 0.0]

        def cb(_pipe, step_idx, _t, cb_kwargs):
            nxt = step_idx + 1
            if nxt < len(sched):
                self._set_lora_mult(sched[nxt])
            return cb_kwargs

        pe = prompt_embed.to("cuda", dtype=torch.bfloat16)
        if self.added:
            self._set_lora_mult(sched[0])
        for _attempt in range(2):
            try:
                if self.added:
                    self._set_lora_mult(sched[0])
                with torch.no_grad():
                    frames_rgb = self.pipe(
                        video=conds,
                        mask=masks,
                        reference_images=[ref_img],
                        prompt_embeds=pe,
                        height=H,
                        width=W,
                        num_frames=len(conds),
                        num_inference_steps=steps,
                        guidance_scale=1.0,
                        conditioning_scale=cs,
                        generator=torch.Generator("cuda").manual_seed(seed),
                        callback_on_step_end=cb if self.added else None,
                        output_type="np",
                    ).frames[0]
                break
            except torch.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if _attempt == 1:
                    raise
                print(f"[14B Engine WARN] OOM on {W}x{H}, flushed CUDA cache & retrying...", flush=True)
        del pe
        torch.cuda.empty_cache()
        out_bgrs = [to_orig_bgr(fr, orig_w, orig_h) for fr in frames_rgb]
        did_gray = False
        if auto_grayscale and orig_frames_bgr is not None and unions is not None:
            matched = []
            for gb, ob, u in zip(out_bgrs, orig_frames_bgr, unions):
                mb, dg = match_color_domain(gb, ob, u)
                matched.append(mb)
                did_gray = did_gray or dg
            out_bgrs = matched
        return out_bgrs, did_gray

    def close(self):
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
        self.added = {}
        gc.collect()
        torch.cuda.empty_cache()


__all__ = [
    "BACKVIEW_PREFIX",
    "DEFAULT_13B_LORA",
    "DEFAULT_14B_LORA",
    "THREE_QUARTER_BACK_PREFIX",
    "VACE_13B_DIR",
    "Flagship14BEngine",
    "detect_back_view",
    "detect_view_mode",
    "estimate_video_build",
    "gen_size_480p",
    "match_color_domain",
    "prompt_prefix_for_view_mode",
]
