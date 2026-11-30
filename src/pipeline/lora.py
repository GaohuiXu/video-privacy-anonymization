"""手写的 LoRA：给冻结的线性层旁路加一个低秩增量 ΔW = (alpha / rank)·B·A，只训练 A、B（E2.R）。

照 ReGenHuman（p.16）与 DiffSynth-Studio 的默认：
  rank 32，alpha = rank（缩放系数 1）；A（lora_down）按 Kaiming 均匀分布初始化，B（lora_up）初始化为 0——
  刚加上时 ΔW = 0，模型输出与原模型完全相同，训练从原模型出发。
  加在 VACE 每个 Context Adapter 块（transformer.vace_blocks）的 q、k、v、o 与前馈两层上：论文写的是
  {q, k, v, o, ffn0, ffn2}，DiffSynth 按名字后缀匹配，自注意力和交叉注意力的 q、k、v、o 都会命中，
  对应 diffusers 里的 attn1.* / attn2.* 与 ffn.net.0.proj / ffn.net.2。
"""
import math

import torch
from torch import nn

TARGETS = ["attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0",
           "attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0",
           "ffn.net.0.proj", "ffn.net.2"]


class LoRALinear(nn.Module):
    """base(x) + (alpha / rank)·up(down(x))；base 冻结，只有 down、up 可训练（保持 fp32，前向时跟随 x 的精度）。"""

    def __init__(self, base, rank=32, alpha=32.0):
        super().__init__()
        self.base = base
        self.lora_down = nn.Linear(base.in_features, rank, bias=False)
        self.lora_up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.lora_up(self.lora_down(x)) * self.scale


def _get(module, dotted):
    for part in dotted.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def _set(module, dotted, value):
    parent, _, last = dotted.rpartition(".")
    parent = _get(module, parent) if parent else module
    if last.isdigit():
        parent[int(last)] = value
    else:
        setattr(parent, last, value)


def inject(transformer, rank=32, alpha=32.0):
    """给 transformer.vace_blocks 每一块的目标层换上 LoRALinear → {"vace_blocks.<i>.<层名>": LoRALinear}。"""
    added = {}
    for bi, block in enumerate(transformer.vace_blocks):
        for name in TARGETS:
            base = _get(block, name)
            assert isinstance(base, nn.Linear), name
            lora = LoRALinear(base, rank, alpha).to(base.weight.device)
            _set(block, name, lora)
            added[f"vace_blocks.{bi}.{name}"] = lora
    return added


def lora_parameters(added):
    return [p for m in added.values() for p in (m.lora_down.weight, m.lora_up.weight)]


def lora_state_dict(added):
    """只存 LoRA 的 A、B（fp32）；另存 scale，推理合并时用。"""
    state = {}
    for key, m in added.items():
        state[f"{key}.lora_down"] = m.lora_down.weight.detach().float().cpu()
        state[f"{key}.lora_up"] = m.lora_up.weight.detach().float().cpu()
    state["scale"] = torch.tensor(next(iter(added.values())).scale)
    return state


def load_lora(added, state):
    for key, m in added.items():
        m.lora_down.weight.data.copy_(state[f"{key}.lora_down"])
        m.lora_up.weight.data.copy_(state[f"{key}.lora_up"])


@torch.no_grad()
def merge_into(transformer, state):
    """推理用：把增量直接加进原权重（W ← W + scale·B·A），模型结构不变，速度与原模型相同。"""
    scale = float(state["scale"])
    for key in sorted({k.rsplit(".", 1)[0] for k in state if k != "scale"}):
        base = _get(transformer, key)
        delta = (state[f"{key}.lora_up"].float() @ state[f"{key}.lora_down"].float()) * scale
        base.weight.data += delta.to(device=base.weight.device, dtype=base.weight.dtype)
