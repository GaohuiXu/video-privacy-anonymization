# 相关工作（只留影响决策的事实）

- **ReGenHuman（arXiv 2606.14972）**：Wan2.1-VACE-1.3B + LoRA（rank 32，只训条件适配块），StructHuman/StructAll 条件，HOIGen-1M 7,500 段；换衣再识别（CSCI-V）mAP 2.5（近似随机），但文字相似度 0.36 未清零；作者承认文字提示是开放通道、骨架保留步态。
- **骨架的身份性**：NTU60 3D 骨架（40 人）仅凭骨架序列再识别 top-1 约 80%（Moon et al., AAAI'23）。
- **只处理人脸不够**：换衣场景全身再识别 mAP 仍 70–90（ReGenHuman 表 2）。
- **条件密度与可识别性同向**：CelebA 闭集约 100 人，攻击者配对训练后，深度 66% / 边缘 64% / 分割 22%（Lorenz et al., ICCVW'25）。
- **弱攻击者会高估匿名化**：评测必须写明攻击者是否看衣着（Hanisch et al., PoPETs'24）。
- **步态/体型**：骨长归一化、体型参数清零对步态识别基本无效（Weiß et al., Sensors 2026）。
- **加速工具对 VACE 的覆盖（11-16 核查）**：diffusers 0.40 的 FirstBlock / MagCache 只压主干块，不压 15 个 VACE 块；TaylorSeer 默认在 Wan 上不生效，FasterCache 报错；PAB 是唯一覆盖 VACE 的。Wan2.1 的 1.3B 蒸馏权重都接不上 VACE，CausVid 为非商用许可。详见 `design/2026-11-16_第三阶段调研汇总.md`。

详细调研（不随仓库迁移）见 `PATHS.md` 的"历史位置"。
