# vln_train

AUV 视觉语言导航（VLN）目标模型的训练产物与代码改动。

模型基于 GR00T N1.5 / U0（`u0model`）微调，任务是：在浅海沙地场景里，根据一句语言指令
（颜色/型号/相对方位）定位指定水雷，输出航向、距离和可见性。

本仓库只包含**训练产物、改动后的训练代码和脚本**，不包含数据集和基座模型
（GR00T-N1.5-3B 需另行下载）。

---

## 目录

```
model/
  checkpoint-20000/        LoRA adapter + optimizer + trainer_state（20000 步）
  probe_heatmap.pt         纯图像热力图探针权重（训练时用于初始化 CNN 分支）
code/
  gr00t/experiment/data_config.py                AUV 数据配置（5 维 target）
  gr00t/model/action_head/flow_matching_action_head.py   bin 头 + 热力图分支
  gr00t/model/transforms.py                      ego 帧透传
  scripts/gr00t_finetune.py                      训练入口（target-only + 分支初始化）
scripts/
  launch_image_heatmap.sh   当前混合模型训练命令
  eval_target_heatmap.py    评估 bin 头 + 热力图
  eval_target_mine.py       评估 14 维 bin 头
  eval_target_pose6.py      评估 6 维位姿模型
  make_heatmap_datasets.py  生成 5 维热力图数据集
  run_eval_image_heatmap.sh 批量评估
logs/
  train_image_heatmap3.log  正式 20000 步训练日志
```

## 模型结构

- **bin 头（14 维）**：12 个航向 bin logits + 距离 + 可见性 logit，加权交叉熵 +
  距离 MSE + 可见性 BCE。
- **热力图分支**：原始 ego 帧 → 小 CNN（用 `probe_heatmap.pt` 初始化并冻结）→
  60×80 特征，用 VLM 融合特征的 FiLM 做指令条件化 → 60×80 热力图，
  soft-argmax 得到目标像素，再按 D456 内参换算方位角。
- 训练时热力图分支的 CNN 冻结（只训 FiLM），避免破坏探针的空间定位能力。

## 结果（checkpoint-20000，stride 10）

| 测试集 | 输出 | bin 准确率 | 航向 MAE | 距离 RMSE | 可见性 acc |
| --- | --- | --- | --- | --- | --- |
| test300 | bin 头 | 0.485 | 7.9° | 0.818 m | 0.922 |
| test300 | 热力图 | 0.473 | 7.4° | 0.818 m | — |
| turn_test | bin 头 | 0.552 | 6.4° | 0.693 m | 0.902 |
| turn_test | 热力图 | 0.503 | 6.0° | 0.693 m | — |

多数类基线：test300 0.266，turn_test 0.208。

## 训练

前置：

1. 克隆 `u0model`（GR00T N1.5 分支），把 `code/` 下的四个文件覆盖到对应路径；
2. 准备基座模型 `GR00T-N1.5-3B`；
3. 用 `scripts/make_heatmap_datasets.py`（配合 `tools/vln/make_uv_labels.py`，见
   https://github.com/tyx-re/auv_ws 的 `tools/vln/`）生成 5 维 target 数据集：
   `target_pos = [bin, distance, visible, u_norm, v_norm]`；
4. 把 `model/probe_heatmap.pt` 放到 `/root/gpufree-data/models/probe_heatmap.pt`。

训练命令见 `scripts/launch_image_heatmap.sh`，关键点：

```bash
export GR00T_TARGET_KIND=image_heatmap
export GR00T_ACTION_LOSS_WEIGHT=0
export CUDA_LAUNCH_BLOCKING=1
python scripts/gr00t_finetune.py \
  --data-config auv_bot_heatmap --video-backend decord \
  --action-loss-weight 0 --target-loss-weight 1.0 \
  --max-steps 20000 --save-steps 2000 --batch-size 2 \
  --lora-rank 64 --lora-alpha 128 ...
```

## 已知坑（重要）

1. **视频后端必须用 `decord`**。U0 的 `torchvision_av` 分支在
   `gr00t/utils/video.py::get_frames_by_timestamps` 里有 bug：seek 到关键帧后只取
   连续 3 帧，而不是请求的 3 个时间戳，导致 VLM 看到的“当前帧”实际落在关键帧附近。
   之前所有 VLM 结果都受此影响（bin 头 0.227 → 修复后 0.485）。
2. ego 帧是 0–255，进 CNN 前要先 `/255` 再 `*2-1`；VLM 视频是 RGB，探针用 BGR，
   分支里要翻转通道。
3. `gr00t_finetune.py` 的 `initialize_weights` 会重新初始化 `target_model` 的所有
   子模块，必须在这之后再加载 `probe_heatmap.pt` 并把 FiLM 最后一层置零。
4. 热力图分支的卷积顺序必须和探针一致：`features → 上采样 → deconv → head`。
5. 训练时冻结 CNN（含 BN），否则 BN 统计量会被 batch 2 的样本带偏。
6. 训练用 `CUDA_LAUNCH_BLOCKING=1` 规避 4090 上的异步非法访存。

## 评估

```bash
export GR00T_TARGET_KIND=image_heatmap GR00T_TARGET_HEAD_DIM=14 \
       GR00T_ACTION_LOSS_WEIGHT=0
python scripts/eval_target_heatmap.py \
  --model-path model/checkpoint-20000 \
  --dataset /path/to/lerobot_heatmap_test300 --stride 10
```

## 相关仓库

- 数据采集、转换、探针与复现文档：https://github.com/tyx-re/auv_ws（`tools/vln/`）
- U0 基座：https://github.com/VincentGu2000/u0model
