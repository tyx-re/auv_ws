# 训练模型部署：本地仿真 + 远程 GPU 推理

本地是 RTX 5060 Laptop 8GB（sm_120），放不下 3B 模型，且 GR00T 的
torch 2.5.1+cu124 / flash-attn 轮子不支持 sm_120。因此采用：

```
本地 Stonefish 仿真 ──传感器──> vln_policy_client ──HTTP──> SSH 隧道
        ^                                              │
        └────────舵角 + 推进器指令 ────────────────────┘
                                    远程 4090: inference_service_u0.py
                                    (finetuned-auv + GR00T-N1.5-3B)
```

## 1. 远程 4090 启动推理服务

```bash
source /opt/conda/etc/profile.d/conda.sh && conda activate gr00t
cd /root/gpufree-data/u0model
python scripts/inference_service_u0.py \
  --model-path /root/gpufree-data/models/finetuned-auv \
  --data-config auv_bot \
  --embodiment-tag new_embodiment \
  --device cuda:0 \
  --server --http-server --host 127.0.0.1 --port 8000
```

首次加载约 1–2 分钟，看到 `Uvicorn running on http://127.0.0.1:8000` 即可。

## 2. 本地 SSH 隧道

```bash
REMOTE_HOST=183.147.142.40 REMOTE_PORT=30983 REMOTE_USER=root \
REMOTE_PASS='...' LOCAL_PORT=18000 \
python3 tools/vln/ssh_tunnel.py
```

本地 `127.0.0.1:18000` 即远程 `/act`。

## 3. 本地仿真

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch auv_hybrid_description shallow_sea.launch.py
```

**不要启动 `thruster_controller`**：客户端直接发布 `/servos` 和 `/thrusters`
（与控制器相同的两个话题），避免两个发布者打架。

## 4. 本地策略客户端

```bash
PYTHONNOUSERSITE=1 bash -c '
  source /opt/ros/humble/setup.bash
  source install/setup.bash
  export PYTHONPATH=/home/tyx/vln_client_libs:$PYTHONPATH
  python3 tools/vln/vln_policy_client.py \
    --instruction "Head for the rust-colored mine, the closer one from here." \
    --duration 60 --action-rate 10'
```

`PYTHONNOUSERSITE=1` 是为了避开 `~/.local` 里的 numpy 2.x 与系统 cv2 的 ABI 冲突。

客户端行为：

- 订阅 D456 RGB、FLS、里程计、DVL、IMU、压力、舵机状态；
- 按训练时的 schema 拼 observation（ego 320×240、FLS 旋转+letterbox、state 23 维）；
- 推理线程维护**双缓冲**：当前 16 步动作按 10 Hz 执行，同时预取下一段；
- 缓冲空时发布零指令，避免把最后一个动作保持数秒导致过冲；
- 直接发布 4 舵角 + 4 推进器归一化指令。

## 实测结果（2026-11-19）

| 试验 | 起点 | 结果 |
| --- | --- | --- |
| 训练分布内（episode 13） | (8.33, -1.9) | 到目标水雷距离 6.73 → **2.95 m**，深度 3.68 → 4.21（目标 4.2），但越过到点位置，未在 2.2 m 处停下 |
| 默认起点（非训练分布） | (0, 0) | 到目标距离 3.74 → 5.14 m，方向错误，部分行为朝向另一颗水雷 |

关键修复：初版每次推理后把**最后一个动作保持 1–4 秒**，导致过冲/上浮/打转；
改为双缓冲 10 Hz 执行后，训练分布内的接近行为明显正确。

## 已知问题

- 推理延迟 0.4–2.1 s，动作块 1.6 s，仍有 17–79 次/分钟的空缓冲（发零）；
- 模型只在 20 集上训练，闭环泛化差，尤其起点不在训练分布时；
- 模型没有学到“到点停止”，会越过 2.2 m 的目标位置；
- target 辅助头在视野外不可观测，Target MSE 大，不影响动作主输出。

## 下一步

1. 扩数据（100–300 集），加入“减速/停止”阶段和更多起点；
2. 用 DAgger/闭环修正数据；
3. 加速推理（TensorRT / 减少 denoising steps）或让动作块与时延匹配；
4. 动作改为 4 维机体速度，可能比 8 维舵角+推进器更稳。
