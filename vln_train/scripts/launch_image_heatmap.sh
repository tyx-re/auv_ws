#!/bin/bash
set -e
cd /root/gpufree-data/u0model
export GR00T_TARGET_KIND=image_heatmap
export GR00T_ACTION_LOSS_WEIGHT=0
export GR00T_BIN_WEIGHTS='2.304,1.350,1.126,0.955,0.756,0.564,0.517,0.556,0.714,0.923,1.084,1.151'
export CUDA_LAUNCH_BLOCKING=1
export TOKENIZERS_PARALLELISM=false
exec /opt/conda/envs/gr00t/bin/python scripts/gr00t_finetune.py \
  --dataset-path /root/gpufree-data/vln_dataset/lerobot_heatmap_train300 \
                 /root/gpufree-data/vln_dataset/lerobot_heatmap_turn_train \
  --output-dir /root/gpufree-data/models/finetuned_image_heatmap \
  --base-model-path /root/gpufree-data/models/GR00T-N1.5-3B \
  --data-config auv_bot_heatmap --embodiment-tag new_embodiment \
  --num-gpus 1 --batch-size 2 --max-steps 20000 --save-steps 2000 \
  --lora-rank 64 --lora-alpha 128 \
  --action-loss-weight 0 --target-loss-weight 1.0 \
  --no-balance-dataset-weights \
  --report-to tensorboard --dataloader-num-workers 4 --video-backend decord
