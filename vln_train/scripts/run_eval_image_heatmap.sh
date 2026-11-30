#!/bin/bash
cd /root/gpufree-data/u0model
export GR00T_TARGET_KIND=image_heatmap
export GR00T_TARGET_HEAD_DIM=14
export GR00T_ACTION_LOSS_WEIGHT=0
PY=/opt/conda/envs/gr00t/bin/python
M=/root/gpufree-data/models/finetuned_image_heatmap
D=/root/gpufree-data/vln_dataset
echo "===== pure-image probe (stride 10) ====="
$PY /root/gpufree-data/eval_probe_stride.py
for c in 4000 8000 12000 16000 20000; do
  echo "########## CKPT=$c DATA=test300 ##########"
  $PY /root/gpufree-data/eval_target_heatmap.py --model-path "$M/checkpoint-$c" --dataset "$D/lerobot_heatmap_test300" --stride 10
  echo "########## END CKPT=$c DATA=test300 ##########"
done
for c in 12000 20000; do
  echo "########## CKPT=$c DATA=turn_test ##########"
  $PY /root/gpufree-data/eval_target_heatmap.py --model-path "$M/checkpoint-$c" --dataset "$D/lerobot_heatmap_turn_test" --stride 10
  echo "########## END CKPT=$c DATA=turn_test ##########"
done
