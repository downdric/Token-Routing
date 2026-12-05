#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_ROOT="${DATA_ROOT:-data}"
PHI_PATH="${PHI_PATH:-checkpoints/phi-1_5}"
VISION_PATH="${VISION_PATH:-checkpoints/vision.pkl}"
PROJECTOR_PATH="${PROJECTOR_PATH:-checkpoints/projector.bin}"
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
deepspeed --num_gpus "${NUM_GPUS:-8}" token_routing/train/train.py \
  --deepspeed scripts/zero3.json \
  --model_name_or_path "$PHI_PATH" --version token_routing \
  --vision_tower "$VISION_PATH" --pretrain_mm_mlp_adapter "$PROJECTOR_PATH" \
  --region_json_path "$DATA_ROOT/refer_seg/coco_interactive_train.json" \
  --panoptic_json_path "$DATA_ROOT/coco" \
  --ref_coco_path "$DATA_ROOT/refer_seg/refcoco/refcoco_train.json" \
  --ref_coco_plus_path "$DATA_ROOT/refer_seg/refcoco+/refcoco+_train.json" \
  --ref_coco_g_path "$DATA_ROOT/refer_seg/refcocog/refcocog_train.json" \
  --image_folder "$DATA_ROOT/coco/train2017" \
  --refcoco_image_folder "${REFCOCO_IMAGE_ROOT:-$DATA_ROOT/refer_seg/images/mscoco/train2014}" \
  --mmconv_path "$DATA_ROOT/llava1_5/LLaVA-Instruct-150K" \
  --mask_start_layer 13 --num_proxies 8 --proxy_projection_dim 128 --routing_hidden_dim 512 \
  --train_backbone False --mm_use_im_start_end False --mm_use_im_patch_token False \
  --fp16 True --output_dir "${OUTPUT_DIR:-outputs/token-routing}" \
  --max_steps 56000 --per_device_train_batch_size 4 --gradient_accumulation_steps 2 \
  --learning_rate 4e-5 --weight_decay 0 --warmup_ratio 0.03 --lr_scheduler_type cosine \
  --evaluation_strategy no --save_strategy steps --save_steps 14000 --save_total_limit 2 \
  --model_max_length 2048 --gradient_checkpointing True --dataloader_num_workers 4 \
  --logging_steps 20 --report_to none --seg_task panoptic "$@"
