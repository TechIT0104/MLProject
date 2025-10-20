#!/bin/bash
# Train DBNet detection model

CONFIG=${1:-"configs/dbnet_res34.yaml"}
GPU=${2:-"0"}
BATCH_SIZE=${3:-"8"}

echo "Training DBNet with configuration: $CONFIG"
echo "Using GPU: $GPU"
echo "Batch size: $BATCH_SIZE"

# Set CUDA device
export CUDA_VISIBLE_DEVICES=$GPU

# Run training
python src/train.py \
    --config $CONFIG \
    --task detection \
    --model dbnet \
    --batch_size $BATCH_SIZE \
    --output_dir outputs/dbnet_res34 \
    --wandb_project street-sign-ocr \
    --wandb_name dbnet_res34_$(date +%Y%m%d_%H%M%S) \
    --save_interval 10 \
    --eval_interval 5 \
    --log_interval 50 \
    --use_amp \
    --seed 42

echo "Training complete!"
echo "Checkpoints saved to: outputs/dbnet_res34/checkpoints"
echo "Logs saved to: outputs/dbnet_res34/logs"
echo ""
echo "To evaluate the model, run:"
echo "  python src/eval.py --task detection --checkpoint outputs/dbnet_res34/checkpoints/best_model.pth"
