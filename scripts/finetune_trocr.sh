#!/bin/bash
# Fine-tune TrOCR recognition model

CHECKPOINT=${1:-""}
CONFIG=${2:-"configs/trocr_base.yaml"}
GPU=${3:-"0"}

echo "Fine-tuning TrOCR with configuration: $CONFIG"
if [ -n "$CHECKPOINT" ]; then
    echo "Starting from checkpoint: $CHECKPOINT"
fi
echo "Using GPU: $GPU"

# Set CUDA device
export CUDA_VISIBLE_DEVICES=$GPU

# Determine if this is pretraining or finetuning
if [ -z "$CHECKPOINT" ]; then
    echo "Mode: Pretraining on synthetic data"
    DATA_DIR="data/synth/converted"
    OUTPUT_DIR="outputs/trocr_pretrained"
    EPOCHS=20
    BATCH_SIZE=32
    LR=1e-4
else
    echo "Mode: Fine-tuning on real data"
    DATA_DIR="data/icdar/recognition"
    OUTPUT_DIR="outputs/trocr_finetuned"
    EPOCHS=50
    BATCH_SIZE=16
    LR=5e-5
fi

# Run training
python src/recognition/trocr_finetune.py \
    --config $CONFIG \
    --data_dir $DATA_DIR \
    --output_dir $OUTPUT_DIR \
    $([ -n "$CHECKPOINT" ] && echo "--checkpoint $CHECKPOINT") \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --learning_rate $LR \
    --wandb_project street-sign-ocr \
    --wandb_name trocr_$(basename $OUTPUT_DIR)_$(date +%Y%m%d_%H%M%S) \
    --save_interval 5 \
    --eval_interval 2 \
    --use_amp \
    --seed 42

echo "Training complete!"
echo "Checkpoints saved to: $OUTPUT_DIR/checkpoints"
echo "Logs saved to: $OUTPUT_DIR/logs"
echo ""
if [ -z "$CHECKPOINT" ]; then
    echo "To fine-tune on real data, run:"
    echo "  bash scripts/finetune_trocr.sh $OUTPUT_DIR/checkpoints/best_model.pth"
else
    echo "To evaluate the model, run:"
    echo "  python src/eval.py --task recognition --checkpoint $OUTPUT_DIR/checkpoints/best_model.pth"
fi
