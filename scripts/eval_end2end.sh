#!/bin/bash
# End-to-end evaluation of detection + recognition pipeline

DETECTION_CKPT=${1:-"outputs/dbnet_res34/checkpoints/best_model.pth"}
RECOGNITION_CKPT=${2:-"outputs/trocr_finetuned/checkpoints/best_model.pth"}
TEST_DATA=${3:-"data/icdar/test"}
OUTPUT_DIR=${4:-"outputs/eval_results"}

echo "Running end-to-end evaluation..."
echo "Detection model: $DETECTION_CKPT"
echo "Recognition model: $RECOGNITION_CKPT"
echo "Test data: $TEST_DATA"
echo "Output directory: $OUTPUT_DIR"

# Create output directory
mkdir -p $OUTPUT_DIR

# Run end-to-end evaluation
python src/eval.py \
    --task end2end \
    --detection_config configs/dbnet_res34.yaml \
    --detection_ckpt $DETECTION_CKPT \
    --recognition_config configs/trocr_base.yaml \
    --recognition_ckpt $RECOGNITION_CKPT \
    --test_data $TEST_DATA \
    --output_dir $OUTPUT_DIR \
    --save_visualizations \
    --compute_per_condition_metrics \
    --conditions day,night,blur,oblique \
    --metrics map,cer,wer,accuracy

echo ""
echo "Evaluation complete!"
echo "Results saved to: $OUTPUT_DIR/metrics.json"
echo "Visualizations saved to: $OUTPUT_DIR/visualizations/"
echo ""
echo "To view results:"
echo "  cat $OUTPUT_DIR/metrics.json"
echo "  python scripts/visualize_results.py --results $OUTPUT_DIR/metrics.json"
