# Ablation Studies & Experiments Plan

This document outlines the systematic ablation studies and experiments for the Street-sign OCR pipeline.

## 📊 Experiment Categories

### 1. Detection Model Comparison

**Goal**: Compare text detection architectures for street sign localization.

#### Experiment 1.1: DBNet vs CRAFT
- **Models**:
  - DBNet with ResNet34 backbone (baseline)
  - DBNet with ResNet50 backbone
  - CRAFT character-level detector
  - CRAFT + refiner network
  
- **Metrics**:
  - Detection mAP (IoU thresholds: 0.5, 0.75, 0.9)
  - Precision/Recall curves
  - Inference speed (FPS on GPU/CPU)
  - False positive rate
  
- **Test Conditions**:
  - Day vs night scenes
  - Near vs far signs (resolution)
  - Oblique viewing angles (0-60 degrees)
  - Motion blur levels
  
- **Commands**:
```bash
# DBNet ResNet34
python src/train.py --config configs/dbnet_res34.yaml --exp_name exp1_dbnet_r34

# DBNet ResNet50
python src/train.py --config configs/dbnet_res50.yaml --exp_name exp1_dbnet_r50

# CRAFT
python src/train.py --config configs/craft.yaml --exp_name exp1_craft

# Evaluate all
python src/eval.py --task detection --compare_experiments exp1_*
```

- **Expected Results**:
  - DBNet: Higher speed, good for word-level detection
  - CRAFT: Better for irregular text and character-level localization
  - ResNet50 vs ResNet34: ~2-3% mAP improvement at 30% speed cost

---

### 2. Recognition Model Comparison

**Goal**: Evaluate transformer vs CNN-RNN architectures for text recognition.

#### Experiment 2.1: TrOCR vs CRNN

- **Models**:
  - TrOCR-Base (pretrained)
  - TrOCR-Large (pretrained)
  - CRNN (ResNet + BiLSTM + CTC)
  - CRNN-Tiny (lightweight)
  
- **Metrics**:
  - Character Error Rate (CER)
  - Word Error Rate (WER)
  - Sign-level accuracy (exact match)
  - Inference latency (ms per word)
  - Model size (MB)
  
- **Test Subsets**:
  - Clean signs (high resolution, good lighting)
  - Degraded signs (blur, low light, occlusion)
  - Rare fonts and styles
  - Multilingual signs (if applicable)
  
- **Commands**:
```bash
# TrOCR-Base
python src/recognition/trocr_finetune.py --config configs/trocr_base.yaml --exp_name exp2_trocr_base

# TrOCR-Large
python src/recognition/trocr_finetune.py --config configs/trocr_large.yaml --exp_name exp2_trocr_large

# CRNN
python src/recognition/crnn_train.py --config configs/crnn_small.yaml --exp_name exp2_crnn_small

# Evaluate
python src/eval.py --task recognition --compare_experiments exp2_*
```

- **Expected Results**:
  - TrOCR: Better on degraded/complex text, higher latency
  - CRNN: 3-5x faster, competitive on clean text
  - Model size: TrOCR-Base (450MB) vs CRNN (20MB)

---

### 3. Synthetic Pretraining Impact

**Goal**: Quantify the benefit of pretraining on synthetic data.

#### Experiment 3.1: SynthText Pretraining

- **Configurations**:
  - **Baseline**: Train only on real data (ICDAR + SVT)
  - **Pretrain-10k**: Pretrain on 10k SynthText, finetune on real
  - **Pretrain-50k**: Pretrain on 50k SynthText, finetune on real
  - **Pretrain-100k**: Pretrain on 100k SynthText, finetune on real
  - **Mixed**: Train jointly on synthetic + real from start
  
- **Metrics**:
  - Recognition CER/WER on real test set
  - Generalization to out-of-domain signs
  - Training convergence speed (epochs to plateau)
  
- **Commands**:
```bash
# Generate synthetic data
python src/synth/synthtext_runner.py --num_images 100000 --output data/synth/100k

# Baseline (no pretrain)
python src/recognition/trocr_finetune.py --config configs/trocr_base.yaml \
    --data_dir data/icdar --exp_name exp3_no_pretrain

# Pretrain then finetune
python src/recognition/trocr_finetune.py --config configs/trocr_base.yaml \
    --data_dir data/synth/100k --exp_name exp3_pretrain_100k --epochs 20

python src/recognition/trocr_finetune.py --config configs/trocr_base.yaml \
    --data_dir data/icdar --checkpoint outputs/exp3_pretrain_100k/best_model.pth \
    --exp_name exp3_finetune_100k --learning_rate 5e-5

# Compare
python src/eval.py --task recognition --compare_experiments exp3_*
```

- **Expected Results**:
  - Pretrain-100k: 15-25% reduction in CER on degraded text
  - Diminishing returns beyond 50k synthetic samples
  - Mixed training: unstable convergence due to domain shift

---

### 4. Preprocessing Techniques

**Goal**: Assess impact of image enhancement on OCR accuracy.

#### Experiment 4.1: Preprocessing Ablation

- **Techniques**:
  - None (baseline)
  - CLAHE (contrast enhancement)
  - Wiener deblurring
  - Perspective correction
  - CLAHE + deblur
  - CLAHE + perspective
  - All combined
  
- **Metrics**:
  - Recognition accuracy improvement (%)
  - Detection mAP change
  - Processing overhead (ms per frame)
  
- **Test on**:
  - Low-light images
  - Motion-blurred frames
  - Oblique viewing angles
  
- **Commands**:
```bash
# Train with different preprocessing
python src/train.py --config configs/trocr_base.yaml \
    --preprocessing none --exp_name exp4_no_preproc

python src/train.py --config configs/trocr_base.yaml \
    --preprocessing clahe --exp_name exp4_clahe

python src/train.py --config configs/trocr_base.yaml \
    --preprocessing clahe,deblur,perspective --exp_name exp4_all_preproc

# Evaluate
python src/eval.py --compare_experiments exp4_*
```

- **Expected Results**:
  - CLAHE: +5-10% accuracy on low-light
  - Deblur: +3-7% on motion-blurred
  - Perspective: +8-12% on oblique signs
  - Combined: +15-20% overall on challenging conditions

---

### 5. Quantization & Deployment

**Goal**: Evaluate accuracy-speed trade-offs for edge deployment.

#### Experiment 5.1: Quantized Models

- **Configurations**:
  - FP32 (baseline)
  - FP16 (mixed precision)
  - INT8 (post-training quantization)
  - INT8 (quantization-aware training)
  - Pruned + INT8
  
- **Metrics**:
  - Accuracy degradation (CER/mAP)
  - Inference speed (FPS on CPU)
  - Model size reduction (%)
  - Energy consumption (if measurable)
  
- **Commands**:
```bash
# Export FP32
python src/deploy/export_to_onnx.py --model dbnet_res34.pth --output dbnet_fp32.onnx

# Quantize to INT8
python src/deploy/quantize.py --model dbnet_fp32.onnx --output dbnet_int8.onnx \
    --calibration_data data/icdar/calibration

# Prune + quantize
python src/deploy/prune_and_quantize.py --model dbnet_res34.pth --sparsity 0.5 \
    --output dbnet_pruned_int8.onnx

# Benchmark
python src/deploy/profile.py --models dbnet_fp32.onnx dbnet_int8.onnx dbnet_pruned_int8.onnx
```

- **Expected Results**:
  - INT8: 3-4x speedup, <2% accuracy drop, 75% size reduction
  - Pruned+INT8: 5-6x speedup, 3-5% accuracy drop, 85% size reduction
  - FP16: 1.5x speedup, negligible accuracy loss (GPU only)

---

### 6. End-to-End Pipeline Variants

**Goal**: Find optimal detection-recognition combinations.

#### Experiment 6.1: Pipeline Combinations

- **Pipelines**:
  - DBNet-Res34 + TrOCR-Base (balanced)
  - DBNet-Res50 + TrOCR-Large (accuracy)
  - DBNet-Res34 + CRNN (speed)
  - CRAFT + TrOCR-Base (quality)
  - DBNet-INT8 + CRNN-INT8 (edge)
  
- **Metrics**:
  - End-to-end accuracy (correct sign transcription)
  - Total pipeline latency (ms per frame)
  - GPU memory usage (MB)
  
- **Commands**:
```bash
# Test all pipelines
python src/eval.py --task end2end \
    --pipelines dbnet_r34+trocr_base,dbnet_r50+trocr_large,craft+trocr_base \
    --test_data data/icdar/test --output outputs/exp6_pipeline_comparison.json
```

- **Expected Results**:
  - Best accuracy: CRAFT + TrOCR-Large (92% sign accuracy, 8 FPS GPU)
  - Best speed: DBNet + CRNN-INT8 (87% accuracy, 25 FPS CPU)
  - Recommended: DBNet-Res34 + TrOCR-Base (90% accuracy, 15 FPS GPU)

---

### 7. Domain Adaptation

**Goal**: Test generalization to different conditions and datasets.

#### Experiment 7.1: Cross-Dataset Evaluation

- **Train on**: ICDAR 2015
- **Test on**:
  - SVT (Street View Text)
  - ICDAR 2013
  - Custom collected street signs
  - Night-time driving dataset
  
- **Metrics**:
  - Performance degradation per dataset
  - Identify failure modes
  
- **Commands**:
```bash
# Train on ICDAR 2015
python src/train.py --config configs/dbnet_res34.yaml --data_dir data/icdar2015

# Evaluate on multiple datasets
python src/eval.py --checkpoint outputs/dbnet_res34/best_model.pth \
    --test_datasets icdar2013,svt,custom,nighttime \
    --output outputs/exp7_cross_dataset.json
```

#### Experiment 7.2: Contrastive Pretraining (Advanced)

- **Approach**: Use SimCLR/MoCo on unlabeled street frames
- **Goal**: Learn robust features before supervised training
- **Expected**: +5-10% on out-of-domain test sets

---

## 📋 Experiment Tracking

All experiments should log to Weights & Biases (wandb):

```bash
# Initialize wandb
wandb login

# All training scripts automatically log to wandb
python src/train.py --config configs/dbnet_res34.yaml --wandb_project street-ocr
```

**Logged Metrics**:
- Training/validation loss curves
- Learning rate schedule
- Detection: mAP, precision, recall, F1
- Recognition: CER, WER, accuracy
- Inference speed (FPS)
- GPU memory usage
- Sample predictions (images with bounding boxes and text)

---

## 📊 Results Summary Template

After running experiments, generate a summary report:

```bash
python scripts/generate_experiment_report.py \
    --experiments exp1_*,exp2_*,exp3_*,exp4_*,exp5_*,exp6_* \
    --output reports/ablation_study_results.pdf
```

**Report includes**:
1. Comparison tables with all metrics
2. Accuracy vs speed Pareto frontier plots
3. Per-condition performance breakdowns
4. Qualitative examples (success and failure cases)
5. Recommendations for production deployment

---

## 🎯 Recommended Production Configuration

Based on expected experiment results:

**For GPU Deployment (Autonomous Vehicle with RTX 4000)**:
- Detection: DBNet-ResNet34
- Recognition: TrOCR-Base
- Preprocessing: CLAHE + perspective correction
- Quantization: FP16 mixed precision
- **Expected**: 90% accuracy, 20 FPS, 12ms latency

**For Edge Deployment (Embedded ARM/CPU)**:
- Detection: DBNet-ResNet34-INT8
- Recognition: CRNN-INT8
- Preprocessing: CLAHE only
- **Expected**: 85% accuracy, 10 FPS, 100ms latency

**For Cloud/Server (Batch Processing)**:
- Detection: DBNet-ResNet50
- Recognition: TrOCR-Large
- Preprocessing: All techniques
- **Expected**: 93% accuracy, 40 FPS (batch=16), 8ms per image

---

## 🔬 Future Work

- **Multi-modal fusion**: Combine RGB + depth/LiDAR for 3D sign localization
- **Temporal consistency**: Use tracking across video frames
- **Active learning**: Iteratively collect hard examples
- **Zero-shot adaptation**: Use vision-language models (CLIP) for unseen sign types
- **Adversarial robustness**: Test against physical attacks (stickers, lighting)

---

## 📝 Notes

- Run each experiment 3 times with different random seeds for statistical significance
- Use same train/val/test splits across all experiments (fixed seed=42)
- Monitor for overfitting using early stopping (patience=10 epochs)
- Save all hyperparameters and configs for reproducibility

---

**Last Updated**: 2025-10-20
