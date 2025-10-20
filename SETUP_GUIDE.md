# Project Setup Guide - Robust Street-sign OCR for Autonomous Driving

## 🚀 Quick Start (5 Minutes)

This guide will get you up and running with the Street-sign OCR pipeline.

### Step 1: Environment Setup (2 minutes)

```powershell
# Create conda environment
conda env create -f environment.yml
conda activate street-ocr

# Or use pip
pip install -r requirements.txt
```

### Step 2: Clone External References (2 minutes)

```powershell
# On Windows PowerShell, run:
bash scripts/setup_external.sh

# Or manually:
mkdir external
cd external
git clone https://github.com/open-mmlab/mmocr.git
git clone https://github.com/PaddlePaddle/PaddleOCR.git paddleocr
git clone https://github.com/clovaai/CRAFT-pytorch.git craft-pytorch
git clone https://github.com/MhLiao/DB.git db
git clone https://github.com/ankush-me/SynthText.git synthtext
cd ..
```

### Step 3: Test Preprocessing (1 minute)

```powershell
# Test CLAHE enhancement
python src/preprocessing/clahe.py data/samples/test_image.jpg

# Test deblurring
python src/preprocessing/deblur.py data/samples/test_image.jpg

# Test perspective correction
python src/preprocessing/perspective.py data/samples/test_image.jpg
```

## 📂 Project Structure Overview

```
ML PROJECT/
├── README.md                    ← Main documentation (START HERE)
├── requirements.txt             ← Python dependencies
├── environment.yml              ← Conda environment
├── experiments.md               ← Ablation study plans
├── LICENSE                      ← MIT License
│
├── configs/                     ← Model configurations (YAML)
│   ├── dbnet_res34.yaml        ← DBNet detection config
│   ├── craft.yaml              ← CRAFT detection config
│   ├── trocr_base.yaml         ← TrOCR recognition config
│   └── crnn_small.yaml         ← CRNN recognition config
│
├── src/                         ← Source code
│   ├── preprocessing/          ← Image enhancement
│   │   ├── clahe.py           ← Contrast enhancement
│   │   ├── deblur.py          ← Motion blur correction
│   │   └── perspective.py     ← Geometric correction
│   ├── detection/              ← Text detection (TODO)
│   ├── recognition/            ← Text recognition (TODO)
│   ├── synth/                  ← Synthetic data (TODO)
│   ├── deploy/                 ← Model export (TODO)
│   ├── utils/                  ← Utilities
│   │   ├── config.py          ← Config management ✓
│   │   ├── logger.py          ← Logging ✓
│   │   └── metrics.py         ← Evaluation metrics ✓
│   ├── train.py                ← Training script (scaffold)
│   ├── eval.py                 ← Evaluation (TODO)
│   └── pipeline_infer.py       ← Inference (TODO)
│
├── scripts/                     ← Workflow scripts
│   ├── setup_external.sh       ← Clone reference repos ✓
│   ├── download_data.sh        ← Download datasets ✓
│   ├── train_dbnet.sh          ← Train DBNet ✓
│   ├── finetune_trocr.sh       ← Fine-tune TrOCR ✓
│   └── eval_end2end.sh         ← End-to-end eval ✓
│
├── demo/                        ← Demonstrations
│   ├── demo.ipynb              ← Jupyter notebook ✓
│   └── demo_video_inference.py ← Video processing ✓
│
├── data/                        ← Data directory
│   ├── raw/                    ← Original datasets
│   ├── synth/                  ← Synthetic data
│   ├── icdar/                  ← ICDAR 2015
│   ├── svt/                    ← Street View Text
│   └── samples/                ← Sample images/videos
│
├── external/                    ← Reference repositories
│   ├── mmocr/                  ← OpenMMLab OCR
│   ├── paddleocr/              ← PaddleOCR
│   ├── craft-pytorch/          ← CRAFT detector
│   ├── db/                     ← DBNet
│   └── synthtext/              ← SynthText generator
│
├── tests/                       ← Unit tests (TODO)
└── outputs/                     ← Training outputs (created during runs)
    ├── checkpoints/
    ├── logs/
    └── exported_models/
```

## ✅ What's Implemented

### Core Infrastructure ✓
- [x] Project scaffold and folder structure
- [x] Configuration management (YAML-based)
- [x] Logging system with colored output
- [x] Metrics calculation (IoU, mAP, CER, WER)
- [x] Training script scaffold
- [x] Shell scripts for workflows

### Preprocessing ✓
- [x] CLAHE (Contrast Limited Adaptive Histogram Equalization)
- [x] Wiener deblurring
- [x] Lucy-Richardson deconvolution
- [x] Perspective correction
- [x] Automatic skew detection and correction

### Configuration Files ✓
- [x] DBNet ResNet34 config
- [x] CRAFT config
- [x] TrOCR base config
- [x] CRNN small config

### Documentation ✓
- [x] Comprehensive README
- [x] Detailed experiments.md
- [x] Setup guide (this file)
- [x] Demo notebook
- [x] License file

## 🚧 What Needs Implementation

### Detection Models
- [ ] DBNet implementation
- [ ] CRAFT wrapper
- [ ] Detection data loaders
- [ ] Detection training loop
- [ ] Detection inference

### Recognition Models
- [ ] TrOCR fine-tuning script
- [ ] CRNN training script
- [ ] Recognition data loaders
- [ ] CTC decoder
- [ ] Beam search

### Synthetic Data
- [ ] SynthText wrapper
- [ ] Data format conversion
- [ ] Augmentation pipeline

### Deployment
- [ ] ONNX export script
- [ ] Quantization script
- [ ] Profiling script
- [ ] TorchScript export

### Evaluation
- [ ] Full evaluation script
- [ ] Per-condition metrics
- [ ] Visualization tools

### Tests
- [ ] Unit tests
- [ ] Integration tests
- [ ] CI/CD pipeline

## 🎯 Next Steps for Development

### Phase 1: Core Detection (Week 1-2)
1. Implement DBNet model architecture
2. Create detection data loader
3. Implement detection training loop
4. Test on small ICDAR subset
5. Add detection evaluation

### Phase 2: Core Recognition (Week 3-4)
1. Implement TrOCR fine-tuning
2. Implement CRNN architecture
3. Create recognition data loader
4. Test on cropped text images
5. Add recognition evaluation

### Phase 3: End-to-End Pipeline (Week 5)
1. Integrate detection + recognition
2. Implement pipeline_infer.py
3. Add video processing
4. Create visualization tools

### Phase 4: Optimization (Week 6)
1. Implement ONNX export
2. Add quantization
3. Profile and optimize
4. Document deployment

## 💡 Tips for Implementation

### Using the Preprocessing Modules

```python
from preprocessing import CLAHEProcessor, DeblurProcessor

# Initialize
clahe = CLAHEProcessor(clip_limit=2.0)
deblur = DeblurProcessor(method='wiener')

# Process image
enhanced = clahe(image)
deblurred = deblur(enhanced)
```

### Using the Config System

```python
from utils.config import load_config, ConfigManager

# Load config
config = load_config('configs/dbnet_res34.yaml')

# Use config manager
cfg = ConfigManager(config)
lr = cfg.get('train.optimizer.lr')
cfg.set('train.batch_size', 16)
```

### Using the Logger

```python
from utils.logger import setup_logger

logger = setup_logger('my_module', log_file='logs/train.log')
logger.info('Training started')
logger.warning('Low GPU memory')
logger.error('Training failed')
```

### Using Metrics

```python
from utils.metrics import calculate_cer, calculate_wer, MetricTracker

# Calculate metrics
cer = calculate_cer(predictions, ground_truths)
wer = calculate_wer(predictions, ground_truths)

# Track during training
tracker = MetricTracker()
tracker.update({'loss': 0.5, 'cer': 0.1})
print(tracker.summary())
```

## 🔧 Troubleshooting

### Import Errors
If you get import errors, make sure to add `src/` to your Python path:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))
```

### CUDA Out of Memory
Reduce batch size in config files:
```yaml
train:
  batch_size: 4  # Reduce from 8
```

### Missing Dependencies
Reinstall requirements:
```powershell
pip install -r requirements.txt --force-reinstall
```

## 📚 Reference Implementation Sources

- **DBNet**: Check `external/db/` for original implementation
- **CRAFT**: Check `external/craft-pytorch/` for reference
- **TrOCR**: Use HuggingFace Transformers library
- **CRNN**: Reference implementations in `external/mmocr/`

## 🤝 Contributing

To add new features:

1. Create a new branch
2. Implement feature following existing code style
3. Add tests in `tests/`
4. Update documentation
5. Submit pull request

## 📞 Support

- Open an issue on GitHub
- Check `experiments.md` for ablation study details
- Review configs in `configs/` for hyperparameters

## 📝 License

MIT License - see LICENSE file for details.

---

**Last Updated**: 2025-10-20

**Status**: 
- ✅ Infrastructure Ready
- 🚧 Models In Progress
- ⏳ Deployment Pending

**Ready to Train**: After implementing detection/recognition models (Phase 1-2)
