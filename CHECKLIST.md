# Quick Start Checklist ✅

## Day 1: Setup (30 minutes)

- [ ] Clone/download this repository
- [ ] Read `PROJECT_SUMMARY.md` for overview
- [ ] Install Conda or ensure Python 3.8+ installed
- [ ] Run: `conda env create -f environment.yml`
- [ ] Activate environment: `conda activate street-ocr`
- [ ] Verify installation: `python -c "import torch; print(torch.__version__)"`

## Day 2: External Resources (1 hour)

- [ ] Run: `bash scripts/setup_external.sh` (or manually clone repos)
- [ ] Verify external repos cloned to `external/` folder
- [ ] Browse `external/mmocr/` to see reference implementations
- [ ] Read `README.md` sections on reference repositories

## Day 3: Test Preprocessing (1 hour)

- [ ] Create `data/samples/` folder
- [ ] Add a test image (or create dummy with OpenCV)
- [ ] Test CLAHE: `python src/preprocessing/clahe.py data/samples/test.jpg`
- [ ] Test deblur: `python src/preprocessing/deblur.py data/samples/test.jpg`
- [ ] Test perspective: `python src/preprocessing/perspective.py data/samples/test.jpg`
- [ ] Review output images

## Day 4: Explore Demo (30 minutes)

- [ ] Open Jupyter: `jupyter notebook demo/demo.ipynb`
- [ ] Run preprocessing cells
- [ ] Review metrics visualization
- [ ] Understand pipeline structure

## Day 5: Study Configs (1 hour)

- [ ] Read `configs/dbnet_res34.yaml` line by line
- [ ] Understand model architecture parameters
- [ ] Review training hyperparameters
- [ ] Compare with `configs/trocr_base.yaml`
- [ ] Read `experiments.md` for ablation study plans

## Week 2: Implement Detection

- [ ] Study `external/db/models/` DBNet implementation
- [ ] Create `src/detection/dbnet_cli.py` with basic DBNet class
- [ ] Implement ResNet34 backbone
- [ ] Add FPN neck
- [ ] Implement DB head
- [ ] Test forward pass with dummy data
- [ ] Create simple ICDAR data loader
- [ ] Test data loading with 10 images
- [ ] Integrate with `src/train.py`
- [ ] Run 1 epoch on small dataset to verify training loop

## Week 3: Implement Recognition

- [ ] Install HuggingFace Transformers: `pip install transformers`
- [ ] Create `src/recognition/trocr_finetune.py`
- [ ] Load pretrained TrOCR from HuggingFace
- [ ] Implement fine-tuning script
- [ ] Create text recognition data loader
- [ ] Test with 100 text images
- [ ] Verify CER/WER calculation works

## Week 4: End-to-End Pipeline

- [ ] Create `src/pipeline_infer.py`
- [ ] Integrate detection + recognition
- [ ] Test on single image
- [ ] Add bounding box visualization
- [ ] Test on video (5 frames)
- [ ] Implement `demo/demo_video_inference.py`
- [ ] Process sample video

## Week 5: Evaluation & Optimization

- [ ] Implement full `src/eval.py`
- [ ] Run evaluation on ICDAR test set
- [ ] Calculate mAP, CER, WER
- [ ] Create `src/deploy/export_to_onnx.py`
- [ ] Export DBNet to ONNX
- [ ] Export TrOCR to ONNX
- [ ] Test ONNX inference

## Week 6: Quantization & Deployment

- [ ] Implement `src/deploy/quantize.py`
- [ ] Quantize DBNet to INT8
- [ ] Quantize CRNN to INT8
- [ ] Profile FPS on CPU
- [ ] Compare accuracy: FP32 vs INT8
- [ ] Create deployment documentation
- [ ] Package models for release

## Continuous Tasks

### Every Week:
- [ ] Update `outputs/` with training logs
- [ ] Log experiments to W&B (if using)
- [ ] Commit code changes to Git
- [ ] Update documentation for new features

### Before Release:
- [ ] Write unit tests for all modules
- [ ] Run integration tests
- [ ] Profile memory usage
- [ ] Optimize slow functions
- [ ] Create deployment guide
- [ ] Record demo video
- [ ] Write research paper/blog post

## Milestone Checklist

### Milestone 1: Preprocessing ✅
- [x] CLAHE implemented
- [x] Deblur implemented
- [x] Perspective correction implemented
- [x] All tested and working

### Milestone 2: Detection (Target: Week 2)
- [ ] DBNet architecture complete
- [ ] Training loop working
- [ ] mAP > 0.7 on ICDAR
- [ ] Inference < 100ms on GPU

### Milestone 3: Recognition (Target: Week 4)
- [ ] TrOCR fine-tuning working
- [ ] CRNN training working
- [ ] CER < 0.1 on test set
- [ ] Inference < 50ms on GPU

### Milestone 4: Integration (Target: Week 5)
- [ ] End-to-end pipeline working
- [ ] Video processing functional
- [ ] Demo notebook complete
- [ ] Evaluation metrics calculated

### Milestone 5: Deployment (Target: Week 6)
- [ ] ONNX export working
- [ ] Quantization complete
- [ ] CPU inference < 200ms
- [ ] Model size < 100MB

## Success Metrics

Track these throughout development:

### Performance Metrics:
- [ ] Detection mAP: Target > 0.85
- [ ] Recognition CER: Target < 0.05
- [ ] Recognition WER: Target < 0.15
- [ ] End-to-end accuracy: Target > 0.90
- [ ] GPU FPS: Target > 20
- [ ] CPU FPS: Target > 5 (quantized)

### Code Quality:
- [ ] Test coverage: Target > 80%
- [ ] Documentation: All functions documented
- [ ] Type hints: All functions typed
- [ ] Code formatted: Black + isort
- [ ] Linting: Flake8 passing

### Reproducibility:
- [ ] Fixed random seeds
- [ ] All configs versioned
- [ ] Dependencies pinned
- [ ] Training logs saved
- [ ] Model checkpoints tracked

## Troubleshooting Checklist

If stuck, check:

- [ ] Are all dependencies installed? `pip list | grep torch`
- [ ] Is CUDA available? `python -c "import torch; print(torch.cuda.is_available())"`
- [ ] Are external repos cloned? `ls external/`
- [ ] Are configs valid? `python -c "from utils.config import load_config; load_config('configs/dbnet_res34.yaml')"`
- [ ] Check logs in `outputs/logs/`
- [ ] Review error messages carefully
- [ ] Search issues in reference repos
- [ ] Re-read documentation sections

## Resources Quick Access

- **Main Docs**: `README.md`, `SETUP_GUIDE.md`, `PROJECT_SUMMARY.md`
- **Configs**: `configs/*.yaml`
- **Reference Code**: `external/*/`
- **Demo**: `demo/demo.ipynb`
- **Scripts**: `scripts/*.sh`
- **Experiments**: `experiments.md`

## Notes

Use this space to track your progress:

```
Week 1: 
Week 2:
Week 3:
Week 4:
Week 5:
Week 6:
```

---

**Remember**: This is a complex project. Take it one week at a time, follow the roadmap, and don't hesitate to reference the external repositories for guidance.

**Good luck! 🚀**
