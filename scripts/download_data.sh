#!/bin/bash
# Download and prepare datasets

echo "Downloading datasets for Street-sign OCR..."

# Create data directories
mkdir -p data/{raw,synth,icdar,svt,samples}

# Download ICDAR 2015
echo "Downloading ICDAR 2015 dataset..."
cd data/icdar
if [ ! -f "ch4_training_images.zip" ]; then
    wget https://rrc.cvc.uab.es/downloads/ch4_training_images.zip
    wget https://rrc.cvc.uab.es/downloads/ch4_training_localization_transcription_gt.zip
    wget https://rrc.cvc.uab.es/downloads/ch4_test_images.zip
    
    unzip ch4_training_images.zip -d train
    unzip ch4_training_localization_transcription_gt.zip -d train
    unzip ch4_test_images.zip -d test
    
    echo "✓ ICDAR 2015 downloaded"
else
    echo "✓ ICDAR 2015 already exists"
fi
cd ../..

# Download SVT (Street View Text)
echo "Downloading SVT dataset..."
cd data/svt
if [ ! -f "svt.zip" ]; then
    wget http://www.iapr-tc11.org/dataset/SVT/svt.zip
    unzip svt.zip
    echo "✓ SVT downloaded"
else
    echo "✓ SVT already exists"
fi
cd ../..

# Download sample street sign videos
echo "Downloading sample videos..."
cd data/samples
if [ ! -f "street_video.mp4" ]; then
    # Placeholder - replace with actual sample video URLs
    echo "Note: Please manually add sample street sign videos to data/samples/"
    echo "You can use dashcam footage or create your own samples"
fi
cd ../..

echo ""
echo "Dataset download complete!"
echo ""
echo "Dataset structure:"
echo "  data/"
echo "    ├── icdar/     (ICDAR 2015 Scene Text)"
echo "    ├── svt/       (Street View Text)"
echo "    ├── synth/     (Generated synthetic data)"
echo "    └── samples/   (Demo videos and images)"
echo ""
echo "Next steps:"
echo "  1. Generate synthetic data: python src/synth/synthtext_runner.py"
echo "  2. Prepare datasets: python scripts/prepare_datasets.py"
echo "  3. Start training: bash scripts/train_dbnet.sh"
