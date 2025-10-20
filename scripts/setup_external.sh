#!/bin/bash
# Setup external reference repositories

echo "Setting up external repositories for Street-sign OCR..."

# Create external directory
mkdir -p external
cd external

echo "Cloning MMOCR..."
if [ ! -d "mmocr" ]; then
    git clone https://github.com/open-mmlab/mmocr.git
    echo "✓ MMOCR cloned"
else
    echo "✓ MMOCR already exists"
fi

echo "Cloning PaddleOCR..."
if [ ! -d "paddleocr" ]; then
    git clone https://github.com/PaddlePaddle/PaddleOCR.git paddleocr
    echo "✓ PaddleOCR cloned"
else
    echo "✓ PaddleOCR already exists"
fi

echo "Cloning CRAFT-pytorch..."
if [ ! -d "craft-pytorch" ]; then
    git clone https://github.com/clovaai/CRAFT-pytorch.git craft-pytorch
    echo "✓ CRAFT-pytorch cloned"
else
    echo "✓ CRAFT-pytorch already exists"
fi

echo "Cloning DBNet..."
if [ ! -d "db" ]; then
    git clone https://github.com/MhLiao/DB.git db
    echo "✓ DBNet cloned"
else
    echo "✓ DBNet already exists"
fi

echo "Cloning SynthText..."
if [ ! -d "synthtext" ]; then
    git clone https://github.com/ankush-me/SynthText.git synthtext
    echo "✓ SynthText cloned"
else
    echo "✓ SynthText already exists"
fi

cd ..

echo ""
echo "All external repositories set up successfully!"
echo ""
echo "Next steps:"
echo "  1. Run: bash scripts/download_data.sh"
echo "  2. Install dependencies: pip install -r requirements.txt"
echo "  3. Start training: bash scripts/train_dbnet.sh"
