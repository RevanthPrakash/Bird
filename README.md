# EfficientNet-based Ensemble for Bird-Call Recognition

This repository implements an EfficientNet-based ensemble for bird-call recognition with a tri-layer noise reduction pipeline (High-pass filter → PCEN → Spectral gating) and SNR thresholding. It converts audio to mel-spectrogram images and trains an EfficientNet-B3 & B4 ensemble.

## Features
- Tri-layer noise reduction + SNR thresholding
- Audio augmentation (pitch shift, time stretch, gaussian noise)
- Mel-spectrogram generation as PNG images
- EfficientNet-B3 & B4 ensemble (concatenate pooled features)
- Training & evaluation scripts

## Requirements
```bash
pip install -r requirements.txt
```

## Prepare dataset
Place raw `.wav` files in this structure:
```
dataset/
└── raw/
    ├── species_1/
    │   ├── file1.wav
    │   └── file2.wav
    └── species_2/
        └── ...
```
(Use the Cornell Birdcall dataset or your own labelled dataset partitioned by class folders.)

## Steps
1. Preprocess audio → spectrogram images:
```bash
python preprocess.py --input_dir dataset/raw --output_dir dataset/processed --split_duration 5
```

2. Train model:
```bash
python train.py --data_dir dataset/processed --model_dir models --epochs 20 --batch_size 16
```

3. Evaluate model:
```bash
python evaluate.py --data_dir dataset/processed --model_dir models --model_name ensemble.h5
```

## Files
- `preprocess.py` — create mel-spectrograms with noise reduction & SNR thresholding
- `train.py` — build and train the EfficientNet-B3+B4 ensemble
- `evaluate.py` — evaluate saved model on validation/test directories
- `utils.py` — helper functions

## Notes
- The scripts use `flow_from_directory` expecting `dataset/processed/class_name/*.png`.
- For realistic runs adjust `epochs`, `batch_size`, and resource (GPU) settings.
- This is a reproducible starting point — feel free to extend for multi-GPU, class-weighting, advanced augmentations.

## License
CC BY 4.0
