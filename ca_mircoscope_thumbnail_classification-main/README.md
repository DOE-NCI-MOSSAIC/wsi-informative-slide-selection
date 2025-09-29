# WSI Thumbnail Classification

Chathika Gunaratne, Heidi Hanson, Sajal Dash, Mayanka Chandrashekar John Gounley, Shelaine Curd

A deep learning framework for classifying histopathology slide thumbnail images using ResNet152 and Vision Transformer (ViT) models. This project focuses on automated assessment of tissue slide quality and informativeness for diagnostic purposes.

## Overview

This project implements classification models for histopathology slide thumbnails to predict various tissue characteristics:

- **Absolute Informativeness Scheme X**: Thresholded scheme of absolute informativeness for binary classification
- **Absolute Informativeness**: How informative the slide is for diagnosis
- **Relative Informativeness**: Comparative informativeness levels  
- **Slide Quality**: Whether the slide quality is satisfactory for analysis
- **Tumor Present**: Whether tumor tissue is present in the sample

The models are trained on SEER (Surveillance, Epidemiology, and End Results) database tissue samples across multiple tissue types including bone/soft tissue, hematologic, and neurologic samples.

## Project Structure

```
├── README.md                    # This file
├── requirements.txt             # Full dependencies
├── requirements-minimal.txt     # Core dependencies only
├── run_train.py                # Main training script
├── data/                       # Data directory (empty in source distribution)
│   ├── thumbnails/            # Thumbnail images
│   └── seer_data_export_*/    # SEER database exports with labels
├── models/                     # Trained models directory (empty in source distribution)
├── notebooks/                  # Jupyter notebooks for analysis
│   ├── run_inference.ipynb    # Inference demonstration
│   └── convert_absinfo_prediction_to_relinfo.ipynb
└── thumbnail_classifier/       # Main package
    ├── __init__.py
    ├── train.py               # Training utilities
    ├── infer.py              # Inference utilities
    ├── data/                 # Data loading and processing
    └── model/                # Model definitions
        ├── tunable_resnet.py # ResNet152 implementation
        └── tunable_vit.py    # Vision Transformer implementation
```

## Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-compatible GPU (recommended for training)

### Install Dependencies

For core functionality:
```bash
pip install -r requirements-minimal.txt
```

For full development environment (including Jupyter notebooks):
```bash
pip install -r requirements.txt
```

### Key Dependencies
- **PyTorch** (≥2.0.0) - Deep learning framework
- **torchvision** (≥0.15.0) - Computer vision utilities
- **scikit-learn** - Machine learning metrics
- **pandas** - Data manipulation
- **Pillow** - Image processing
- **tqdm** - Progress bar

## Usage

### Training Models

Use the main training script to train models on your data:

```bash
python run_train.py --help
```

The training script will:
1. Load thumbnail images and corresponding labels
2. Split data by tissue type and classification variable
3. Train ResNet152 and ViT models for each combination
4. Save trained models to the `models/` directory

### Running Inference

Use the inference notebook or the inference module directly:

```python
from pathlib import Path
from thumbnail_classifier.infer import infer_all_variables

# Set up data paths
images_root_dir = Path("data/thumbnails")
labels_root_dir = Path("data/seer_data_export_*/")

# Load test splits
with open("data/seer_data_export_*/train_test_ids.json") as f:
    tissue_train_test_splits = json.load(f)

# Run inference
results = infer_all_variables(
    model_name="ResNet152",
    images_root_dir=images_root_dir,
    labels_root_dir=labels_root_dir,
    tissue_type_2_test_name_2_ids=tissue_train_test_splits
)

# Display results
for model_name, tissue_type, variable, accuracy in results:
    print(f"{model_name} - {tissue_type} - {variable}: {accuracy:.4f}")
```

### Jupyter Notebooks

Explore the provided notebooks:

1. **`run_inference.ipynb`** - Demonstrates how to run inference on trained models
2. **`convert_absinfo_prediction_to_relinfo.ipynb`** - Analysis and conversion utilities

## Model Architecture

### ResNet152 (TunableResNet152)
- Pre-trained ResNet152 backbone from torchvision
- Custom fully connected layer for classification
- Supports variable number of output classes

### Vision Transformer (TunableViT)
- Pre-trained ViT-B/16 model from torchvision
- Modified classification head for custom number of classes
- Alternative architecture for comparison with CNN approach

## Data Format

The project expects:

1. **Thumbnail Images**: JPEG/PNG images in `data/thumbnails/`
2. **Labels**: CSV files with sample metadata in SEER export directories
3. **Train/Test Splits**: JSON file defining which samples are used for training vs testing

## Classification Variables

The models can classify multiple variables:

- **Absolute Informativeness** (multiple schemes)
- **Relative Informativeness**
- **Informativeness Y/N**
- **Slide Quality Satisfactory**
- **Tumor Present**

## Tissue Types

Supports multiple tissue types:
- All tissue types (combined)
- Bone and Soft Tissue
- Hematologic
- Neurologic
- Additional SEER tissue categories

## Performance

Models achieve competitive accuracy across different tissue types and classification tasks. Specific performance metrics depend on the tissue type and classification variable.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

[Add your license information here]

## Citation

If you use this code in your research, please cite:

```bibtex
[Add citation information here]
```

## Contact

For questions or issues, please contact:
- Chathika Gunaratne - [email]
- Contributors: Heidi Hanson, Sajal Dash, Mayanka Chandrashekar John Gounley, Shelaine Curd

## Acknowledgments

This work utilizes data from the SEER database and builds upon established deep learning frameworks including PyTorch and torchvision.