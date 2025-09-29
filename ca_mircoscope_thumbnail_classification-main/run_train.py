"""
This script trains thumbnail classification models (ResNet152 and ViT_B_16) on histopathology slide images using PyTorch.
It supports training on multiple tissue types and classification variables, with configurable data paths, training parameters,
and output directories via command-line arguments.

Main Steps:
1. Parses command-line arguments for data directories, label files, train/test splits, output directory, and training options.
2. Loads train/validation splits from a JSON file, optionally splitting by tissue type.
3. Initializes dataloaders for each tissue type using the provided data and label directories.
4. Iterates over model types (ResNet152, ViT_B_16), tissue types, and classification variables to:
    - Instantiate the model with the appropriate number of classes.
    - Train the model using the specified dataloaders and training parameters.
    - Save the trained model's state dictionary to the output directory.

Arguments:
    --images_root_dir: Path to the root directory containing thumbnail images.
    --labels_root_dir: Path to the root directory containing label files.
    --train_test_ids_file: Path to the JSON file with train/test/validation splits.
    --output_dir: Directory to save trained model weights.
    --split_by_tissue_type: Whether to split the dataset by tissue type.
    --verbose: Whether to print detailed logs during training.
    --learning_rate: Learning rate for the optimizer.
    --epochs: Number of training epochs.

Models:
    - TunableResNet152
    - TunableViT (ViT_B_16)

Classification Variables:
    - "Slide Quality Satisfactory"
    - "Tumor Present"
    - "Informativeness__YN"
    - "Relative Informativeness"
    - "Absolute Informativeness"
    - "Absolute Informativeness Scheme 1"
    - "Absolute Informativeness Scheme 2"
    - "Absolute Informativeness Scheme 3"

Example usage:
    python run_train.py --images_root_dir data/images --labels_root_dir data/labels --train_test_ids_file data/train_test_ids.json --output_dir models --epochs 20 --learning_rate 2.5e-6
"""

from pathlib import Path
import json
from argparse import ArgumentParser

import torch

from thumbnail_classifier.data import get_dataloaders
from thumbnail_classifier.model.tunable_resnet import TunableResNet152
from thumbnail_classifier.model.tunable_vit import TunableViT
from thumbnail_classifier.model.tunable_vit_lrp_base import TunableViTLRPBase
from thumbnail_classifier.model.tunable_vit_lrp_large import TunableViTLRPLarge
from thumbnail_classifier.train import train

if __name__ == "__main__":
    parser = ArgumentParser(description="Train thumbnail classification models.")
    parser.add_argument(
        "--images_root_dir",
        type=Path,
        default=Path("data/thumbnails"),
        help="Root directory for thumbnail images.",
    )
    parser.add_argument(
        "--labels_root_dir",
        type=Path,
        default=Path(
            "/home/co1/wsi/label_analysis/labels_and_annotations/"
            "seer_data_export_BandST_Sec_Review_v2_onto_OneDrive_1_11-10-2023_merged"
        ),
        help="Root directory for labels.",
    )
    parser.add_argument(
        "--train_test_ids_file",
        type=Path,
        default=Path("data/train_test_ids.json"),
        help="JSON file containing train/test splits.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("models"),
        help="Directory to save trained models.",
    )
    parser.add_argument(
        "--split_by_tissue_type",
        action="store_true",
        default=False,
        help="Whether to split the dataset by tissue type.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Whether to print detailed logs during training.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2.5e-6,
        help="Learning rate for the optimizer.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of epochs to train the model.",
    )
    args = parser.parse_args()
    images_root_dir = args.images_root_dir
    labels_root_dir = args.labels_root_dir
    train_test_ids_file = args.train_test_ids_file
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    split_by_tissue_type = args.split_by_tissue_type
    verbose = args.verbose
    learning_rate = args.learning_rate
    epochs = args.epochs

    with open(train_test_ids_file) as f:
        tissue_train_test_splits = json.load(f)
        # Only use train and validation splits for training
        tissue_train_test_splits = {
            tissue_type: {
                "train": tissue_train_test_splits[tissue_type]["train_ids"],
                "validation": tissue_train_test_splits[tissue_type]["test_ids"],
            }
            for tissue_type in tissue_train_test_splits
        }

    dataloaders = get_dataloaders(
        images_root_dir=images_root_dir,
        labels_root_dir=labels_root_dir,
        tissue_data_splits=tissue_train_test_splits,
        split_by_tissue_type=split_by_tissue_type,
        verbose=verbose,
    )

    model_types = {"ResNet152": TunableResNet152, "ViT_B_16": TunableViT , "ViT_LRP_Base": TunableViTLRPBase, "ViT_LRP_Large": TunableViTLRPLarge}
    #model_types =  {"ViT_LRP_Base": TunableViTLRPBase} #, "ViT_LRP_Large": TunableViTLRPLarge}
    for model_type in model_types:
        for tissue_type in dataloaders:
            variables = [
                "Slide Quality Satisfactory",
                "Tumor Present",
                "Informativeness__YN",
                "Relative Informativeness",
                "Absolute Informativeness",
                "Absolute Informativeness Scheme 1",
                "Absolute Informativeness Scheme 2",
                "Absolute Informativeness Scheme 3",
            ]

            for variable in variables:
                print("------------------------------------------------------")
                print(f"Training {model_type} model for {tissue_type} - {variable}")
                num_classes = dataloaders[tissue_type]["train"].dataset.num_classes(
                    variable=variable
                )
                model = model_types[model_type](num_classes).to("cuda")
                model, accuracy = train(
                    model=model,
                    train_dl=dataloaders[tissue_type]["train"],
                    test_dl=dataloaders[tissue_type]["validation"],
                    label_name=variable,
                    epochs=epochs,
                    lr=learning_rate,
                )
                model_save_path = (
                    output_dir / f"{model_type}_{tissue_type}_{variable}.pth"
                )
                model_save_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), model_save_path)
