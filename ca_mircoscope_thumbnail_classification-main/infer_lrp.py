from pathlib import Path
import warnings

import torch
from torch import nn, utils
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from thumbnail_classifier.data import get_dataloaders
from thumbnail_classifier.model import model_name_2_class
from thumbnail_classifier.data.thumbnail_dataset import variables
import csv
from datetime import datetime
from sklearn.metrics import log_loss


def infer_all_variables(
    model_name: dict,
    images_root_dir: Path,
    labels_root_dir: Path,
    tissue_type_2_test_name_2_ids: dict,
    device="cuda",
    models_dir=Path("../models"),
):
    dataloaders = get_dataloaders(
        images_root_dir=images_root_dir,
        labels_root_dir=labels_root_dir,
        tissue_data_splits=tissue_type_2_test_name_2_ids,
        split_by_tissue_type=True,
        verbose=True,
        batch_size=4,
    )
    results = []
    model_class = model_name_2_class[model_name]
    all_metrics_df = pd.DataFrame()
    per_image_results_all_df = pd.DataFrame()
    for tissue_type in dataloaders:
        print()
        print(f"Inferring models for {tissue_type}")
        train_dataloader = dataloaders[tissue_type]["train_ids"]
        test_dataloader = dataloaders[tissue_type]["test_ids"]
        for variable in variables:
            print(f"Inferring variable: {variable}")
            num_classes = train_dataloader.dataset.num_classes(variable=variable)
            '''
            model = model_class(num_out_features=num_classes)
            model_path = models_dir / f"{model_name}_{tissue_type}_{variable}.pth"
            '''
            # Load model
            model = model_class(num_out_features=num_classes)
            model_path = models_dir / f"model_{tissue_type}_{variable}.pth.tar"
            
            state_dict = torch.load(model_path)['state_dict']
            compatible_state_dict = {}
            for state in state_dict:
                compatible_state_dict[f"vit.{state}"] = state_dict[state]

            
            #print(state_dict)
            model.load_state_dict(compatible_state_dict)
            model.eval()
            model.to(device)
            accuracy, precision, recall, f1, predictions, labels, per_image_results_df = infer_model(
                model, test_dataloader, variable, device
            )
            print(f"Accuracy for {variable}: {accuracy}")
            print(f"Precision for {variable}: {precision}")
            print(f"Recall for {variable}: {recall}")
            print(f"F1-score for {variable}: {f1}")
            all_metrics_df = pd.concat([
                all_metrics_df,
                pd.DataFrame([{
                    "model_name": model_name,
                    "tissue_type": tissue_type,
                    "variable": variable,
                    "accuracy": accuracy,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                }])
            ], ignore_index=True)

            per_image_results_df["model_name"] = model_name
            per_image_results_df["tissue_type"] = tissue_type
            per_image_results_df["variable"] = variable
            per_image_results_all_df = pd.concat([per_image_results_all_df, per_image_results_df], ignore_index=True)


            results.append((model_name, tissue_type, variable, accuracy))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not os.path.exists("output_metrics"):
        os.makedirs("output_metrics")
    all_metrics_csv_filename = Path("output_metrics") / f"all_metrics_{timestamp}.csv"
    all_metrics_df.to_csv(all_metrics_csv_filename, index=False)
    per_image_csv_filename = Path("output_metrics") / f"per_image_results_{timestamp}.csv"
    per_image_results_all_df.to_csv(per_image_csv_filename, index=False)
    return results


def infer_model(
    model: nn.Module,
    test_dl: utils.data.DataLoader,
    label_name: str,
    device="cuda",
):
    # Set the model to evaluation mode
    model.eval()
    image_ids = []
    predictions = []
    softmax_scores = []
    labels = []

    with torch.no_grad():
        for batch in test_dl:
            image_ids.extend(batch["Image ID"])
            images = batch["image"].to(device)
            # Forward pass
            outputs = model(images).softmax(dim=-1)
            softmax_scores.append(outputs.cpu().numpy())
            predictions.append(outputs.argmax(dim=-1).cpu().numpy())
            labels.append(batch[label_name].cpu().numpy())

    # Convert predictions and labels to numpy arrays
    softmax_scores = np.concatenate(softmax_scores)
    predictions = np.concatenate(predictions)
    labels = np.concatenate(labels)
    # Calculate model metrics
    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, average="weighted", zero_division=0)
    recall = recall_score(labels, predictions, average="weighted", zero_division=0)
    f1 = f1_score(labels, predictions, average="weighted", zero_division=0)

    # Calculate metrics per image
    # Calculate log loss
    # Calculate log loss per record
    loglosses = []
    for i in range(len(labels)):
        label = labels[i]
        score = softmax_scores[i]
        # log_loss expects 2D array for y_pred and 1D for y_true
        logloss = log_loss([label], [score], labels=list(range(len(score))))
        loglosses.append(logloss)
    per_image_results_df = pd.DataFrame({
        "image_id": image_ids,
        "true_label": labels,
        "predicted_label": predictions,
        "logloss": loglosses,
        "softmax_scores": list(softmax_scores),
    })
    
    print(f"Accuracy: {accuracy}, Precision: {precision}, Recall: {recall}, F1-score: {f1}")

    return accuracy, precision, recall, f1, predictions, labels, per_image_results_df


