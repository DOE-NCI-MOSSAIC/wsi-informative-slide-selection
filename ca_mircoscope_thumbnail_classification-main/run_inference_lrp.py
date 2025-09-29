
# Import required libraries for file handling and system path manipulation
from pathlib import Path
import json
import sys

# Add the parent directory to Python path to enable importing from thumbnail_classifier module
sys.path.append(str(Path(".").resolve().parent))

# Import the main inference function from our custom thumbnail classifier package
from thumbnail_classifier.infer_lrp import infer_all_variables

model_name = "ViT_LRP_Base"
working_dir = "/lustre/orion/proj-shared/med117/sajal/feature_extraction/to_transfer/"

images_root_dir = Path(f"{working_dir}/data/thumbnails/")
labels_root_dir = Path(f"/lustre/orion/med117/proj-shared/merged_annotations/seer_data_export_BandST_Sec_Review_v2_onto_OneDrive_1_11-10-2023_merged/")

# Load the train/test split information from JSON file
# This file contains the IDs of samples that were used for training vs testing
# organized by tissue type to ensure proper evaluation
with open(f"{labels_root_dir}/train_test_ids.json") as f:
        tissue_train_test_splits = json.load(f)

# Run inference on all variables using the trained ResNet152 models
# This function will:
# 1. Load the appropriate trained models for each tissue type and classification variable
# 2. Process the test data through each model
# 3. Calculate accuracy metrics for each combination
# 4. Return results for all tissue types and variables
results = infer_all_variables(
    model_name="ViT_LRP_Base",  # Use ResNet152 architecture
    images_root_dir=images_root_dir,  # Path to thumbnail images
    labels_root_dir=labels_root_dir,  # Path to labels and metadata
    tissue_type_2_test_name_2_ids=tissue_train_test_splits,  # Train/test split data
    models_dir=Path(f"{working_dir}/model_dir"),  # Directory containing trained models
)

# Display results in a formatted manner
print("-----------------------------------------------------------------")
print("-----------------------------------------------------------------")
print("Inference completed!")
print("Results (Model - Tissue Type - Variable: Accuracy):")
print("-----------------------------------------------------------------")

# Iterate through results and display each model's performance
# Results contain: (model_name, tissue_type, variable, accuracy)
for model_name, tissue_type, variable, accuracy in results:
    print(f"{model_name} - {tissue_type} - {variable}: {accuracy:.4f}")

print("-----------------------------------------------------------------")
print("-----------------------------------------------------------------")
