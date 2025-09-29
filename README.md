# WSI Informative Slide Selection

This repository bundles two parts used for training and visualizing explanations for whole-slide-image (WSI) thumbnail classification:

- `ca_mircoscope_thumbnail_classification-main` — thumbnail classifier code (training, inference, models). See `ca_mircoscope_thumbnail_classification-main/README.md` for installation, usage, and model details.
- `ca-microscope-explanations-main` — scripts to create and visualize explanation maps and overlay pathologist annotations. See `ca-microscope-explanations-main/README.md` for commands and details.

Quick pointers
- Train thumbnail classifiers: check `ca_mircoscope_thumbnail_classification-main/run_train.py` and that folder's README.
- Create explanations and visualizations: see `ca-microscope-explanations-main/create_explanations_modular.py` and `create_visualizations.py`.
