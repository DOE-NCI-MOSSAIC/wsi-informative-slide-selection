from typing import List
from pathlib import Path

from torch.utils.data import Dataset
import pandas as pd
from PIL import Image
from torchvision import transforms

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


class ThumbnailDataset(Dataset):
    def __init__(
        self,
        images_root_dir: Path,
        labels_root_dir: Path,
        token_ids: List[str],
        verbose=False,
    ):
        self.verbose = verbose
        self.images_root_dir = images_root_dir
        token_ids = sorted(token_ids)
        self.image_paths = {}
        for f in sorted(images_root_dir.glob("*.png")):
            token_id = f.name.split("_")[0]
            if token_id in token_ids and f.is_file():
                image_id = f.name.split(".")[0]
                self.image_paths[image_id] = f.absolute()

        labels_df = pd.concat(
            [
                pd.read_csv(f)
                for f in sorted(labels_root_dir.rglob("*.csv"))
                if any(id_ in f.name for id_ in token_ids) and f.is_file()
            ],
            ignore_index=True,
        )

        self.labels_df = self.clean_labels(labels_df)

        assert all(
            image_id in self.image_paths
            for image_id in self.labels_df["Image ID"].values
        ), f"Mismatch between image files and labels. Missing: {set(self.labels_df['Image ID'].values) - set(self.image_paths.keys())}"

    def clean_labels(self, labels_df: pd.DataFrame) -> pd.DataFrame:
        # Make Slide Quality Satisfactory a binary label
        labels_df["Slide Quality Satisfactory"] = (
            labels_df["Slide Quality Satisfactory"]
            .apply(lambda x: 1 if x > 0 else 0)
            .astype(int)
        )

        # Make Tumor Present a binary label
        labels_df["Tumor Present"] = labels_df["Tumor Present"].apply(
            lambda x: 1 if pd.notna(x) and x > 0 else 0
        )

        # Make Informativeness__YN a binary label
        labels_df["Informativeness__YN"] = labels_df["Informativeness__YN"].apply(
            lambda x: 1 if pd.notna(x) and x > 0 else 0
        )

        # Fill relative informativeness nan with 0
        labels_df["Relative Informativeness"] = (
            labels_df["Relative Informativeness"].fillna(0).astype(int)
        )

        # Make absolute informativeness schemes
        # Scheme 1: Uninformative (0, 1, 2) vs Informative (3, 4 5)
        # Scheme 2: Uninformative (0, 1) vs Informative (2, 3, 4, 5)
        # Scheme 3: Uninformative 0 vs Informative (1, 2, 3, 4, 5)
        labels_df["Absolute Informativeness Scheme 1"] = labels_df[
            "Absolute Informativeness"
        ].apply(lambda x: 0 if x < 3 else 1)
        labels_df["Absolute Informativeness Scheme 2"] = labels_df[
            "Absolute Informativeness"
        ].apply(lambda x: 0 if x < 2 else 1)
        labels_df["Absolute Informativeness Scheme 3"] = labels_df[
            "Absolute Informativeness"
        ].apply(lambda x: 0 if x < 1 else 1)

        labels_df = labels_df[
            [
                "Image ID",
                "Slide Quality Satisfactory",
                "Tumor Present",
                "Informativeness__YN",
                "Relative Informativeness",
                "Absolute Informativeness",
                "Absolute Informativeness Scheme 1",
                "Absolute Informativeness Scheme 2",
                "Absolute Informativeness Scheme 3",
            ]
        ]

        if self.verbose:
            print(
                "Slide Quality Satisfactory",
                labels_df["Slide Quality Satisfactory"]
                .value_counts(dropna=False)
                .to_dict(),
            )
            print(
                "Tumor Present",
                labels_df["Tumor Present"].value_counts(dropna=False).to_dict(),
            )
            print(
                "Informativeness__YN",
                labels_df["Informativeness__YN"].value_counts(dropna=False).to_dict(),
            )
            print(
                "Relative Informativeness",
                labels_df["Relative Informativeness"]
                .value_counts(dropna=False)
                .to_dict(),
            )
            print(
                "Absolute Informativeness",
                labels_df["Absolute Informativeness"]
                .value_counts(dropna=False)
                .to_dict(),
            )
            print(
                "Absolute Informativeness Scheme 1",
                labels_df["Absolute Informativeness Scheme 1"]
                .value_counts(dropna=False)
                .to_dict(),
            )
            print(
                "Absolute Informativeness Scheme 1",
                labels_df["Absolute Informativeness Scheme 2"]
                .value_counts(dropna=False)
                .to_dict(),
            )
            print(
                "Absolute Informativeness Scheme 1",
                labels_df["Absolute Informativeness Scheme 3"]
                .value_counts(dropna=False)
                .to_dict(),
            )

        return labels_df

    def num_classes(self, variable):
        return len(self.labels_df[variable].unique())

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_id = self.labels_df.iloc[idx]["Image ID"]

        # Following: https://pytorch.org/hub/pytorch_vision_resnet/
        image = Image.open(self.image_paths[image_id])
        preprocess = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
        image_tensor = preprocess(image)

        # WSI file name,Token ID,Image ID,Tumor Site Code and Label,Slide Quality Satisfactory,
        # Tumor Present,Tumor Histology Accurate,Informativeness__YN,Relative Informativeness,Absolute Informativeness,
        # Tumor Histology Corrected,Level,Tumor ROI Filename,Annotating Pathologist,Export Date,Last Annotation Date

        image_info = self.labels_df[self.labels_df["Image ID"] == image_id].to_dict(
            orient="records"
        )[0]
        image_info["image"] = image_tensor
        return image_info
