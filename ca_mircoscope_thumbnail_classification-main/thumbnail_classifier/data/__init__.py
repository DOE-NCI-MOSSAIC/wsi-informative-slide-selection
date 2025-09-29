from typing import Dict, List
from pathlib import Path

from torch.utils.data import DataLoader

from thumbnail_classifier.data.thumbnail_dataset import ThumbnailDataset


def get_dataloaders(
    images_root_dir: Path,
    labels_root_dir: Path,
    tissue_data_splits: Dict,
    split_by_tissue_type: bool = False,
    batch_size=32,
    shuffle=True,
    verbose=False,
) -> Dict[str, Dict[str, DataLoader]]:

    def make_dataloader(name: str, ids: List[str]) -> DataLoader:
        if verbose:
            print(f"Assembling {name} dataset")
        dataset = ThumbnailDataset(
            images_root_dir=images_root_dir,
            labels_root_dir=labels_root_dir,
            token_ids=ids,
            verbose=verbose,
        )
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=True)
        return dataloader

    dataloaders = {}
    if split_by_tissue_type:
        for tissue_type in tissue_data_splits:
            if verbose:
                print("------------------------------------------------------")
                print(f"Assembling dataloaders for {tissue_type}")
            dataloaders[tissue_type] = {}
            for name, ids in tissue_data_splits[tissue_type].items():
                dataloaders[tissue_type][name] = make_dataloader(name, ids)
    else:
        if verbose:
            print("------------------------------------------------------")
            print(f"Assembling dataloaders for all tissue types")
        ids_splits = {}
        for tissue_type in tissue_data_splits:
            for name, ids in tissue_data_splits[tissue_type].items():
                ids_splits.setdefault(name, []).extend(ids)
        dataloaders = {"all_tissue_types": {}}
        for name, ids in ids_splits.items():
            dataloaders["all_tissue_types"][name] = make_dataloader(name, ids)

    return dataloaders
