import os
from PIL import Image
import torchvision.transforms as transforms
import torch
import numpy as np
import random
import einops
import sys
import argparse

sys.path.append("/lustre/orion/proj-shared/med117/sajal/feature_extraction/restructured_fe/towards-evaluating-explanations-of-vit")

from modules.layers_ours import Linear
from baselines.ViT.ViT_LRP import vit_base_patch16_224 as vit_LRP_base
from baselines.ViT.ViT_explanation_generator import LRP
from utils_explain.visualize import generate_lrp, generate_lime, generate_attn
from utils_explain.preprocess import preprocess_batch
import sys

sys.path.append("/lustre/orion/proj-shared/med117/sajal/ca_mircoscope_thumbnail_classification/")

from thumbnail_classifier.data import get_dataloaders
from thumbnail_classifier.model.tunable_resnet import TunableResNet152
from thumbnail_classifier.model.tunable_vit import TunableViT
from thumbnail_classifier.train import train
from pathlib import Path
import json

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')


normalize = transforms.Normalize(mean=[0.56, 0.56, 0.56], std=[0.21, 0.21, 0.21])

def get_data_loaders():
    images_root_dir = Path("data/thumbnails")
    labels_root_dir = Path(
        "/lustre/orion/proj-shared/med117/merged_annotations/seer_data_export_BandST_Sec_Review_v2_onto_OneDrive_1_11-10-2023_merged"
    )

    with open("data/train_test_ids.json") as f:
        tissue_train_test_splits = json.load(f)

    dataloaders = get_dataloaders(
        images_root_dir=images_root_dir,
        labels_root_dir=labels_root_dir,
        tissue_train_test_splits=tissue_train_test_splits,
        split_by_tissue_type=True,
        verbose=True,
    )
    print(dataloaders)
    return dataloaders

def batch_predict(images):
    model.eval()
    images = einops.rearrange(images, 'b h w c -> b c h w')
    batch = torch.Tensor(np.stack(images))

    model.to(device)
    batch = batch.to(device)

    logits = model(batch)
    probs = torch.softmax(logits, dim=1)
    return probs.detach().cpu().numpy()

def get_pil_transform():
    transf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224)
    ])    

    return transf

def get_preprocess_transform():
    transf = transforms.Compose([
        transforms.ToTensor(),
        normalize
    ])

    return transf    

def create_explanation(args, scheme, model_name, cancer_type, device):
    pil_transform = get_pil_transform()
    preprocess_transform = get_preprocess_transform()

    transform = transforms.Compose([
        pil_transform,
        preprocess_transform
    ])

    



    N = 100 # Number of samples to take from each class

    # set all seeds from random, numpy, torch, etc. to make sure results are reproducible
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    x_batches, y_batches = [], []
    data_loaders = get_data_loaders()
    tissue_types = []

    for tissue_type in data_loaders:
        print(f"SD: reading tissue from {tissue_type}")
        tissue_types.append(tissue_type)

    data_loader = data_loaders[f'seer_data_export_{cancer_type}']['train']
    print(f"Data loader = {len(data_loader)}")
    num_classes = data_loader.dataset.num_classes(variable=scheme)
    #num_classes = dataloaders[tissue_type]["train"].dataset.num_classes(
    #                            variable=variable)

    # Load model
    model = vit_LRP_base().to(device)
    print(f"Inspecting {model.head.in_features}, {num_classes}")
    model.head = Linear(model.head.in_features, num_classes).to(device)
    print(f"SD: loaded model = {model}")
    model.load_state_dict(torch.load(model_name)['state_dict'])
    
    attribution_generator = LRP(model)
    model.eval()
    image_ids = []

    for i, batch in enumerate(data_loader):
        print(f"SD: reading batch idx = {i}")
        if scheme not in batch:
            print(f"Invalid scheme {scheme}")
            return
        #batch['image'] = trans_images = [transform(image) for image in batch['image']]
        x_batches.append(batch['image'])
        y_batches.append(batch[scheme]) #['Absolute Informativeness Scheme 1'])
        image_ids.extend(batch['Image ID'])
        print(len(x_batches), x_batches[0].shape)
        if i == 1:
            print(f"Read {len(x_batches)} examples")
            break
     
    image_ids = np.array(image_ids)
    np.save(f'{args.image_ids_dir}/{cancer_type}-{scheme}.npy', image_ids)
    #arr = np.load(f'image_ids/{cancer_type}-{scheme}.npy')
     
    x_batch = torch.cat(x_batches)
    y_batch = torch.cat(y_batches)

    N = len(x_batches)
    print("Train data shape =", x_batch.shape, y_batch.shape)

    np_x_batch = x_batch.numpy()
    np_y_batch = y_batch.numpy()

    print('Generating explanations...')
    np_a_batch_lrp = generate_lrp(x_batch, attribution_generator=attribution_generator)
    np_a_batch_attn_mean = generate_attn(x_batch, model, head_fusion='mean', discard_ratio=0, device=device)
    np_a_batch_attn_min = generate_attn(x_batch, model, head_fusion='min', discard_ratio=0, device=device)
    np_a_batch_attn_max = generate_attn(x_batch, model, head_fusion='max', discard_ratio=0.99, device=device)
    #np_a_batch_lime = generate_lime(x_batch, batch_predict=batch_predict)

    np.savez(f'{args.explanations_dir}/explanations_{scheme}_{cancer_type}.npz', x_batch=np_x_batch, y_batch=np_y_batch,
    a_batch_lrp=np_a_batch_lrp, a_batch_attn_mean=np_a_batch_attn_mean,\
    a_batch_attn_min=np_a_batch_attn_min, a_batch_attn_max=np_a_batch_attn_max)
    

import glob
import time

def main(args):
    model_names = glob.glob(f"{args.model_dir}/*")
    
    for model_name in model_names:
     
        print(f"SD: Processing model - {model_name}")
        tokens = model_name.split("_")
        #print(tokens, len(tokens))
        print(f"SD: Model name = {model_name}")
        if len(model_name.split("_")) < 6:
            continue
        cancer_type = model_name.split("_")[5]
        if cancer_type not in ["Hemato", "BoneandSoftTissue", "Solid Tumor"]:
            print(f"Not going to process for {cancer_type}")
            continue

        scheme = model_name.split("_")[6].split(".")[0]
        print(f"scheme = {scheme}, tissue = {cancer_type}")
   
        #break 
        start = time.time()
    
        try:
            create_explanation(args, scheme, model_name, cancer_type, args.device)
        except:
            print(f"Failed for {scheme} {cancer_type}")
        break
    
        duration = time.time() - start
    
        print("Created explanation for", model_name, cancer_type, duration)
   

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', type=str, default='model_dir',
                        help='saved model directory')
    parser.add_argument('--output_dir', type=str, default="explanations",
                        help='directory path of explanations files')
    parser.add_argument('--val_dir', type=str, default=None,
                        help='directory path of val dataset')
    parser.add_argument('--test_dir', type=str, default=None,
                        help='directory path of test dataset')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'])
    parser.add_argument('--image_ids_dir', type=str, default='image_ids')
    parser.add_argument('--explanations_dir', type=str, default='explanations')
    


    args = parser.parse_args()
    main(args)
