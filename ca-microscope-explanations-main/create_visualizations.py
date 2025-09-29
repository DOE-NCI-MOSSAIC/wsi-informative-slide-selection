import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import cv2
import argparse
import torchvision.transforms as transforms

sys.path.append("/lustre/orion/proj-shared/med117/sajal/feature_extraction/restructured_fe/towards-evaluating-explanations-of-vit")
sys.path.append("/lustre/orion/proj-shared/med117/sajal/feature_extraction/restructured_fe/annotations_viz_tool")

from utils_explain.visualize import show_mask_on_image
from thumbnail_annotations import annotate
from pathlib import Path
import json

from matplotlib import pyplot as plt
from PIL import Image
import numpy as np


img_dir = Path("annotated_thumbnails")
# Identify annotations dir
annotations_dir = Path("/lustre/orion/proj-shared/med117/merged_annotations/seer_data_export_BandST_Sec_Review_v2_onto_OneDrive_1_11-10-2023_merged")

annot_paths = ["/lustre/orion/proj-shared/med117/hansonha/camicroscope/NCIExports/seer_data_export_Hemato", "/lustre/orion/proj-shared/med117/hansonha/camicroscope/NCIExports/seer_data_export_BoneandSoftTissue", "/lustre/orion/proj-shared/med117/hansonha/camicroscope/NCIExports/seer_data_export_SolidTumor"]

def annotate(image_name):
    # Identify thumbnails dir
    #img_dir = Path("/lustre/orion/proj-shared/med117/camicroscope/images/thumbnails")
    # Identify annotations dir
    annotations_dir = Path("/lustre/orion/proj-shared/med117/merged_annotations/seer_data_export_BandST_Sec_Review_v2_onto_OneDrive_1_11-10-2023_merged")
    annotations_dir = Path("/lustre/orion/proj-shared/med117/hansonha/camicroscope/NCIExports/")

    thumbnail_path = image_name #img_dir / img_name
    # Get corresponding annotations path if it exists
    img_name=image_name.split("/")[-1]
    annotation_glob_path = str(annotations_dir / "*" / "*" / img_name.replace('png','json'))
    #print(annotation_glob_path)
    annotation_paths_found = glob.glob(annotation_glob_path)
    if not annotation_paths_found:
        raise Exception(f"No annotation file found at {annotations_path}")
    annotations_path = annotation_paths_found[0]
    print(thumbnail_path, annotations_path)
    
    #try:
    img = annotate_with_poly(thumbnail_path, annotations_path)
    print(f"Successfully annotated {thumbnail_path}")
    #except:
    #    print("Failed to annotate")
    #img.save(image_path)
    

def create_viz(args, explanations_file, output_dir):
    tokens = explanations_file[:-4].split("_")
    scheme = tokens[-2]
    cancer_type = tokens[-1]
    print(f"scheme and cancer_type = {scheme}, {cancer_type}")
    image_ids = np.load(f"{args.image_ids}/{cancer_type}-{scheme}.npy")

    #explanations_name = 'explanations_bone_and_soft'
    #explanations_file = f'{explanations_name}.npz'
    explanations = np.load(explanations_file)
    print(f'Loaded explanations from {explanations_file} {explanations}')

    x_batch = explanations['x_batch']
    y_batch = explanations['y_batch']
    a_batch_lrp = explanations['a_batch_lrp']
    a_batch_attn_mean = explanations['a_batch_attn_mean']
    a_batch_attn_min = explanations['a_batch_attn_min']
    a_batch_attn_max = explanations['a_batch_attn_max']
    #a_batch_lime = explanations['a_batch_lime']
    CLS2IDX = {0: 'first_option', 1: 'second_option', 2: "third_option"}

    # Set the directory path
    
    main_directory = f"{output_dir}/{cancer_type}-{scheme}" #f'images_{explanations_name}_128'

    # Create the main directory if it doesn't exist
    if not os.path.exists(main_directory):
        os.makedirs(main_directory)

    explanations = [a_batch_lrp, a_batch_attn_mean, a_batch_attn_min,\
        a_batch_attn_max, x_batch]
    names = ['LRP', 'Attention_mean', 'Attention_min',\
        'Attention_max', 'Original']

    print(f'Generating explanation images... for {explanations_file}')
    for explanation, name in zip(explanations, names):
        #print(explanation, name)
        explanation_directory = os.path.join(main_directory, name)
        if not os.path.exists(explanation_directory):
            os.makedirs(explanation_directory)
    
        for i in range(explanation.shape[0]):
            #print(f"i = {i}")
            # Get the true class of the image
            true_class = y_batch[i] #CLS2IDX[y_batch[i]]
            original_image = x_batch[i].transpose(1, 2, 0)
            print(f"SD: shape = {original_image.shape}")
            
            if os.path.exists(f"annotated_thumbnails/{image_ids[i]}.png"):
                print(f"SD: reading annotated_thumbnails/{image_ids[i]}.png")
                original_image = np.array(Image.open(f"annotated_thumbnails/{image_ids[i]}.png"))
                print(f"SD: annotated shape = {original_image.shape}")
            
            # Create the subdirectory for the true class if it doesn't exist
            class_directory = os.path.join(explanation_directory, f'class_{true_class}')
            if not os.path.exists(class_directory):
                os.makedirs(class_directory)
            

            # Create the figure
            fig, ax = plt.subplots(figsize=(5, 5))
            if name == 'Original':
                img = show_mask_on_image(original_image)
            else:
                img = show_mask_on_image(original_image, explanation[i])
            print("SD: original shape =", original_image.shape)
            print(f"SD: masked image shape = {img.shape}")
            to_pil_image = transforms.ToPILImage()
            img = to_pil_image(img)
            img.save(os.path.join(class_directory, f'{image_ids[i]}.png'))
            '''
            plt.axis('off')
            # Save the figure in the subdirectory for the true class
            plt.savefig(os.path.join(class_directory, f'{image_ids[i]}.png'), bbox_inches='tight', pad_inches=0)
            plt.close(fig)
            #try:
            #annotate(os.path.join(class_directory, f'{image_ids[i]}.png'))
            #except:
            #    print(f"Couldn't annotate {image_ids[i]}.png'")
            '''

import glob
import time


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--explanations_dir', type=str, default='explanations',
                        help='directory to explanations files')
    parser.add_argument('--model_dir', type=str, default='model_dir',
                        help='directory to model checkpoint')
    parser.add_argument('--output_dir', type=str, default='outputs',
                        help='directory to output images')
    parser.add_argument('--image_ids', type=str, default='image_ids',
                        help='image ids directory')
    


    args = parser.parse_args()

    explanations_files = glob.glob(f"{args.explanations_dir}/*")
    output_dir = args.output_dir

    for explanations_file in explanations_files:
        print(explanations_file)
        #break
        print()
        create_viz(args, explanations_file, output_dir)
        '''
        try:
            create_viz(explanations_file, output_dir)
            print(f"Created viz for {explanations_file}")
        except:
            print(f"Could not create viz for {explanations_file}")
        '''
    #break
