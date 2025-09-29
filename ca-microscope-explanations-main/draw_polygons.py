from pathlib import Path
from glob import glob
import json
import sys

from matplotlib import pyplot as plt
from PIL import Image
import numpy as np
import torchvision.transforms as transforms

sys.path.append("/lustre/orion/proj-shared/med117/sajal/feature_extraction/restructured_fe/annotations_viz_tool")
from thumbnail_annotations import annotate

img_dir = Path("data/thumbnails")
annotations_dir = Path("/lustre/orion/proj-shared/med117/hansonha/camicroscope/NCIExports/")

preprocess = transforms.Compose(
            [
                #transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                #transforms.Normalize(
                #    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                #),
            ]
        )

def annotate_all():
    image_files = glob(f"{img_dir}/*.png")
    print(len(image_files))
    #img_name = "66ZF00007601_01_04.png"
    s, f = 0, 0
    for thumbnail_path in image_files:
        #thumbnail_path = img_dir / img_name
        img_name = thumbnail_path.split("/")[-1]
        print(thumbnail_path, img_name)
        # Get corresponding annotations path if it exists
        annotation_glob_path = str(annotations_dir / "*" / "*" / img_name.replace('png','json'))
        annotation_paths_found = glob(annotation_glob_path)
        

        if not annotation_paths_found:
            #raise Exception(f"No annotation file found at {annotations_path}")
            print("not found")
            continue
        annotations_path = annotation_paths_found[0]
        ''' 
        img = preprocess(Image.fromarray(annotate(thumbnail_path, annotations_path)))
        img.save(f"annotated_thumbnails/{img_name}")
        '''

        try:
            
            img_tensor = preprocess(Image.fromarray(annotate(thumbnail_path, annotations_path)))
            to_pil_image = transforms.ToPILImage()
            img = to_pil_image(img_tensor)
            
            #img = annotate(thumbnail_path, annotations_path)
            img.save(f"annotated_thumbnails/{img_name}")
            s += 1
            print("Successful")
        
        except:
            print("Failed to create annotation")
            f += 1
        
    print(f"Succesful = {s}, Failed = {f}")

def count_all(directory):
    files = glob(f"{directory}/*/*.json")
    empty_count = 0
    for f in files:
        with open(f, "r") as reader:
            for line in reader:
                if "[]" in line or "[ ]" in line:
                    empty_count += 1
                break

    #print(files)
    return len(files), empty_count, len(files) - empty_count
    

directories = ["/lustre/orion/proj-shared/med117/hansonha/camicroscope/NCIExports/seer_data_export_Hemato", "/lustre/orion/proj-shared/med117/hansonha/camicroscope/NCIExports/seer_data_export_BoneandSoftTissue", "/lustre/orion/proj-shared/med117/hansonha/camicroscope/NCIExports/seer_data_export_SolidTumor"]

for d in directories:
    print(count_all(d))
annotate_all()
#plt.imshow(img)
