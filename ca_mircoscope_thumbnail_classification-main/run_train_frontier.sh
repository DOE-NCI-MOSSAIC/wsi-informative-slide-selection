#!/bin/bash
#SBATCH -A MED117
#SBATCH -J train_run
#SBATCH -o %x-%j.out 
#SBATCH -e %x-%j.err 
#SBATCH -N 1
#SBATCH -p batch
#SBATCH -q debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=0:10:00



#OpenMP settings:
export OMP_NUM_THREADS=1

export TORCH_HOME=/lustre/orion/med117/proj-shared/mayanka/torch_hub
module load rocm/6.4.1
module load miniforge3/23.11.0-0

source /sw/summit/mde/med116_mde/gounley1/forge641api/etc/profile.d/conda.sh

conda activate /lustre/orion/med117/proj-shared/mayanka/forge641apiclone


# Get address of head node
#export MASTER_ADDR=$(hostname -i)


# Needed to bypass MIOpen, Disk I/O Errors
#export MIOPEN_USER_DB_PATH="/tmp/my-miopen-cache"
#export MIOPEN_CUSTOM_CACHE_DIR=${MIOPEN_USER_DB_PATH}
#rm -rf ${MIOPEN_USER_DB_PATH}
#mkdir -p ${MIOPEN_USER_DB_PATH}


#module load rocm/6.3.1
#module load miniforge3/23.11.0-0
#source activate /lustre/orion/proj-shared/med117/sajal/feature_extraction/towards-evaluating-explanations-of-vit/TORCH-ROCM6.3.1_env

# Needed to bypass MIOpen, Disk I/O Errors
export MIOPEN_USER_DB_PATH="/tmp/my-miopen-cache"
export MIOPEN_CUSTOM_CACHE_DIR=${MIOPEN_USER_DB_PATH}
#export MIOPEN_CACHE_DIR=${MIOPEN_USER_DB_PATH}
rm -rf ${MIOPEN_USER_DB_PATH}
mkdir -p ${MIOPEN_USER_DB_PATH}

#echo $MIOPEN_CACHE_DIR
echo $MIOPEN_CUSTOM_CACHE_DIR
echo $MIOPEN_USER_DB_PATH


export HF_HOME=/lustre/orion/proj-shared/med117/gounley1/hfhome
export HF_LOCAL_HOME=/lustre/orion/proj-shared/med117/gounley1/hfhomelocal
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1

export JOB_MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1 | sed 's/^\([^\.]*\)/\1-hsn0/')
export NCCL_SOCKET_IFNAME=hsn
export NCCL_NET_GDR_LEVEL=3
LD_LIBRARY_PATH=/sw/summit/mde/med116_mde/gounley1/aws-ofi-rccl/src/.libs:${LD_LIBRARY_PATH}




srun -n 1 -c 7 --gpus-per-task==1 python run_train.py \
       	--images_root_dir /lustre/orion/med117/proj-shared/camicroscope/images/thumbnails \
	--labels_root_dir /lustre/orion/med117/proj-shared/merged_annotations/seer_data_export_BandST_Sec_Review_v2_onto_OneDrive_1_11-10-2023_merged \
	--train_test_ids_file /lustre/orion/med117/proj-shared/merged_annotations/seer_data_export_BandST_Sec_Review_v2_onto_OneDrive_1_11-10-2023_merged/train_test_ids.json \
       	--output_dir models --epochs 20 \
       	--learning_rate 2.5e-6 
