#!/bin/bash

#SBATCH --job-name=MNIST-noniid2-fix_noniid2-b10-baselineTest-NoFisher
#SBATCH --account=afzya097
#SBATCH --qos=gpu_advanced
#SBATCH --partition=aoraki_gpu_L40
#SBATCH --gres=shard:10
#SBATCH --mem=50GB
#SBATCH --time=70:00:00

#SBATCH -o /projects/sciences/computing/afzya097/15_03_26/19_4_26/src/output/%x-%j.out
#SBATCH -e /projects/sciences/computing/afzya097/15_03_26/19_4_26/src/output/%x-%j.err
module load cuda
###############################################
# Activate conda (project-installed miniconda)
###############################################
source /projects/sciences/computing/afzya097/anaconda3/etc/profile.d/conda.sh
export PYTHONNOUSERSITE=1

conda activate heterofl
export CUDA_VISIBLE_DEVICES=0
###############################################
# Run HeteroFL
###############################################
cd /projects/sciences/computing/afzya097/15_03_26/19_4_26/src

python train_classifier_fed.py \
  --data_name MNIST \
  --model_name conv \
  --control_name 1_10_1.0_non-iid-2_fix_b10_bn_1_1 \
  --prox_mu 0.5 \
  --num_epochs_local 3 \
  --use_fisher_splitting False \
  --num_epochs_global 200
  --n_parallel_clients 10 \
  --use_kd False \
  --print_masks full \
  --num_epochs_global 400