#!/bin/bash

#SBATCH --job-name=cifar10-0.5-noniid2_a1-b1-c3-d3-e2_FA0.2_CFA0.4-DPW0.1-CT0.2-GFA0.1-19-4-26
#SBATCH --account=afzya097
#SBATCH --qos=gpu_advanced
#SBATCH --partition=aoraki_gpu_L40
#SBATCH --gres=shard:10
#SBATCH --mem=50GB
#SBATCH --time=144:00:00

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
  --data_name CIFAR10 \
  --model_name resnet18 \
  --control_name 1_10_1.0_non-iid-2_fix_a1-b1-c3-d3-e2_bn_1_1 \
  --scheduler_name CosineAnnealingLR \
  --freeze_bn_stats True \
  --use_fisher_splitting True \
  --fisher_selection_mode class \
  --fisher_ema_alpha 0.2 \
  --class_fisher_ema_alpha 0.4 \
  --fisher_warmup_rounds 150 \
  --gap_fisher_alpha 0.1 \
  --gap_alpha_ramp_rounds 80 \
  --coverage_tolerance 0.2 \
  --coverage_decay 0.99 \
  --rotation_interval 2 \
  --diversity_penalty_weight 0.1 \
  --a4_ramp_rounds 30 \
  --prox_mu 0.5 \
  --use_rate_weighted_fedavg True \
  --n_parallel_clients 10 \
  --use_kd False \
  --print_masks full \
  --num_epochs_global 800
   