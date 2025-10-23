#!/bin/bash

# Training script for Deconfounded MOTCat
#
# This script trains the MOTCat model with deconfounding capabilities
# to remove the influence of confounding factors (age, gender, etc.)
#
# Author: Claude Code
# Date: 2025-10-23

# ===== Configuration =====

# Data paths
DATA_ROOT_DIR="/path/to/BRCA/x20"  # Update this to your WSI feature path
SPLIT_DIR="tcga_brca"

# Model configuration
MODEL_TYPE="motcat_deconf"
MODE="coattn"
FUSION="concat"
APPLY_SIG=true

# Deconfounding configuration
DECONF_METHOD="adversarial"  # Options: adversarial, orthogonal, residual, propensity, combined
LAMBDA_DECONF=0.1  # Deconfounding loss weight
DECONF_STAGE="both"  # Options: early, late, both

# Training configuration
MAX_EPOCHS=20
BATCH_SIZE=1
GC=32
LR=2e-4
REG=1e-5
LAMBDA_REG=1e-4

# OT configuration
BS_MICRO=16384
OT_IMPL="pot-uot-l2"
OT_REG=0.1
OT_TAU=0.5

# Cross-validation
K=5
K_START=-1
K_END=-1

# Other
SEED=1
RESULTS_DIR="./results_deconf"
LOG_DATA=true

# ===== Experiment 1: Baseline (No Deconfounding) =====
echo "=========================================="
echo "Experiment 1: Baseline MOTCat (No Deconfounding)"
echo "=========================================="

CUDA_VISIBLE_DEVICES=0 python main_deconf.py \
    --data_root_dir ${DATA_ROOT_DIR} \
    --split_dir ${SPLIT_DIR} \
    --model_type motcat \
    --mode ${MODE} \
    --fusion ${FUSION} \
    --apply_sig \
    --max_epochs ${MAX_EPOCHS} \
    --batch_size ${BATCH_SIZE} \
    --gc ${GC} \
    --lr ${LR} \
    --reg ${REG} \
    --reg_type None \
    --lambda_reg ${LAMBDA_REG} \
    --use_micro_batch \
    --bs_micro ${BS_MICRO} \
    --ot_impl ${OT_IMPL} \
    --ot_reg ${OT_REG} \
    --ot_tau ${OT_TAU} \
    --k ${K} \
    --k_start ${K_START} \
    --k_end ${K_END} \
    --seed ${SEED} \
    --results_dir ${RESULTS_DIR}/baseline \
    --exp_code baseline_motcat \
    --log_data

# ===== Experiment 2: Adversarial Deconfounding =====
echo ""
echo "=========================================="
echo "Experiment 2: Adversarial Deconfounding"
echo "=========================================="

CUDA_VISIBLE_DEVICES=0 python main_deconf.py \
    --data_root_dir ${DATA_ROOT_DIR} \
    --split_dir ${SPLIT_DIR} \
    --model_type motcat_deconf \
    --mode ${MODE} \
    --fusion ${FUSION} \
    --apply_sig \
    --max_epochs ${MAX_EPOCHS} \
    --batch_size ${BATCH_SIZE} \
    --gc ${GC} \
    --lr ${LR} \
    --reg ${REG} \
    --reg_type None \
    --lambda_reg ${LAMBDA_REG} \
    --use_micro_batch \
    --bs_micro ${BS_MICRO} \
    --ot_impl ${OT_IMPL} \
    --ot_reg ${OT_REG} \
    --ot_tau ${OT_TAU} \
    --deconf_method adversarial \
    --lambda_deconf ${LAMBDA_DECONF} \
    --deconf_stage both \
    --k ${K} \
    --k_start ${K_START} \
    --k_end ${K_END} \
    --seed ${SEED} \
    --results_dir ${RESULTS_DIR}/adversarial \
    --exp_code motcat_adv_deconf \
    --log_data

# ===== Experiment 3: Orthogonal Projection Deconfounding =====
echo ""
echo "=========================================="
echo "Experiment 3: Orthogonal Projection Deconfounding"
echo "=========================================="

CUDA_VISIBLE_DEVICES=0 python main_deconf.py \
    --data_root_dir ${DATA_ROOT_DIR} \
    --split_dir ${SPLIT_DIR} \
    --model_type motcat_deconf \
    --mode ${MODE} \
    --fusion ${FUSION} \
    --apply_sig \
    --max_epochs ${MAX_EPOCHS} \
    --batch_size ${BATCH_SIZE} \
    --gc ${GC} \
    --lr ${LR} \
    --reg ${REG} \
    --reg_type None \
    --lambda_reg ${LAMBDA_REG} \
    --use_micro_batch \
    --bs_micro ${BS_MICRO} \
    --ot_impl ${OT_IMPL} \
    --ot_reg ${OT_REG} \
    --ot_tau ${OT_TAU} \
    --deconf_method orthogonal \
    --lambda_deconf ${LAMBDA_DECONF} \
    --deconf_stage both \
    --k ${K} \
    --k_start ${K_START} \
    --k_end ${K_END} \
    --seed ${SEED} \
    --results_dir ${RESULTS_DIR}/orthogonal \
    --exp_code motcat_orth_deconf \
    --log_data

# ===== Experiment 4: Residual Deconfounding =====
echo ""
echo "=========================================="
echo "Experiment 4: Residual Deconfounding"
echo "=========================================="

CUDA_VISIBLE_DEVICES=0 python main_deconf.py \
    --data_root_dir ${DATA_ROOT_DIR} \
    --split_dir ${SPLIT_DIR} \
    --model_type motcat_deconf \
    --mode ${MODE} \
    --fusion ${FUSION} \
    --apply_sig \
    --max_epochs ${MAX_EPOCHS} \
    --batch_size ${BATCH_SIZE} \
    --gc ${GC} \
    --lr ${LR} \
    --reg ${REG} \
    --reg_type None \
    --lambda_reg ${LAMBDA_REG} \
    --use_micro_batch \
    --bs_micro ${BS_MICRO} \
    --ot_impl ${OT_IMPL} \
    --ot_reg ${OT_REG} \
    --ot_tau ${OT_TAU} \
    --deconf_method residual \
    --lambda_deconf ${LAMBDA_DECONF} \
    --deconf_stage both \
    --k ${K} \
    --k_start ${K_START} \
    --k_end ${K_END} \
    --seed ${SEED} \
    --results_dir ${RESULTS_DIR}/residual \
    --exp_code motcat_res_deconf \
    --log_data

echo ""
echo "=========================================="
echo "All experiments completed!"
echo "Results saved to: ${RESULTS_DIR}"
echo "=========================================="
