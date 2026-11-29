#!/usr/bin/env bash
# Precompute reusable LanguageBind [256, 1024] image embeddings + pre-tokenized text
# directly onto the HDD (/home/aitech/hdd/videollava_embeddings).
#
# Usage:
#   bash scripts/precompute_hdd_cache.sh text              # CPU-only Stage 1 text (~300 MB, safe while GPUs train)
#   bash scripts/precompute_hdd_cache.sh subsets           # Create 10k/50k/100k Stage 1 ablation JSON subsets
#   bash scripts/precompute_hdd_cache.sh images            # Multi-GPU Stage 1 [256, 1024] fp16 visual cache
#   bash scripts/precompute_hdd_cache.sh all               # Run Stage 1 text + subsets + images
#   bash scripts/precompute_hdd_cache.sh finetune_text     # CPU-only Stage 2 text cache (finetune_text.h5)
#   bash scripts/precompute_hdd_cache.sh finetune_subsets  # Create 10k/50k/100k Stage 2 ablation JSON subsets
#   bash scripts/precompute_hdd_cache.sh finetune_images   # Multi-GPU Stage 2 [256, 1024] pre-projector visual cache
#   bash scripts/precompute_hdd_cache.sh finetune_all      # Run Stage 2 finetune_subsets + finetune_text + finetune_images
#   bash scripts/precompute_hdd_cache.sh eval <json_path> <image_folder> <split_name>

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate videollava

export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

DATA_BASE="${DATA_BASE:-/home/aitech/hdd/videollava_data}"
if [ -z "${FINETUNE_DATA_BASE:-}" ]; then
    if [ -f "${PROJECT_ROOT}/llava_all_image_video/ft_json/llava_image_tune_.json" ]; then
        FINETUNE_DATA_BASE="${PROJECT_ROOT}/llava_all_image_video"
    else
        FINETUNE_DATA_BASE="${DATA_BASE}"
    fi
fi
CACHE_OUT="${CACHE_OUT:-/home/aitech/hdd/videollava_embeddings}"
MODEL_PATH="${MODEL_PATH:-/home/aitech/hdd/videollava_models/vicuna-7b-v1.5}"
IMAGE_TOWER="${IMAGE_TOWER:-/home/aitech/hdd/videollava_models/LanguageBind_Image}"
NUM_WORKERS="${NUM_WORKERS:-8}"
IMAGE_BATCH_SIZE="${IMAGE_BATCH_SIZE:-192}"
IMAGES_PER_SHARD="${IMAGES_PER_SHARD:-20000}"

mkdir -p "${CACHE_OUT}"

MODE="${1:-help}"

run_text() {
    echo ">>> Pre-tokenizing pretrain text (CPU-only, compact ~300 MB) -> ${CACHE_OUT}"
    CUDA_VISIBLE_DEVICES="" python3 scripts/precompute_embeddings.py \
        --action text \
        --split pretrain \
        --image_only \
        --drive_base "${DATA_BASE}" \
        --output_dir "${CACHE_OUT}" \
        --model_name_or_path "${MODEL_PATH}" \
        --no_staging
}

run_subsets() {
    echo ">>> Creating reproducible 10k / 50k / 100k ablation subsets -> ${CACHE_OUT}/subsets"
    python3 scripts/create_ablation_subsets.py \
        --input "${DATA_BASE}/pt_json/llava_image_.json" \
        --output_dir "${CACHE_OUT}/subsets" \
        --sizes 10000 50000 100000 \
        --seed 42
}

run_images() {
    echo ">>> Precomputing LanguageBind [256, 1024] fp16 image embeddings -> ${CACHE_OUT}"
    echo "    (Pre-projector features: reusable across all early-fusion & projector ablations)"
    python3 scripts/precompute_embeddings.py \
        --action images \
        --split pretrain \
        --image_only \
        --image_aspect_ratio square \
        --drive_base "${DATA_BASE}" \
        --image_folder "${DATA_BASE}" \
        --output_dir "${CACHE_OUT}" \
        --image_tower "${IMAGE_TOWER}" \
        --dtype bf16 \
        --image_batch_size "${IMAGE_BATCH_SIZE}" \
        --images_per_shard "${IMAGES_PER_SHARD}" \
        --num_workers "${NUM_WORKERS}" \
        --multi_gpu \
        --no_staging
}

run_finetune_text() {
    echo ">>> Pre-tokenizing Stage 2 finetune text (CPU-only) -> ${CACHE_OUT}"
    CUDA_VISIBLE_DEVICES="" python3 scripts/precompute_embeddings.py \
        --action text \
        --split finetune \
        --image_only \
        --drive_base "${FINETUNE_DATA_BASE}" \
        --output_dir "${CACHE_OUT}" \
        --model_name_or_path "${MODEL_PATH}" \
        --no_staging
}

run_finetune_subsets() {
    echo ">>> Creating reproducible Stage 2 10k / 50k / 100k ablation subsets -> ${CACHE_OUT}/subsets"
    python3 scripts/create_ablation_subsets.py \
        --input "${FINETUNE_DATA_BASE}/ft_json/llava_image_tune_.json" \
        --output_dir "${CACHE_OUT}/subsets" \
        --prefix llava_image_tune \
        --sizes 10000 50000 100000 \
        --seed 42
}

run_finetune_images() {
    echo ">>> Precomputing Stage 2 LanguageBind [256, 1024] pre-projector image embeddings -> ${CACHE_OUT}"
    echo "    (aspect_ratio=pad, no --project_visual: reusable across Stage 2 projector/fusion/LoRA ablations)"
    python3 scripts/precompute_embeddings.py \
        --action images \
        --split finetune \
        --image_only \
        --image_aspect_ratio pad \
        --drive_base "${FINETUNE_DATA_BASE}" \
        --image_folder "${FINETUNE_DATA_BASE}" \
        --output_dir "${CACHE_OUT}" \
        --image_tower "${IMAGE_TOWER}" \
        --dtype bf16 \
        --image_batch_size "${IMAGE_BATCH_SIZE}" \
        --images_per_shard "${IMAGES_PER_SHARD}" \
        --num_workers "${NUM_WORKERS}" \
        --multi_gpu \
        --no_staging
}

case "${MODE}" in
    text)
        run_text
        ;;
    subsets)
        run_subsets
        ;;
    images)
        run_images
        ;;
    all)
        run_subsets
        run_text
        run_images
        ;;
    finetune_text)
        run_finetune_text
        ;;
    finetune_subsets)
        run_finetune_subsets
        ;;
    finetune_images)
        run_finetune_images
        ;;
    finetune_all)
        run_finetune_subsets
        run_finetune_text
        run_finetune_images
        ;;
    eval)
        JSON_P="${2:?Usage: $0 eval <json_path> <image_folder> <split_name>}"
        IMG_DIR="${3:?Usage: $0 eval <json_path> <image_folder> <split_name>}"
        SPLIT_N="${4:?Usage: $0 eval <json_path> <image_folder> <split_name>}"
        python3 scripts/precompute_embeddings.py \
            --action images \
            --image_only \
            --image_aspect_ratio pad \
            --json_path "${JSON_P}" \
            --custom_split_name "${SPLIT_N}" \
            --drive_base "${DATA_BASE}" \
            --image_folder "${IMG_DIR}" \
            --output_dir "${CACHE_OUT}/eval" \
            --image_tower "${IMAGE_TOWER}" \
            --dtype bf16 \
            --image_batch_size "${IMAGE_BATCH_SIZE}" \
            --images_per_shard 20000 \
            --num_workers "${NUM_WORKERS}" \
            --multi_gpu \
            --no_staging
        ;;
    *)
        echo "Usage: $0 {text|subsets|images|all|finetune_text|finetune_subsets|finetune_images|finetune_all|eval <json> <img_dir> <split_name>}"
        exit 1
        ;;
esac
