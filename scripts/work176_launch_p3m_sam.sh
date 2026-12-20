#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
root="$PWD"
envs="$root/../miniconda3/envs"
run="$root/runs/p3m_sam_three_generations_v1"
script="$root/work176_train_p3m_sam.py"

if [[ ${1:-} == worker ]]; then
    model=$2
    gpu=$3
    case "$model" in
        sam)
            python="$envs/videomama/bin/python"
            export PYTHONPATH="$root/sam"
            weight="$root/checkpoints/sam_vit_b_01ec64.pth"
            ;;
        sam2)
            python="$envs/videomama/bin/python"
            export PYTHONPATH="$root/sam2-learn"
            weight="$root/checkpoints/sam2_hiera_base_plus.pt"
            ;;
        sam3)
            python="$envs/sam3matting/bin/python"
            export PYTHONPATH="$root/sam3:$root/sam3_deps"
            weight="$root/sam3/sam3.pt"
            ;;
        *) exit 2 ;;
    esac
    export CUDA_VISIBLE_DEVICES="$gpu" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
    export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
    trap 'code=$?; printf "%s\n" "$code" > "$run/$model.exit"' EXIT
    "$python" -u "$script" --model "$model" --checkpoint "$weight" \
        --data "$root/../Dataset/P3M-10k" --out "$run/$model"
    exit
fi

for weight in checkpoints/sam_vit_b_01ec64.pth checkpoints/sam2_hiera_base_plus.pt sam3/sam3.pt; do
    [[ -s "$weight" ]] || { echo "Missing checkpoint: $weight" >&2; exit 1; }
done

gpu_info=$(nvidia-smi -i 0,1,2 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
idle=$(awk -F, '$1 < 100 && $2 == 0 {n++} END {print n+0}' <<< "$gpu_info")
if [[ "$idle" != 3 ]]; then
    echo 'GPUs 0, 1 and 2 are not all idle; no jobs started.' >&2
    exit 1
fi

mkdir -p -- "$(dirname -- "$run")"
mkdir -- "$run"
models=(sam sam2 sam3)
for gpu in "${!models[@]}"; do
    model=${models[$gpu]}
    nohup bash "$root/work176_launch_p3m_sam.sh" worker "$model" "$gpu" \
        </dev/null >"$run/$model.log" 2>&1 &
    printf '%s\n' "$!" >"$run/$model.pid"
    printf '%s GPU=%s PID=%s\n' "$model" "$gpu" "$!"
done
printf 'Run: %s\n' "$run"
