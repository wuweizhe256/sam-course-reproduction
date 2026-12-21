# SAM Course Reproduction

Machine learning course experiments: prompted portrait segmentation on P3M-10k and first-frame-mask video object segmentation on DAVIS 2017.

## Results

The following are our measured results, not numbers copied from the SAM papers.

| Model | P3M-500-P mIoU | P3M-500-P boundary F | P3M-500-NP mIoU | P3M-500-NP boundary F |
|---|---:|---:|---:|---:|
| SAM ViT-B | 98.16% | 93.52% | 98.11% | 93.40% |
| SAM 2 Hiera B+ | 98.85% | 97.67% | 98.82% | 97.22% |
| SAM 3 | 98.62% | 95.19% | 98.42% | 93.97% |

All three use official pretrained weights followed by one epoch of decoder fine-tuning: 9,000 training images, 421 internal validation images, seed 176, effective batch 4, AdamW, LR 0.0001, weight decay 0.01, BCE + Dice. Ground-truth alpha is thresholded into binary masks and used to derive identical bounding-box prompts. The official P3M test sets (500 images each) do not participate in training. See [extended metrics](runs/p3m_sam_three_generations_v1/eval_segmentation/) for baseline and fine-tuned per-image results, Dice, precision, recall and strict boundary F.

| DAVIS model | J | F | J&F | Propagation FPS |
|---|---:|---:|---:|---:|
| SAM 2 Hiera B+ | 85.5% | 91.7% | 88.6% | 28.2 |
| SAM 3 | 88.5% | 94.4% | 91.5% | 12.8 |

DAVIS uses pretrained video trackers without P3M fine-tuning, on the official 30-sequence 480p validation split (61 objects; 1,999 masks per model). Only the first-frame instance mask is supplied. FPS measures propagation, excluding video loading, initial mask conditioning and PNG writing. [Official evaluator outputs and timing](runs/davis2017_first_mask_vos_v1/) are archived here.

## Repository layout

- `scripts/`: original experiment training, evaluation, smoke test and launch scripts.
- `runs/p3m_sam_three_generations_v1/`: training logs, configurations, exact sample splits, internal validation and final test metrics. The initial evaluation stopped on an RGBA annotation; training had completed. `eval_recovery` contains resumed tests and `eval_segmentation` contains the complete final segmentation metrics. `eval_extended` is an abandoned diagnostic run, not a reported result.
- `runs/davis2017_first_mask_vos_v1/`: original inference and evaluator logs, global/per-object CSVs and timings.
- `checks/`: small-sample checks.
- [Chinese presentation handoff](handoff.zh.md): model timeline, references, experiments and presentation outline.

Log paths are redacted for sharing; numerical results are unchanged. The separate local backup contains the original logs, upstream source snapshots, trained decoder checkpoints and DAVIS predictions. We do not redistribute pretrained weights, training-derived binary checkpoints or full datasets here. [Five selected qualitative examples](cases/) are included for the course presentation.

## Reproduction dependencies

Check out the following public repositories at the exact experiment revisions (the tracked source differences on the experiment machine were line-ending-only):

| Repository | Commit |
|---|---|
| [SAM](https://github.com/facebookresearch/segment-anything) | `dca509fe793f601edb92606367a655c15ac00fdf` |
| [SAM 2](https://github.com/facebookresearch/sam2) | `2b90b9f5ceec907a1c18123530e92e794ad901a4` |
| [SAM 3](https://github.com/facebookresearch/sam3) | `31cb7e624e4fe95301b1be1d4e809111593d2e45` |
| [DAVIS evaluator](https://github.com/davisvideochallenge/davis2017-evaluation) | `ac7c43fca936f9722837b7fbd337d284ba37004b` |

Data: [P3M-10k](https://github.com/ViTAE-Transformer/P3M-Net) and [DAVIS 2017 TrainVal 480p](https://davischallenge.org/davis2017/code.html). Download them from their official providers and follow their licenses.

Obtain the official `sam_vit_b_01ec64.pth`, original SAM 2 `sam2_hiera_base_plus.pt` (not SAM 2.1) and `sam3.pt` from the respective model repositories. SAM 3 requires authorized access to its checkpoint.

Actual environment: Python 3.10.20 on RTX 4090; SAM/SAM 2 used torch 2.5.1+cu124, torchvision 0.20.1+cu124, numpy 2.2.6, OpenCV 4.13.0; SAM 3 used torch 2.8.0+cu128, torchvision 0.23.0+cu128, numpy 1.26.4, OpenCV 4.11.0. SAM 3 also needed setuptools 80.9.0 and pycocotools 2.0.11 in this environment.

## How to run

Use Linux and a CUDA-capable environment. Set `PYTHONPATH` separately to the appropriate upstream checkout for each model. The examples below use shell variables for paths to datasets and checkpoints. All output directories must be new.

```bash
# P3M training and final evaluation; repeat with --model sam, sam2, sam3
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$MODEL_REPO" python scripts/work176_eval_p3m_sam.py \
  --model sam2 --checkpoint "$WEIGHT" --data "$P3M_ROOT" --out output/p3m/sam2

# Evaluate an existing trained decoder with all segmentation metrics
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$MODEL_REPO" python scripts/work176_eval_p3m_segmentation.py \
  --model sam2 --checkpoint "$WEIGHT" --data "$P3M_ROOT" \
  --eval-decoder output/p3m/sam2/decoder.pt --out output/segmentation/sam2 --extended

# DAVIS prediction (repeat for SAM 3 using its own environment and checkpoint)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$MODEL_REPO" python scripts/work176_davis_first_mask_vos.py \
  --model sam2 --checkpoint "$WEIGHT" --data "$DAVIS_ROOT" --out output/davis/sam2

# Official DAVIS scoring after inference completes
python "$DAVIS_EVALUATOR/evaluation_method.py" --davis_path "$DAVIS_ROOT" \
  --task semi-supervised --set val --results_path output/davis/sam2
```

The recovery training entry accepts opaque RGBA grayscale masks, addressing the initial test-loader error. The historical launcher was specific to the original server layout; the direct commands above are portable alternatives.
