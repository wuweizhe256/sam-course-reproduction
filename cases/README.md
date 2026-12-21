# Selected qualitative examples

These five examples are from the course experiment's public benchmark datasets and are included for course reporting.

## P3M-500-NP

Each selected sample directory contains the original JPEG, the dataset's original grayscale alpha annotation (`gt_alpha.png`), its thresholded binary counterpart (`gt_binary.png`), and the verified fine-tuned binary predictions (`sam.png`, `sam2.png`). SAM3 masks are not yet available: the CPU export failed the historical IoU check, and the GPUs were occupied. No failed SAM3 masks are included. The original SAM3 scores remain in the [full evaluation results](../runs/p3m_sam_three_generations_v1/eval_segmentation/sam3/np_finetuned_per_image.json).

The earlier evaluation saved metrics, not masks. The SAM and SAM2 visual predictions are re-exported from the exact saved decoder weights and base checkpoints with the same GT box, preprocessing, and zero-logit threshold. They use CPU inference so idle GPUs were not required. The accompanying verification JSON lists the original GPU IoU and the IoU of the exported mask; small numerical differences are expected. The export script supports a native CUDA run for SAM3 when a GPU becomes available.

## DAVIS 2017

The `lab-coat` and `motocross-jump` directories retain the original 480p JPEG frames and the existing official-evaluation prediction masks for SAM 2 and SAM 3, without rerunning video inference. The `original.mp4` and model-specific `overlay.mp4` files are viewing copies assembled from those frames at 24 FPS (not the original source video container).

Sources: [P3M-10k](https://github.com/ViTAE-Transformer/P3M-Net) and [DAVIS 2017](https://davischallenge.org/davis2017/code.html). Dataset materials retain their original licensing.
