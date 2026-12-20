import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

def sample(root):
    labels = {p.stem: p for p in (root / "mask").glob("*.png")}
    paths = sorted(p for p in (root / "blurred_image").iterdir() if p.stem in labels)
    for path in paths:
        with Image.open(labels[path.stem]) as annotated:
            alpha = np.array(annotated)
        if alpha.ndim == 3 and alpha.shape[2] == 3 and np.all(alpha == alpha[..., :1]):
            alpha = alpha[..., 0]
        if alpha.ndim != 2 or alpha.dtype != np.uint8:
            raise ValueError(f"Expected 8-bit grayscale alpha: {labels[path.stem]}")
        mask = alpha >= 128
        if not mask.any() or mask.all():
            continue
        with Image.open(path) as original:
            image = np.array(original.convert("RGB"))
        if image.shape[:2] != mask.shape:
            raise ValueError(f"Image/mask shape mismatch: {path}")
        ys, xs = np.where(mask)
        return path, image, mask, np.array([xs.min(), ys.min(), xs.max(), ys.max()])
    raise ValueError(f"No usable training pair: {root}")


def forward_sam2(args, image, bbox):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    model = build_sam2(args.config, str(args.checkpoint), device="cuda", apply_postprocessing=False)
    model.eval().requires_grad_(False)
    decoder = model.sam_mask_decoder.requires_grad_(True)
    decoder.train()
    predictor = SAM2ImagePredictor(model)
    predictor.set_image(image)
    # The predictor's public inference call disables gradients and returns numpy.
    with torch.no_grad():
        _, _, _, boxes = predictor._prep_prompts(None, None, bbox, None, True)
        box_labels = torch.tensor([[2, 3]], dtype=torch.int, device="cuda")
        sparse, dense = model.sam_prompt_encoder(points=(boxes.reshape(1, 2, 2), box_labels), boxes=None, masks=None)
        pe = model.sam_prompt_encoder.get_dense_pe()
    features = predictor._features
    logits, *_ = decoder(
        image_embeddings=features["image_embed"],
        image_pe=pe,
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=False,
        repeat_image=False,
        high_res_features=features["high_res_feats"],
    )
    return decoder, F.interpolate(logits.float(), size=image.shape[:2], mode="bilinear", align_corners=False)


def forward_sam(args, image, bbox):
    from segment_anything import SamPredictor, sam_model_registry

    model = sam_model_registry[args.config](checkpoint=str(args.checkpoint)).cuda()
    model.eval().requires_grad_(False)
    decoder = model.mask_decoder.requires_grad_(True)
    decoder.train()
    predictor = SamPredictor(model)
    predictor.set_image(image)
    with torch.no_grad():
        boxes = predictor.transform.apply_boxes(bbox[None, :], image.shape[:2])
        boxes = torch.as_tensor(boxes, dtype=torch.float32, device="cuda")
        sparse, dense = model.prompt_encoder(points=None, boxes=boxes, masks=None)
        pe = model.prompt_encoder.get_dense_pe()
    logits, _ = decoder(
        image_embeddings=predictor.features,
        image_pe=pe,
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=False,
    )
    return decoder, model.postprocess_masks(logits, predictor.input_size, predictor.original_size)


def main():
    parser = argparse.ArgumentParser(description="P3M image-mode SAM training smoke test")
    parser.add_argument("--model", choices=["sam", "sam2"], default="sam2")
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(176)
    path, image, mask, bbox = sample(args.train_root)
    forward = forward_sam if args.model == "sam" else forward_sam2
    decoder, logits = forward(args, image, bbox)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=1e-4)
    target = torch.from_numpy(mask).to(device="cuda", dtype=torch.float32)[None, None]
    probabilities = logits.sigmoid()
    dice_loss = 1 - (2 * (probabilities * target).sum() + 1) / (probabilities.sum() + target.sum() + 1)
    loss = F.binary_cross_entropy_with_logits(logits, target) + dice_loss
    loss.backward()
    updated = next((p for p in decoder.parameters() if p.grad is not None and torch.any(p.grad)), None)
    if not torch.isfinite(loss) or updated is None or not torch.isfinite(updated.grad).all():
        raise RuntimeError("Missing or invalid optimization signal")
    before = updated.detach().clone()
    optimizer.step()
    if torch.equal(before, updated.detach()):
        raise RuntimeError("Optimizer did not update the decoder")
    pred = logits.detach() > 0
    target = target.bool()
    iou = (pred & target).sum() / (pred | target).sum()
    peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print(f"sample={path.name} shape={mask.shape} loss={loss.item():.5f} iou={iou.item():.5f} peak_mib={peak_mib:.0f} decoder_update=ok")


if __name__ == "__main__":
    main()
