import argparse
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F


def pairs(root, images):
    def index(directory, extensions):
        result = {}
        for path in directory.iterdir():
            if path.is_file() and path.suffix.lower() in extensions:
                if path.stem in result:
                    raise ValueError(f"Duplicate sample ID: {path}")
                result[path.stem] = path
        return result

    rgb = index(root / images, {".jpeg", ".jpg", ".png"})
    alpha = index(root / "mask", {".png"})
    if not rgb or rgb.keys() != alpha.keys():
        raise ValueError(f"Missing image/alpha pairs under {root}")
    return [(rgb[k], alpha[k]) for k in sorted(rgb)]


def load(pair, with_alpha=False):
    image_path, alpha_path = pair
    with Image.open(image_path) as im:
        image = np.array(im.convert("RGB"))
    with Image.open(alpha_path) as im:
        alpha = np.array(im)
        if im.mode == "RGBA" and np.all(alpha[..., 3] == 255):
            alpha = alpha[..., :3]
    if alpha.ndim == 3 and alpha.shape[2] == 3 and np.all(alpha == alpha[..., :1]):
        alpha = alpha[..., 0]
    if alpha.shape != image.shape[:2] or alpha.dtype != np.uint8:
        raise ValueError(f"Unsupported alpha shape or type: {alpha_path}")
    mask = alpha >= 128
    if not mask.any() or mask.all():
        raise ValueError(f"Degenerate target: {alpha_path}")
    rows, cols = np.nonzero(mask)
    box = np.array([cols.min(), rows.min(), cols.max(), rows.max()], dtype=np.float32)
    return (image, mask, box, alpha) if with_alpha else (image, mask, box)


class BoxModel:
    def __init__(self, kind, checkpoint):
        self.kind = kind
        if kind == "sam":
            from segment_anything import SamPredictor, sam_model_registry

            self.model = sam_model_registry["vit_b"](checkpoint=str(checkpoint)).cuda()
            self.predictor = SamPredictor(self.model)
            self.decoder = self.model.mask_decoder
        elif kind == "sam2":
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            self.model = build_sam2("configs/sam2/sam2_hiera_b+.yaml", str(checkpoint), device="cuda", apply_postprocessing=False)
            self.predictor = SAM2ImagePredictor(self.model)
            self.decoder = self.model.sam_mask_decoder
        else:
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor

            self.model = build_sam3_image_model(
                checkpoint_path=str(checkpoint),
                load_from_HF=False,
                enable_inst_interactivity=True,
                enable_segmentation=False,
            )
            self.predictor = self.model.inst_interactive_predictor
            self.processor = Sam3Processor(self.model)
            self.decoder = self.predictor.model.sam_mask_decoder

        self.model.eval().requires_grad_(False)
        self.decoder.requires_grad_(True)
        # SAM2/3 cache these projections as part of frozen image features.
        if self.kind != "sam":
            self.decoder.conv_s0.requires_grad_(False)
            self.decoder.conv_s1.requires_grad_(False)

    @torch.no_grad()
    def encode(self, image, box):
        predictor = self.predictor
        if self.kind == "sam":
            predictor.set_image(image)
            enc = self.model.prompt_encoder
            box = predictor.transform.apply_boxes(box[None], image.shape[:2])
            box = torch.as_tensor(box, device="cuda", dtype=torch.float32)
            sparse, dense = enc(points=None, boxes=box, masks=None)
            return predictor.features, sparse, dense, enc.get_dense_pe(), {}

        tracker = predictor.model
        if self.kind == "sam3":
            pixels = torch.from_numpy(image).permute(2, 0, 1).to("cuda")
            pixels = self.processor.transform(pixels).unsqueeze(0)
            backbone = self.model.backbone.forward_image(pixels)["sam2_backbone_out"]
            backbone["backbone_fpn"][0] = self.decoder.conv_s0(backbone["backbone_fpn"][0])
            backbone["backbone_fpn"][1] = self.decoder.conv_s1(backbone["backbone_fpn"][1])
            _, vision, _, _ = tracker._prepare_backbone_features(backbone)
            vision[-1] = vision[-1] + tracker.no_mem_embed
            features = [
                feat.permute(1, 2, 0).reshape(1, -1, *size)
                for feat, size in zip(vision, predictor._bb_feat_sizes)
            ]
        else:
            predictor.set_image(image)
            state = predictor._features
            features = [*state["high_res_feats"], state["image_embed"]]
        box = torch.as_tensor(box, device="cuda", dtype=torch.float32)
        box = predictor._transforms.transform_boxes(box, normalize=True, orig_hw=image.shape[:2])
        labels = torch.tensor([[2, 3]], dtype=torch.int, device="cuda")
        enc = tracker.sam_prompt_encoder
        sparse, dense = enc(points=(box.reshape(1, 2, 2), labels), boxes=None, masks=None)
        return features[-1], sparse, dense, enc.get_dense_pe(), {
            "repeat_image": False, "high_res_features": features[:-1]
        }

    def logits(self, image, box):
        features, sparse, dense, pe, extra = self.encode(image, box)
        logits, *_ = self.decoder(
            image_embeddings=features,
            image_pe=pe,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
            **extra,
        )
        if self.kind == "sam":
            return self.model.postprocess_masks(logits, self.predictor.input_size, image.shape[:2]).float()
        return F.interpolate(logits.float(), size=image.shape[:2], mode="bilinear", align_corners=False)


def mask_loss(logits, target):
    probabilities = logits.sigmoid()
    dice = (2 * (probabilities * target).sum() + 1) / (probabilities.sum() + target.sum() + 1)
    return F.binary_cross_entropy_with_logits(logits, target) + 1 - dice


def boundary_f(pred, target, ratio=0.0075):
    kernel = np.ones((3, 3), dtype=np.uint8)
    pred = pred.astype(np.uint8)
    target = target.astype(np.uint8)
    p = pred - cv2.erode(pred, kernel)
    t = target - cv2.erode(target, kernel)
    n_p, n_t = p.sum(), t.sum()
    if n_p == 0 or n_t == 0:
        return float(n_p == n_t)
    tol = max(1, int(np.ceil(ratio * np.hypot(*target.shape))))
    dist_t = cv2.distanceTransform(1 - t, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dist_p = cv2.distanceTransform(1 - p, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    precision = np.count_nonzero((dist_t <= tol) & p.astype(bool)) / n_p
    recall = np.count_nonzero((dist_p <= tol) & t.astype(bool)) / n_t
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0


def alpha_errors(pred, alpha):
    from scipy.ndimage import gaussian_filter

    hard = pred.astype(np.float32)
    gt = alpha.astype(np.float32) / 255
    error = hard - gt

    def magnitude(a):
        return np.hypot(gaussian_filter(a, 1.4, order=(1, 0)),
                        gaussian_filter(a, 1.4, order=(0, 1)))

    # Whole-image P3M protocol: track the largest 4-connected intersection.
    level = np.full(gt.shape, -1, dtype=np.float32)
    for step in range(1, 11):
        overlap = (pred & (gt >= step / 10)).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(
            overlap, 4, cv2.CV_32S, cv2.CCL_SAUF,
        )
        if count > 1:
            largest = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
            level[(level < 0) & (labels != largest)] = (step - 1) / 10
    level[level < 0] = 1
    hard_delta, gt_delta = hard - level, gt - level
    conn_error = np.where(hard_delta >= 0.15, hard_delta, 0) - np.where(gt_delta >= 0.15, gt_delta, 0)
    return {
        "hard_alpha_mad": float(np.abs(error).mean(dtype=np.float64)),
        "hard_alpha_mse": float(np.square(error).mean(dtype=np.float64)),
        "hard_alpha_grad": float(np.square(magnitude(hard) - magnitude(gt)).sum(dtype=np.float64) / 10),
        "hard_alpha_conn": float(np.abs(conn_error).sum(dtype=np.float64) / 1000),
    }


@torch.no_grad()
def evaluate(model, samples, label, out, extended=False):
    import time

    model.decoder.eval()
    rows = []
    for i, pair in enumerate(samples):
        image, target, box, *alpha = load(pair, with_alpha=extended)
        torch.cuda.synchronize()
        start = time.perf_counter()
        logits = model.logits(image, box)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        pred = (logits[0, 0] > 0).cpu().numpy()
        tp = np.count_nonzero(pred & target)
        iou = tp / np.count_nonzero(pred | target)
        row = dict(id=pair[0].stem, iou=iou, boundary_f=boundary_f(pred, target), latency_ms=elapsed)
        if extended:
            predicted, actual = np.count_nonzero(pred), np.count_nonzero(target)
            row.update(
                dice=2 * tp / (predicted + actual),
                precision=tp / predicted if predicted else 0.0,
                recall=tp / actual,
                boundary_f_025pct=boundary_f(pred, target, ratio=0.0025),
                **alpha_errors(pred, alpha[0]),
            )
        rows.append(row)
        if (i + 1) % 100 == 0:
            print(f"{label} {i + 1}/{len(samples)}", flush=True)
    write_json(out / f"{label}_per_image.json", rows)
    metrics = {name: float(np.mean([row[name] for row in rows])) for name in rows[0] if name != "id"}
    print(label, metrics, flush=True)
    return metrics


def write_json(path, obj):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(obj, indent=2) + "\n")
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["sam", "sam2", "sam3"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--eval-decoder", type=Path, help="Evaluate a saved decoder without retraining")
    parser.add_argument("--extended", action="store_true", help="Include boundary and hard-alpha diagnostics")
    args = parser.parse_args()
    if args.smoke and args.eval_decoder:
        parser.error("--smoke and --eval-decoder cannot be combined")
    if args.extended and not args.eval_decoder:
        parser.error("--extended requires --eval-decoder")
    seed, lr, weight_decay, accum = 176, 1e-4, 0.01, 4
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cv2.setNumThreads(1)

    samples = pairs(args.data / "train", "blurred_image")
    if args.smoke:
        train = samples[:1]
        accum = 1
    else:
        if len(samples) != 9421:
            raise ValueError(f"Expected 9421 training pairs, got {len(samples)}")
        random.Random(seed).shuffle(samples)
        val, train = samples[:421], samples[421:]
        tests = {
            "p": pairs(args.data / "validation/P3M-500-P", "blurred_image"),
            "np": pairs(args.data / "validation/P3M-500-NP", "original_image"),
        }
        if any(len(split) != 500 for split in tests.values()):
            raise ValueError("Expected 500 pairs in each official test split")

    args.out.mkdir(parents=True, exist_ok=False)
    if not args.smoke:
        manifest = {k: [p[0].stem for p in v] for k, v in dict(train=train, val=val, **tests).items()}
        write_json(args.out / "split.json", manifest)
        print("split_sha256", hashlib.sha256((args.out / "split.json").read_bytes()).hexdigest(), flush=True)
    if args.eval_decoder:
        original_split = args.eval_decoder.parent / "split.json"
        if json.loads(original_split.read_text()) != manifest:
            raise ValueError("Evaluation split does not match the saved training split")
        model = BoxModel(args.model, args.checkpoint)
        results = {k + "_baseline": evaluate(model, v, k + "_baseline", args.out, args.extended) for k, v in tests.items()}
        model.decoder.load_state_dict(torch.load(args.eval_decoder, map_location="cpu", weights_only=True))
        results.update({k + "_finetuned": evaluate(model, v, k + "_finetuned", args.out, args.extended) for k, v in tests.items()})
        write_json(args.out / "metrics.json", results)
        return
    write_json(args.out / "config.json", {
        "model": args.model, "checkpoint": str(args.checkpoint.resolve()),
        "seed": seed, "lr": lr, "weight_decay": weight_decay, "effective_batch": accum,
        "epochs": 1, "train_samples": len(train), "smoke": args.smoke, "torch": str(torch.__version__),
        "mask_threshold": 128, "task": "ground-truth box prompted binary portrait segmentation",
        "loss": "BCEWithLogits + Dice", "optimizer": "AdamW", "cuda": torch.version.cuda,
    })
    model = BoxModel(args.model, args.checkpoint)
    parameters = [p for p in model.decoder.parameters() if p.requires_grad]
    baseline = {k: v.detach().cpu().clone() for k, v in model.decoder.state_dict().items()}
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    model.decoder.train()
    accumulated = torch.zeros((), device="cuda")
    for i, pair in enumerate(train, 1):
        image, mask, box = load(pair)
        logits = model.logits(image, box)
        target = torch.from_numpy(mask).to(device="cuda", dtype=torch.float32)[None, None]
        loss = mask_loss(logits, target)
        accumulated += loss.detach()
        (loss / accum).backward()
        if i % accum == 0:
            if i == accum:
                param = next((p for p in parameters if p.grad is not None and torch.any(p.grad)), None)
                if param is None or not torch.isfinite(param.grad).all() or not torch.isfinite(accumulated):
                    raise RuntimeError("Missing or invalid decoder gradient")
                previous = param.detach().clone()
            optimizer.step()
            if i == accum and torch.equal(previous, param.detach()):
                raise RuntimeError("Optimizer did not update the decoder")
            optimizer.zero_grad(set_to_none=True)
        if i == accum or i % 100 == 0:
            window = accum if i == accum else 100 - (accum if i == 100 else 0)
            value = accumulated.item() / window
            if not np.isfinite(value):
                raise RuntimeError("Non-finite training loss")
            print(f"train {i}/{len(train)} loss={value:.6f} peak_mib={torch.cuda.max_memory_allocated() / 2**20:.0f}", flush=True)
            accumulated.zero_()

    checkpoint = args.out / "decoder.pt"
    torch.save(model.decoder.state_dict(), checkpoint)
    model.decoder.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    if args.smoke:
        print("decoder_update_and_reload=ok", flush=True)
        return
    results = {"val_finetuned": evaluate(model, val, "val_finetuned", args.out)}
    results.update({k + "_finetuned": evaluate(model, v, k + "_finetuned", args.out) for k, v in tests.items()})
    model.decoder.load_state_dict(baseline)
    results.update({k + "_baseline": evaluate(model, v, k + "_baseline", args.out) for k, v in tests.items()})
    write_json(args.out / "metrics.json", results)


if __name__ == "__main__":
    main()
