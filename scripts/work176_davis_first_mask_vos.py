import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch


def build(model, checkpoint):
    if model == "sam2":
        from sam2.build_sam import build_sam2_video_predictor

        return build_sam2_video_predictor(
            "configs/sam2/sam2_hiera_b+.yaml",
            str(checkpoint),
            device="cuda",
            apply_postprocessing=False,
        )
    from sam3.model_builder import build_sam3_video_model

    # Use the native tracker with the shared visual backbone as in the SAM3 VOS example.
    video_model = build_sam3_video_model(
        checkpoint_path=str(checkpoint), load_from_HF=False, device="cuda", compile=False
    )
    tracker = video_model.tracker
    tracker.backbone = video_model.detector.backbone
    return tracker.eval()


def propagate(predictor, state, total, model):
    kwargs = dict(start_frame_idx=0, max_frame_num_to_track=total - 1, reverse=False)
    if model == "sam3":
        kwargs.update(tqdm_disable=True, propagate_preflight=True)
        for frame_idx, ids, _, video_logits, _ in predictor.propagate_in_video(state, **kwargs):
            yield frame_idx, ids, video_logits
    else:
        yield from predictor.propagate_in_video(state, **kwargs)


def track(args, predictor, sequence):
    frames_root = args.data / "JPEGImages" / "480p" / sequence
    frames = sorted(frames_root.glob("*.jpg"))
    if not frames or not all(frame.stem.isdecimal() for frame in frames):
        raise ValueError(f"Missing or unexpected DAVIS frames in {frames_root}")
    first = args.data / "Annotations" / "480p" / sequence / (frames[0].stem + ".png")
    with Image.open(first) as annotated:
        if annotated.mode != "P":
            raise ValueError(f"Expected palette-coded instance IDs in {first}")
        palette = annotated.getpalette()
        labels = np.array(annotated)
    ids = [int(k) for k in np.unique(labels) if k not in (0, 255)]
    if not ids:
        raise ValueError(f"No annotated objects in {first}")

    out = args.out / sequence
    out.mkdir(exist_ok=False)
    total = min(len(frames), args.max_frames) if args.max_frames else len(frames)
    torch.cuda.reset_peak_memory_stats()
    state = predictor.init_state(video_path=str(frames_root), offload_video_to_cpu=True)
    if state["num_frames"] != len(frames):
        raise RuntimeError(f"Unexpected number of loaded frames for {sequence}")
    torch.cuda.synchronize()
    start = perf_counter()
    for obj_id in ids:
        predictor.add_new_mask(state, frame_idx=0, obj_id=obj_id, mask=torch.from_numpy(labels == obj_id))
    torch.cuda.synchronize()
    init_seconds = perf_counter() - start
    runner = iter(propagate(predictor, state, total, args.model))
    tracked_seconds = 0.0
    for idx in range(total):
        start = perf_counter()
        frame_idx, out_ids, logits = next(runner)
        torch.cuda.synchronize()
        tracked_seconds += perf_counter() - start
        if frame_idx != idx or set(out_ids) != set(ids):
            raise RuntimeError(f"Unexpected frame or object IDs in {sequence}, frame {idx}")
        if idx == 0:
            output = labels.copy()
            output[output == 255] = 0
        else:
            if logits.ndim != 4 or tuple(logits.shape) != (len(ids), 1, *labels.shape):
                raise RuntimeError(f"Unexpected output shape: {tuple(logits.shape)}")
            best, index = logits[:, 0].max(dim=0)
            id_lut = torch.tensor(out_ids, device=index.device, dtype=torch.uint8)
            output = torch.where(best > 0, id_lut[index], 0).cpu().numpy()
        image = Image.fromarray(output)
        image.putpalette(palette)
        image.save(out / (frames[idx].stem + ".png"))
    if next(runner, None) is not None:
        raise RuntimeError(f"Unexpected extra frames in {sequence}")
    peak = round(torch.cuda.max_memory_allocated() / 2**20)
    print(f"{sequence}: {total} frames, {len(ids)} objects, peak {peak} MiB", flush=True)
    return sequence, total, len(ids), init_seconds, tracked_seconds, peak


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="DAVIS 2017 first-mask video object segmentation")
    parser.add_argument("--model", choices=["sam2", "sam3"], required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sequence")
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    if args.max_frames is not None and (args.sequence is None or args.max_frames < 2):
        parser.error("--max-frames requires a single sequence and at least two frames")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    official_val = (args.data / "ImageSets" / "2017" / "val.txt").read_text().split()
    if len(official_val) != 30 or len(set(official_val)) != 30:
        raise ValueError("Expected the official 30-sequence DAVIS 2017 validation split")
    sequences = official_val if args.sequence is None else [args.sequence]
    if not set(sequences).issubset(official_val):
        raise ValueError("Sequence is not part of the DAVIS 2017 validation split")
    args.out.mkdir(parents=True, exist_ok=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        predictor = build(args.model, args.checkpoint)
        with (args.out / "timings.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["sequence", "frames", "objects", "mask_init_seconds", "propagation_seconds", "peak_mib"])
            for sequence in sequences:
                writer.writerow(track(args, predictor, sequence))
                f.flush()
    print(f"Finished {len(sequences)} sequences", flush=True)


if __name__ == "__main__":
    main()
