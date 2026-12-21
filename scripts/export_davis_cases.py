import argparse
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image


SEQUENCES = ("lab-coat", "motocross-jump")
MODELS = ("sam2", "sam3")


def video(path, size, frames):
    width, height = size
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-threads", "1",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
           "-r", "24", "-i", "-", "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
           "-c:v", "libx264", "-threads", "1", "-crf", "18", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for frame in frames:
            proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    finally:
        proc.stdin.close()
        rc = proc.wait()
        if rc:
            raise RuntimeError(f"ffmpeg failed: {path}, status {rc}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    for name in SEQUENCES:
        dest = a.out / name
        dest.mkdir(parents=True, exist_ok=False)
        src = a.data / "JPEGImages/480p" / name
        frames = sorted(src.glob("*.jpg"))
        assert frames
        masks = {}
        for model in MODELS:
            original = a.predictions / model / name
            paths = [original / (frame.stem + ".png") for frame in frames]
            if not all(path.is_file() for path in paths):
                raise ValueError(f"Incomplete predictions: {model}/{name}")
            mask_dir = dest / model / "masks"
            mask_dir.mkdir(parents=True)
            for path in paths:
                shutil.copy2(path, mask_dir / path.name)
            masks[model] = paths
        source = dest / "original_frames"
        source.mkdir()
        for frame in frames:
            shutil.copy2(frame, source / frame.name)
        with Image.open(frames[0]) as im:
            size = im.size

        def images(model=None):
            for n, frame in enumerate(frames):
                with Image.open(frame) as im:
                    rgb = np.array(im.convert("RGB"))
                if model:
                    with Image.open(masks[model][n]) as im:
                        ids = np.array(im)
                        colors = np.array(im.convert("RGB"))
                    assert ids.shape == rgb.shape[:2]
                    foreground = ids != 0
                    rgb[foreground] = (0.55 * rgb[foreground] + 0.45 * colors[foreground]).astype(np.uint8)
                yield rgb

        video(dest / "original.mp4", size, images())
        for model in MODELS:
            video(dest / model / "overlay.mp4", size, images(model))
        print(name, len(frames), "frames", size, flush=True)


if __name__ == "__main__":
    main()
