import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from work176_eval_p3m_segmentation import BoxModel, load


IDS = ("p_1d9b055c", "p_a0fe2077", "p_4921a2ba")


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=("sam", "sam2", "sam3"), required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--decoder", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if a.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if a.model == "sam3" and a.device == "cpu":
        from sam3.model.decoder import TransformerDecoder
        from sam3.model.position_encoding import PositionEmbeddingSine
        from sam3.model import vitdet

        # The official builder eagerly caches positional embeddings on CUDA.
        # Skip eager caching; the same forward method fills the cache on CPU.
        init_encoding = PositionEmbeddingSine.__init__
        def cpu_encoding(self, *args, **kwargs):
            kwargs["precompute_resolution"] = None
            init_encoding(self, *args, **kwargs)
        get_coords = TransformerDecoder._get_coords
        with patch.object(PositionEmbeddingSine, "__init__", cpu_encoding), \
             patch.object(TransformerDecoder, "_get_coords",
                          staticmethod(lambda H, W, device: get_coords(H, W, "cpu"))):
            model = BoxModel(a.model, a.base, device=a.device)
        # CUDA-only fused BF16 activation is replaced with equivalent FP32
        # linear + activation for CPU inference.
        vitdet.addmm_act = lambda activation, linear, value: activation()(linear(value))
    else:
        model = BoxModel(a.model, a.base, device=a.device)
    model.decoder.load_state_dict(torch.load(a.decoder, map_location="cpu", weights_only=True))
    model.decoder.eval()
    historical = {r["id"]: r["iou"] for r in json.loads(a.history.read_text())}
    rows = []
    for ident in IDS:
        image, target, box = load((a.data / "original_image" / (ident + ".jpg"),
                                   a.data / "mask" / (ident + ".png")))
        logits = model.logits(image, box)[0, 0]
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"Non-finite logits: {a.model}/{ident}")
        pred = (logits > 0).cpu().numpy()
        iou = np.count_nonzero(pred & target) / np.count_nonzero(pred | target)
        if abs(iou - historical[ident]) > 0.025:
            raise RuntimeError(f"Export differs from historical IoU: {a.model}/{ident}, {iou:.6f} vs {historical[ident]:.6f}")
        dest = a.out / ident
        dest.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pred.astype(np.uint8) * 255).save(dest / (a.model + ".png"))
        Image.fromarray(target.astype(np.uint8) * 255).save(dest / "gt_binary.png")
        rows.append({"id": ident, "iou": iou, "historical_iou": historical[ident],
                     "device": a.device})
        print(a.model, rows[-1], flush=True)
    (a.out / (a.model + "_verification.json")).write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
