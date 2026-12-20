import argparse
import csv
import json
import os
from pathlib import Path
import runpy
import sys
from time import sleep


def is_running(pid, output):
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except FileNotFoundError:
        return False
    return os.fsencode(output) in command and any(b"work176_davis_first_mask_vos.py" in arg for arg in command)


def wait_for_predictions(run, model):
    pid = int((run / f"{model}.pid").read_text())
    while is_running(pid, run / model):
        sleep(5)
    if "Finished 30 sequences" not in (run / f"{model}.log").read_text(errors="replace"):
        raise RuntimeError(f"{model} prediction did not finish; see {run / (model + '.log')}")


def check_predictions(data, predictions):
    names = (data / "ImageSets/2017/val.txt").read_text().split()
    assert len(names) == len(set(names)) == 30
    frames, counts = 0, {}
    for name in names:
        expect = {p.stem for p in (data / "JPEGImages/480p" / name).glob("*.jpg")}
        actual = {p.stem for p in (predictions / name).glob("*.png")}
        if not expect or actual != expect:
            raise RuntimeError(f"{name}: {len(actual)} predictions for {len(expect)} frames")
        counts[name] = len(expect)
        frames += len(expect)
    return frames, counts


def main():
    parser = argparse.ArgumentParser(description="Score complete DAVIS outputs with the official evaluator")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--model", choices=["sam2", "sam3"], required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    pred = run / args.model
    wait_for_predictions(run, args.model)
    count, frames_by_sequence = check_predictions(args.data, pred)
    print(f"{args.model}: verified 30 sequences and {count} prediction masks", flush=True)

    script = args.evaluator.resolve() / "evaluation_method.py"
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), "--davis_path", str(args.data.resolve()), "--set", "val",
                "--task", "semi-supervised", "--results_path", str(pred)]
    runpy.run_path(str(script), run_name="__main__")

    with (pred / "timings.csv").open(newline="") as file:
        timings = list(csv.DictReader(file))
    if {row["sequence"]: int(row["frames"]) for row in timings} != frames_by_sequence:
        raise RuntimeError("Timing rows differ from the verified video coverage")
    sec = sum(float(row["propagation_seconds"]) for row in timings)
    summary = {
        "sequences": len(timings),
        "frames_written": count,
        "seeded_objects": sum(int(row["objects"]) for row in timings),
        "propagation_seconds": sec,
        "propagation_fps": count / sec,
        "mask_init_seconds": sum(float(row["mask_init_seconds"]) for row in timings),
        "peak_allocated_mib": max(int(row["peak_mib"]) for row in timings),
    }
    with (pred / "speed_summary.json").open("w") as file:
        json.dump(summary, file, indent=2)
    print("\n", summary, flush=True)


if __name__ == "__main__":
    main()
