#!/usr/bin/env python3
"""PyTorch counterpart of test/benchmark/yolov5_benchmark.cpp.

Same conditions as the C++ benchmark:
  - YOLOv5s, random (unfused) weights, eval mode, no grad
  - input [1, 3, 640, 640]
  - forward only: Detect head decode and NMS are skipped
  - 2 warmup iterations, then 20 timed iterations

Uses the YOLOv5 source cached by torch.hub (same as scripts/convert_yolov5_weights.py).

Usage:
    venv/bin/python test/benchmark/yolov5_benchmark_torch.py [--threads N] [--decode] [--variant s]
"""

import argparse
import glob
import os
import sys
import time


def find_yolov5_source():
    import torch
    hub_dir = torch.hub.get_dir()
    for d in glob.glob(os.path.join(hub_dir, "ultralytics_yolov5_*")):
        if os.path.isdir(d):
            return d
    print("Downloading YOLOv5 source via torch.hub...")
    torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=False, _verbose=False)
    for d in glob.glob(os.path.join(hub_dir, "ultralytics_yolov5_*")):
        if os.path.isdir(d):
            return d
    print("Error: could not find YOLOv5 source directory")
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="s", help="yolov5 variant: n, s, m, l, x")
    parser.add_argument("--threads", type=int, default=None, help="torch.set_num_threads (default: torch default)")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--decode", action="store_true", help="include Detect head decode (C++ bench skips it)")
    parser.add_argument("--image-size", type=int, default=640)
    args = parser.parse_args()

    import torch
    if args.threads is not None:
        torch.set_num_threads(args.threads)

    yolov5_dir = find_yolov5_source()
    sys.path.insert(0, yolov5_dir)
    from models.yolo import DetectionModel  # noqa: E402

    cfg = os.path.join(yolov5_dir, "models", f"yolov5{args.variant}.yaml")
    model = DetectionModel(cfg, ch=3, nc=80).float().eval()

    # The C++ benchmark times forward_detect only (raw [N, 255, H, W] maps).
    # Detect.forward decodes boxes unless the layer is in training mode.
    if not args.decode:
        model.model[-1].training = True

    x = torch.rand(1, 3, args.image_size, args.image_size)

    print(f"YOLOv5{args.variant} Inference Benchmark (PyTorch {torch.__version__}, CPU)")
    print("===========================")
    print(f"input [1, 3, {args.image_size}, {args.image_size}], random weights, "
          f"forward only ({'with' if args.decode else 'no'} decode, no NMS), "
          f"threads={torch.get_num_threads()}")

    with torch.no_grad():
        start = time.perf_counter()
        model(x)
        first_ms = (time.perf_counter() - start) * 1000.0

        for _ in range(args.warmup):
            model(x)

        times = []
        for _ in range(args.iterations):
            start = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - start) * 1000.0)

    mean_ms = sum(times) / len(times)
    min_ms = min(times)
    print(f"  {'cpu':<8}  first(+init): {first_ms:10.2f} ms  mean: {mean_ms:9.2f} ms"
          f"  min: {min_ms:9.2f} ms  FPS: {1000.0 / mean_ms:7.2f}  (n={args.iterations})")


if __name__ == "__main__":
    main()
