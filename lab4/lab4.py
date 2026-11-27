import argparse
import csv
import hashlib
import json
import math
import platform
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torchvision
from onnx import numpy_helper
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
from sklearn.metrics import f1_score
from torchvision import transforms as T

CLASSES = ("buildings", "forest", "glacier", "mountain", "sea", "street")
SPLIT_CONTROL = {"train": {"count": 1200, "filename_sum": 11993084},
                 "test": {"count": 1502, "filename_sum": 33351444}}
CALIBRATION_CONTROL = {
    "count": 200,
    "filename_sum": 1921470,
    "class_counts": dict(zip(CLASSES, (40, 35, 36, 33, 29, 27), strict=True)),
}
QUALITY_BATCH = 64
ROUNDS = 3
WARMUP = 20
MEASUREMENTS = 100


@dataclass(frozen=True)
class Row:
    filename: str
    label: str
    path: Path


def summary(rows):
    return {"count": len(rows), "filename_sum": sum(int(row.path.stem) for row in rows)}


def read_samples(csv_path, data_dir):
    parts = {"train": [], "test": []}
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            part, label, filename = row["part"], row["label"], row["file"]
            if part not in parts:
                continue
            if (label not in CLASSES or Path(filename).name != filename
                    or Path(filename).suffix.lower() != ".jpg"
                    or not Path(filename).stem.isdecimal()):
                raise ValueError(f"Invalid split row: {row}")
            subset = f"seg_{part}"
            parts[part].append(Row(filename, label, data_dir / subset / subset / label / filename))

    counts = {part: summary(rows) for part, rows in parts.items()}
    if counts != SPLIT_CONTROL:
        raise ValueError(f"Lab 3 split check failed: {counts}; expected {SPLIT_CONTROL}")
    sorted_train = sorted(parts["train"], key=lambda row: row.filename)
    indices = np.random.default_rng(0).permutation(len(sorted_train))[:200]
    calibration = [sorted_train[i] for i in indices]
    calibration_counts = {**summary(calibration),
                          "class_counts": dict(Counter(row.label for row in calibration))}
    if calibration_counts != CALIBRATION_CONTROL:
        raise ValueError(f"Calibration check failed: {calibration_counts}; expected {CALIBRATION_CONTROL}")
    for row in calibration + parts["test"]:
        if not row.path.is_file():
            raise FileNotFoundError(f"Image listed in split.csv is missing: {row.path}")
    return parts["test"], calibration, counts, calibration_counts


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(checkpoint["classes"]) != CLASSES or checkpoint["img_size"] != 160:
        raise ValueError("Expected the Lab 3 class order and a 160 × 160 input")
    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, len(CLASSES))
    model.load_state_dict(checkpoint["state_dict"])
    metadata = {key: checkpoint[key] for key in ("regime", "seed", "classes", "img_size")}
    return model.eval(), metadata


def load_image(row, transform):
    with Image.open(row.path) as image:
        return transform(image.convert("RGB"))


class CalibrationImages(CalibrationDataReader):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform
        self.rewind()

    def get_next(self):
        row = next(self.iterator, None)
        if row is None:
            return None
        return {"input": load_image(row, self.transform).unsqueeze(0).numpy()}

    def rewind(self):
        self.iterator = iter(self.rows)


def export_model(model, img_size, path):
    example = torch.zeros((1, 3, img_size, img_size), dtype=torch.float32)
    start = perf_counter()
    with torch.no_grad():
        torch.onnx.export(
            model, example, path, dynamo=False, opset_version=17,
            input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        )
    return perf_counter() - start


def inspect_graph(path):
    graph = onnx.load(path).graph
    node_counts = Counter(node.op_type for node in graph.node)
    relevant = {op: node_counts[op] for op in ("BatchNormalization", "Conv")}
    if relevant != {"BatchNormalization": 0, "Conv": 20}:
        raise ValueError(f"Unexpected exported graph: {relevant}")
    initializers = {value.name: value for value in graph.initializer}
    rows = []
    for node in graph.node:
        if node.op_type != "Conv":
            continue
        weights = numpy_helper.to_array(initializers[node.input[1]])
        channel_maxima = np.max(np.abs(weights), axis=(1, 2, 3))
        maximum, median = float(channel_maxima.max()), float(np.median(channel_maxima))
        if median <= 0:
            raise ValueError(f"Zero median weight range: {node.name}")
        ratio = maximum / median
        rows.append({"node": node.name, "max_alpha": maximum, "median_alpha": median,
                     "ratio": ratio, "bits": math.log2(ratio)})
    rows.sort(key=lambda row: row["ratio"], reverse=True)
    median_ratio = float(np.median([row["ratio"] for row in rows]))
    return relevant, {"convolutions": rows, "median_ratio": median_ratio,
                      "bits_at_median_ratio": math.log2(median_ratio)}


def quantize(prepared, output, rows, transform, *, per_channel):
    reader = CalibrationImages(rows, transform)
    start = perf_counter()
    quantize_static(
        prepared, output, reader, quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        per_channel=per_channel, calibrate_method=CalibrationMethod.MinMax,
    )
    return perf_counter() - start


def make_session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])


def evaluate(model, sessions, samples, transform):
    predictions = {name: [] for name in sessions}
    labels = np.array([CLASSES.index(row.label) for row in samples])
    torch_predictions = []
    max_difference = 0.0
    first_input = None
    with torch.no_grad():
        for start in range(0, len(samples), QUALITY_BATCH):
            batch = torch.stack([load_image(row, transform) for row in samples[start:start + QUALITY_BATCH]])
            inputs = batch.numpy()
            if first_input is None:
                first_input = inputs[:1].copy()
            torch_logits = model(batch).numpy()
            torch_predictions.append(torch_logits.argmax(axis=1))
            for name, session in sessions.items():
                logits = session.run(["logits"], {"input": inputs})[0]
                if name == "fp32":
                    max_difference = max(max_difference, float(np.abs(logits - torch_logits).max()))
                predictions[name].append(logits.argmax(axis=1))
    return (labels, np.concatenate(torch_predictions),
            {name: np.concatenate(batches) for name, batches in predictions.items()},
            max_difference, first_input)


def quality_metrics(labels, variant, fp32):
    right, reference_right = variant == labels, fp32 == labels
    b = int(np.count_nonzero(right & ~reference_right))
    c = int(np.count_nonzero(~right & reference_right))
    n = len(labels)
    direction = "improvement" if b > c else "decline"
    verdict = direction if abs(b - c) > 2 * math.sqrt(b + c) else "within_noise"
    return {
        "macro_f1": float(f1_score(labels, variant, labels=range(len(CLASSES)), average="macro")),
        "accuracy": float(right.mean()), "agreement_with_fp32": float((variant == fp32).mean()),
        "b": b, "c": c, "delta_accuracy": (b - c) / n,
        "paired_se": math.sqrt(b + c) / n, "verdict": verdict,
    }


def percentiles(values):
    p50, p95 = np.percentile(values, [50, 95])
    return {"p50_ms": float(p50), "p95_ms": float(p95)}


def benchmark(sessions, paths, first_input):
    feed = {"input": first_input}
    outputs = ["logits"]
    samples = {name: [] for name in sessions}
    for _ in range(ROUNDS):
        for name, session in sessions.items():
            for _ in range(WARMUP):
                session.run(outputs, feed)
            times = []
            for _ in range(MEASUREMENTS):
                start = perf_counter()
                session.run(outputs, feed)
                stop = perf_counter()
                times.append((stop - start) * 1000)
            samples[name].append(times)

    result = {}
    for name, rounds in samples.items():
        size = paths[name].stat().st_size
        round_stats = [percentiles(values) for values in rounds]
        medians = [stats["p50_ms"] for stats in round_stats]
        result[name] = {"bytes": size, "size_mb": size / 1e6, **percentiles(np.concatenate(rounds)),
                        "rounds": round_stats, "round_p50_interval_ms": [min(medians), max(medians)],
                        "samples_ms": rounds}
    fp32, int8 = result["fp32"], result["int8_per_channel"]
    lo_fp, hi_fp = fp32["round_p50_interval_ms"]
    lo_int, hi_int = int8["round_p50_interval_ms"]
    return {
        "variants": result, "speedup_p50": fp32["p50_ms"] / int8["p50_ms"],
        "speedup_p95": fp32["p95_ms"] / int8["p95_ms"],
        "size_reduction": fp32["bytes"] / int8["bytes"],
        "change_measured": hi_int < lo_fp or hi_fp < lo_int,
    }


def environment():
    cpu_model, cpu_flags = platform.processor() or platform.machine(), []
    if platform.system() == "Linux":
        cpu_info = Path("/proc/cpuinfo").read_text(encoding="utf-8").split("\n\n", 1)[0]
        cpu_fields = dict(line.split(":", 1) for line in cpu_info.splitlines() if ":" in line)
        cpu_fields = {key.strip(): value.strip() for key, value in cpu_fields.items()}
        cpu_model = cpu_fields.get("model name", cpu_model)
        flags = cpu_fields.get("flags", cpu_fields.get("Features", "")).split()
        cpu_flags = sorted(set(flags) & {"avx2", "avx512f", "avx512_vnni", "avx_vnni", "asimddp", "i8mm"})
    elif platform.system() == "Darwin":
        from subprocess import check_output

        cpu_model = check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    elif platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu_model = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return {
        "cpu": cpu_model, "architecture": platform.machine(), "cpu_flags": cpu_flags,
        "os": platform.platform(), "linux_distribution": platform.freedesktop_os_release().get("PRETTY_NAME")
        if platform.system() == "Linux" else None,
        "python": platform.python_version(), "pytorch": torch.__version__,
        "torchvision": torchvision.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
        "numpy": np.__version__, "scikit_learn": version("scikit-learn"), "pillow": version("Pillow"),
        "provider": "CPUExecutionProvider", "intra_op_num_threads": 1, "inter_op_num_threads": 1,
    }


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Lab 4: FP32 vs static INT8 quantization on CPU")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--onnx-dir", type=Path, default=Path("onnx_models"))
    parser.add_argument("--results", type=Path, default=Path("lab4_results.json"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    test, calibration, split_counts, calibration_counts = read_samples(args.split, args.data)
    model, metadata = load_model(args.model)
    img_size = metadata["img_size"]
    transform = T.Compose([T.Resize((img_size, img_size)), T.ToTensor(),
                           T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    args.onnx_dir.mkdir(parents=True, exist_ok=True)
    prepared = args.onnx_dir / "lab4_fp32_prepared.onnx"
    paths = {"fp32": args.onnx_dir / "lab4_fp32.onnx",
             "int8_per_channel": args.onnx_dir / "lab4_int8.onnx",
             "int8_per_tensor": args.onnx_dir / "lab4_int8_per_tensor.onnx"}

    print("Exporting FP32 and checking convolution weights", flush=True)
    timings = {"export_fp32": export_model(model, img_size, paths["fp32"])}
    node_counts, weight_ranges = inspect_graph(paths["fp32"])
    start = perf_counter()
    quant_pre_process(paths["fp32"], prepared, skip_symbolic_shape=True)
    timings["quant_pre_process"] = perf_counter() - start
    for name, per_channel in (("int8_per_channel", True), ("int8_per_tensor", False)):
        print(f"Calibrating and quantizing {name}", flush=True)
        timings[f"quantize_{name}"] = quantize(prepared, paths[name], calibration, transform,
                                              per_channel=per_channel)

    sessions = {name: make_session(path) for name, path in paths.items()}
    print(f"Evaluating all variants on {len(test)} images", flush=True)
    labels, torch_preds, predictions, max_difference, first_input = evaluate(model, sessions, test, transform)
    fp32 = predictions["fp32"]
    pytorch = quality_metrics(labels, torch_preds, fp32)
    quality = {name: quality_metrics(labels, variant, fp32) for name, variant in predictions.items()}
    agreement = pytorch["agreement_with_fp32"]
    if not max_difference < 1e-3 or agreement != 1.0:
        raise ValueError(f"FP32 parity failed: max difference={max_difference}, agreement={agreement}")

    print("Benchmarking FP32 and per-channel INT8", flush=True)
    latency = benchmark({name: sessions[name] for name in ("fp32", "int8_per_channel")}, paths, first_input)
    probability = pytorch["accuracy"]
    results = {
        "environment": environment(),
        "model": {**metadata, "sha256": sha256(args.model)}, "split_sha256": sha256(args.split),
        "quantization": {"format": "QDQ", "activation_type": "QUInt8", "weight_type": "QInt8",
                         "calibration_method": "MinMax", "skip_symbolic_shape": True},
        "quality_batch_size": QUALITY_BATCH,
        "split": split_counts,
        "calibration": {"seed": 0, "batch_size": 1, **calibration_counts,
                        "images": [{"file": row.filename, "label": row.label} for row in calibration]},
        "export": {"opset": 17, "dynamo": False, "input": "input", "output": "logits", "dynamic_axis": 0,
                   "nodes": node_counts, "max_abs_logit_diff": max_difference, "argmax_agreement": agreement,
                   "pytorch_macro_f1": pytorch["macro_f1"], "onnx_fp32_macro_f1": quality["fp32"]["macro_f1"]},
        "times_seconds": timings,
        "quality": quality,
        "lab3_single_accuracy_se": math.sqrt(probability * (1 - probability) / len(labels)),
        "weight_ranges": weight_ranges,
        "latency": {"batch_size": 1, "round_count": ROUNDS, "warmup_per_round": WARMUP,
                    "measurements_per_round": MEASUREMENTS, "test_image": test[0].filename,
                    "test_image_label": test[0].label, **latency},
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Results: {args.results}")


if __name__ == "__main__":
    main()
