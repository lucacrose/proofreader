from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import tempfile
import yaml

from ultralytics import YOLO

_SRC_DIR = Path(__file__).resolve().parent.parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from proofreader.train.settings import ASSETS_PATH, DATA_YAML_PATH, TRAINING_CONFIG


def _resolve_data_yaml(data_yaml: Path) -> Path:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    raw_path = Path(cfg["path"])
    if not raw_path.is_absolute():
        abs_path = (Path.cwd() / raw_path).resolve()
        if not abs_path.exists():
            abs_path = (_SRC_DIR.parent / raw_path).resolve()
        cfg["path"] = str(abs_path)
        resolved = Path(tempfile.gettempdir()) / f"proofreader_{data_yaml.name}"
        resolved.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        return resolved
    return data_yaml


def train_yolo(device: str | int = 0, data_yaml: Path = DATA_YAML_PATH, weights: str = "yolo26n.pt"):
    model = YOLO(weights)
    resolved_yaml = _resolve_data_yaml(data_yaml)
    return model.train(
        data=str(resolved_yaml),
        epochs=TRAINING_CONFIG["epochs"],
        imgsz=TRAINING_CONFIG["img_size"],
        device=device,
        plots=True,
        multi_scale=0.5,
        batch=TRAINING_CONFIG["batch_size"],
        patience=TRAINING_CONFIG["patience"],
        box=7.5,
        dfl=1.5,
        cls=1.5,
        mosaic=0.7,
        mixup=0.05,
        close_mosaic=TRAINING_CONFIG["close_mosaic_epochs"],
        overlap_mask=False,
        workers=8,
    )


def finish_training(
    file_path: str | Path,
    device: str | int = 0,
    data_yaml: Path = DATA_YAML_PATH,
    epochs: int = 16,
    batch: int | None = None,
    output_weights: Path | None = None,
):
    model = YOLO(str(file_path))
    resolved_yaml = _resolve_data_yaml(data_yaml)
    results = model.train(
        data=str(resolved_yaml),
        epochs=epochs,
        close_mosaic=max(4, epochs // 3),
        patience=6,
        imgsz=TRAINING_CONFIG["img_size"],
        batch=batch or TRAINING_CONFIG["batch_size"],
        device=device,
        mosaic=0.35,
        mixup=0.0,
        lr0=0.002,
        workers=4,
    )
    if output_weights is not None and results is not None:
        best_pt = Path(results.save_dir) / "weights" / "best.pt"
        if best_pt.exists():
            output_weights.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_pt, output_weights)
            print(f"Saved fine-tuned YOLO weights to {output_weights}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Train or fine-tune YOLO26n layout detector.")
    parser.add_argument("--weights", type=Path, default=ASSETS_PATH / "weights" / "yolo.pt")
    parser.add_argument("--data-yaml", type=Path, default=DATA_YAML_PATH)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--finetune", action="store_true")
    parser.add_argument("--output-weights", type=Path, default=ASSETS_PATH / "weights" / "yolo_v2.pt")
    args = parser.parse_args()

    dev: str | int = int(args.device) if args.device.isdigit() else args.device
    if args.finetune:
        finish_training(
            file_path=args.weights,
            device=dev,
            data_yaml=args.data_yaml,
            epochs=args.epochs,
            batch=args.batch,
            output_weights=args.output_weights,
        )
    else:
        train_yolo(device=dev, data_yaml=args.data_yaml, weights=str(args.weights))


if __name__ == "__main__":
    main()
