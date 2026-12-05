from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

EVAL_MODES = ("Full", "TT", "TS", "ST", "SS")
SOURCE_MODE_NAMES = ("text_text", "text_speech", "speech_text", "speech_speech")


def find_project_root(specified: str | None) -> Path:
    if specified:
        root = Path(specified).expanduser().resolve()
        if not (root / "source" / "training" / "model_factory.py").is_file():
            raise FileNotFoundError(f"Không tìm thấy thư mục codebase ở: {root}")
        return root

    script_dir = Path(__file__).resolve().parent
    cwd = Path.cwd().resolve()
    candidates = [script_dir, cwd, *cwd.parents, Path("/kaggle/working/KLTN")]
    for base in candidates:
        for root in (base, base / "KLTN"):
            if (root / "source" / "training" / "model_factory.py").is_file():
                return root.resolve()
    raise FileNotFoundError(
        "Không tự tìm thấy codebase. Hãy truyền --project-root /kaggle/working/KLTN"
    )


def resolve_project_path(value: str | None, root: Path, default: Path) -> Path:
    if value is None:
        return default.resolve()
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def percentage(numerator: float, denominator: float) -> float:
    return 100.0 * numerator / denominator if denominator else 0.0


def confusion_statistics(confusion: torch.Tensor, label_names: list[str]) -> dict[str, Any]:
    """Rows=true label, columns=predicted label; includes support-weighted F1."""
    cm = confusion.detach().to(device="cpu", dtype=torch.int64)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1] or cm.shape[0] != len(label_names):
        raise ValueError(f"Confusion matrix sai kích thước: {tuple(cm.shape)}")
    tp = cm.diag().to(torch.float64)
    support = cm.sum(dim=1).to(torch.float64)
    predicted = cm.sum(dim=0).to(torch.float64)
    precision = torch.where(predicted > 0, tp / predicted.clamp_min(1), 0)
    recall = torch.where(support > 0, tp / support.clamp_min(1), 0)
    sum_pr = precision + recall
    f1 = torch.where(sum_pr > 0, 2 * precision * recall / sum_pr.clamp_min(1e-12), 0)
    total = int(cm.sum().item())
    correct = int(cm.diag().sum().item())
    if total <= 0:
        raise ValueError("Không có mẫu nào để đánh giá.")
    per_class = [
        {
            "label": label_names[i],
            "support": int(support[i].item()),
            "predicted": int(predicted[i].item()),
            "precision_pct": float(precision[i].item() * 100),
            "recall_pct": float(recall[i].item() * 100),
            "f1_pct": float(f1[i].item() * 100),
        }
        for i in range(len(label_names))
    ]
    return {
        "samples": total,
        "correct": correct,
        "incorrect": total - correct,
        "accuracy_pct": percentage(correct, total),
        "macro_f1_pct": float(f1.mean().item() * 100),
        "weighted_f1_pct": float((f1 * support).sum().item() / total * 100),
        "per_class": per_class,
        "confusion": cm.tolist(),
    }


def write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def format_text_report(
    metadata: dict[str, Any], results: dict[str, dict[str, Any]], label_names: list[str]
) -> str:
    lines = [
        "VI ST-MOE - SINGLE-MODE ABLATION / KẾT QUẢ ĐÁNH GIÁ THEO MODE",
        "=" * 90,
        "Phương pháp: Full dùng fusion của 4 mode; TT/TS/ST/SS dùng riêng moe_output",
        "             của mode tương ứng qua classifier đã huấn luyện.",
        "Lưu ý: Đây là phép đánh giá ablation trên feature đầy đủ, KHÔNG phải inference",
        "       với đầu vào chỉ tồn tại một mode ở cấp độ dataset/API.",
        f"Thời gian UTC   : {metadata['created_at_utc']}",
        f"Codebase        : {metadata['project_root']}",
        f"Checkpoint      : {metadata['checkpoint']}",
        f"Dữ liệu Test    : {metadata['test_features']}",
        f"Mô hình         : {metadata['model_name']}",
        f"Feature source  : {metadata['feature_source']}",
        f"Best epoch      : {metadata['best_epoch']}",
        f"Selection metric: {metadata['selection_metric']}",
        f"Thiết bị        : {metadata['device']}",
        "",
        "TỔNG HỢP KẾT QUẢ TRÊN TẬP TEST",
        "-" * 90,
        f"{'Mode':<9}{'Mẫu':>8}{'Đúng':>9}{'Sai':>9}{'Accuracy (%)':>17}"
        f"{'Macro-F1 (%)':>17}{'Weighted-F1 (%)':>20}",
        "-" * 90,
    ]
    for mode in EVAL_MODES:
        r = results[mode]
        lines.append(
            f"{mode:<9}{r['samples']:>8d}{r['correct']:>9d}{r['incorrect']:>9d}"
            f"{r['accuracy_pct']:>17.4f}{r['macro_f1_pct']:>17.4f}"
            f"{r['weighted_f1_pct']:>20.4f}"
        )
    full = results["Full"]
    lines.extend(["", "CHÊNH LỆCH SO VỚI FULL (điểm phần trăm)", "-" * 59])
    for mode in EVAL_MODES[1:]:
        r = results[mode]
        lines.append(
            f"{mode}: ΔAccuracy={r['accuracy_pct']-full['accuracy_pct']:+.4f}; "
            f"ΔMacro-F1={r['macro_f1_pct']-full['macro_f1_pct']:+.4f}"
        )
    for mode in EVAL_MODES:
        r = results[mode]
        lines.extend([
            "",
            "=" * 90,
            f"CHI TIẾT MODE {mode}",
            "-" * 90,
            f"{'Nhãn':<18}{'Số mẫu':>10}{'Precision (%)':>17}"
            f"{'Recall (%)':>15}{'F1-score (%)':>17}",
        ])
        for cls in r["per_class"]:
            lines.append(
                f"{cls['label']:<18}{cls['support']:>10d}"
                f"{cls['precision_pct']:>17.4f}{cls['recall_pct']:>15.4f}"
                f"{cls['f1_pct']:>17.4f}"
            )
        lines.extend(["", "Confusion matrix: hàng=nhãn thật; cột=nhãn dự đoán"])
        confusion_header = r"True\Pred"
        lines.append(f"{confusion_header:<18}" + "".join(f"{x:>17}" for x in label_names))
        for label, values in zip(label_names, r["confusion"]):
            lines.append(f"{label:<18}" + "".join(f"{v:>17d}" for v in values))
    lines.extend(["", "KẾT THÚC BÁO CÁO", ""])
    return "\n".join(lines)


def evaluate(args: argparse.Namespace) -> None:
    root = find_project_root(args.project_root)
    if str(root.parent) not in sys.path:
        sys.path.insert(0, str(root.parent))

    from KLTN.source.data.config import DEFAULT_LABEL_MAPPING
    from KLTN.source.data.schemas import INPUT_MODE_NAMES
    from KLTN.source.training.model_factory import build_model
    from KLTN.source.training.feature_dataset import FeatureTensorDataset, FeatureBatchCollator

    if tuple(INPUT_MODE_NAMES) != SOURCE_MODE_NAMES:
        raise RuntimeError(f"Thứ tự mode thay đổi, phải cập nhật script: {INPUT_MODE_NAMES}")
    if sorted(DEFAULT_LABEL_MAPPING.values()) != list(range(len(DEFAULT_LABEL_MAPPING))):
        raise RuntimeError("Nhãn trong DEFAULT_LABEL_MAPPING phải có ID liên tiếp từ 0.")
    label_names = [
        name for name, _ in sorted(DEFAULT_LABEL_MAPPING.items(), key=lambda kv: kv[1])
    ]
    num_labels = len(label_names)

    checkpoint_path = resolve_project_path(
        args.checkpoint,
        root,
        root / "outputs/deepseek_moe_counterfactual_utility/sonar/best_model.pt",
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Không thấy checkpoint: {checkpoint_path}")
    # Chỉ tải checkpoint tin cậy do chính bạn tạo ra (weights_only=False).
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("config"), dict):
        raise ValueError("Checkpoint thiếu 'config' hoặc không đúng định dạng của Trainer.")
    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint thiếu 'model_state_dict'.")
    config = checkpoint["config"]
    if int(config.get("num_modes", 4)) != 4:
        raise ValueError("Script cần checkpoint ViST-MoE gồm đúng 4 mode TT/TS/ST/SS.")
    if int(config.get("num_labels", 3)) != num_labels:
        raise ValueError("Số lớp trong checkpoint không khớp DEFAULT_LABEL_MAPPING.")
    if config.get("model_name") != "deepseek_moe":
        raise ValueError(
            f"Script được thiết kế cho ViST-MoE (deepseek_moe), got {config.get('model_name')!r}."
        )

    if args.test:
        test_path = resolve_project_path(args.test, root, root / "Features/sonar_16k/test.pt")
    else:
        feature_source = config.get("feature_source", "sonar")
        test_in_config = config.get("feature_sources", {}).get(feature_source, {}).get("test")
        test_path = resolve_project_path(
            str(test_in_config) if test_in_config else None,
            root,
            root / "Features/sonar_16k/test.pt",
        )
    if not test_path.is_file():
        raise FileNotFoundError(f"Không thấy file Test: {test_path}")

    output_dir = resolve_project_path(args.output_dir, root, checkpoint_path.parent)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.output_prefix or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in args.output_prefix):
        raise ValueError("--output-prefix chỉ được gồm chữ, số, dấu - hoặc _.")
    prefix = args.output_prefix

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    ))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda nhưng PyTorch không nhận GPU.")

    model = build_model(config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to(device)
    model.eval()
    dataset = FeatureTensorDataset(test_path, expected_feature_dim=int(config["input_dim"]))
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=FeatureBatchCollator(expected_feature_dim=int(config["input_dim"])),
    )

    confusions = {
        mode: torch.zeros((num_labels, num_labels), dtype=torch.int64)
        for mode in EVAL_MODES
    }
    prediction_rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for batch in loader:
            features = batch["features"].to(device, non_blocking=device.type == "cuda")
            true_ids = batch["labels"].to(dtype=torch.int64, device="cpu")
            outputs = model(features)
            moe_output = outputs.get("moe_output")
            if moe_output is None or moe_output.ndim != 3 or moe_output.shape[1] != 4:
                raise RuntimeError("Model phải trả về 'moe_output' dạng [B, 4, H].")
            logits_by_mode = {"Full": outputs["logits"]}
            for idx, mode in enumerate(EVAL_MODES[1:]):
                logits_by_mode[mode] = model.classifier(moe_output[:, idx, :])

            predictions_by_mode: dict[str, torch.Tensor] = {}
            confidences_by_mode: dict[str, torch.Tensor] = {}
            for name, logits in logits_by_mode.items():
                probs = torch.softmax(logits, dim=-1)
                confidence, pred_ids = probs.max(dim=-1)
                preds_cpu = pred_ids.cpu()
                predictions_by_mode[name] = preds_cpu
                confidences_by_mode[name] = confidence.cpu()
                encoded = true_ids * num_labels + preds_cpu
                confusions[name] += torch.bincount(
                    encoded, minlength=num_labels * num_labels
                ).reshape(num_labels, num_labels)

            for i in range(len(true_ids)):
                true_idx = int(true_ids[i])
                row: dict[str, Any] = {
                    "sample_index": batch["sample_indices"][i],
                    "sample_id": batch["ids"][i] if batch["ids"][i] is not None else "",
                    "true_label": label_names[true_idx],
                    "true_label_id": true_idx,
                }
                for mode in EVAL_MODES:
                    predicted_idx = int(predictions_by_mode[mode][i])
                    row[f"pred_{mode}"] = label_names[predicted_idx]
                    row[f"correct_{mode}"] = int(predicted_idx == true_idx)
                    row[f"confidence_{mode}"] = round(float(confidences_by_mode[mode][i]), 7)
                prediction_rows.append(row)

    results = {mode: confusion_statistics(confusions[mode], label_names) for mode in EVAL_MODES}
    total_expected = len(dataset)
    if any(r["samples"] != total_expected for r in results.values()):
        raise RuntimeError("Số lượng mẫu đánh giá không nhất quán giữa các mode.")

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(root),
        "checkpoint": str(checkpoint_path),
        "test_features": str(test_path),
        "output_directory": str(output_dir),
        "model_name": config["model_name"],
        "feature_source": config.get("feature_source", "unknown"),
        "best_epoch": checkpoint.get("epoch"),
        "selection_metric": checkpoint.get("selection_metric", "unknown"),
        "selection_score": checkpoint.get("score"),
        "device": str(device),
        "sample_count": total_expected,
        "evaluation_type": "full_forward_and_individual_moe_output_classifier_ablation",
        "not_genuine_missing_modality_input": True,
        "mode_order": list(EVAL_MODES),
        "label_mapping": DEFAULT_LABEL_MAPPING,
    }

    summary_columns = [
        "mode", "samples", "correct", "incorrect", "accuracy_pct", "macro_f1_pct",
        "weighted_f1_pct", "delta_accuracy_vs_full_pp", "delta_macro_f1_vs_full_pp",
    ]
    full = results["Full"]
    summary_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    for mode in EVAL_MODES:
        r = results[mode]
        summary_rows.append({
            "mode": mode,
            "samples": r["samples"], "correct": r["correct"], "incorrect": r["incorrect"],
            "accuracy_pct": round(r["accuracy_pct"], 4),
            "macro_f1_pct": round(r["macro_f1_pct"], 4),
            "weighted_f1_pct": round(r["weighted_f1_pct"], 4),
            "delta_accuracy_vs_full_pp": round(r["accuracy_pct"] - full["accuracy_pct"], 4),
            "delta_macro_f1_vs_full_pp": round(r["macro_f1_pct"] - full["macro_f1_pct"], 4),
        })
        for cls in r["per_class"]:
            per_class_rows.append({"mode": mode, **{
                k: round(v, 4) if isinstance(v, float) else v for k, v in cls.items()
            }})
        for true_label, values in zip(label_names, r["confusion"]):
            confusion_rows.append({
                "mode": mode, "true_label": true_label,
                **{f"pred_{label}": count for label, count in zip(label_names, values)},
            })

    files = {
        "results_csv": output_dir / f"{prefix}_results.csv",
        "report_txt": output_dir / f"{prefix}_report.txt",
        "report_json": output_dir / f"{prefix}_report.json",
        "per_class_csv": output_dir / f"{prefix}_per_class.csv",
        "confusions_csv": output_dir / f"{prefix}_confusions.csv",
        "predictions_csv": output_dir / f"{prefix}_predictions.csv",
    }
    write_csv(files["results_csv"], summary_columns, summary_rows)
    write_csv(
        files["per_class_csv"],
        ["mode", "label", "support", "predicted", "precision_pct", "recall_pct", "f1_pct"],
        per_class_rows,
    )
    write_csv(
        files["confusions_csv"],
        ["mode", "true_label", *[f"pred_{label}" for label in label_names]],
        confusion_rows,
    )
    pred_columns = ["sample_index", "sample_id", "true_label", "true_label_id"]
    for mode in EVAL_MODES:
        pred_columns.extend([f"pred_{mode}", f"correct_{mode}", f"confidence_{mode}"])
    write_csv(files["predictions_csv"], pred_columns, prediction_rows)
    files["report_txt"].write_text(format_text_report(metadata, results, label_names), encoding="utf-8")
    files["report_json"].write_text(
        json.dumps({"metadata": metadata, "results": results}, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\nKẾT QUẢ ĐÁNH GIÁ THEO MODE - TEST")
    print("-" * 75)
    print(f"{'Mode':<8}{'Samples':>10}{'Correct':>10}{'Accuracy (%)':>18}{'Macro-F1 (%)':>19}")
    print("-" * 75)
    for mode in EVAL_MODES:
        r = results[mode]
        print(f"{mode:<8}{r['samples']:>10}{r['correct']:>10}{r['accuracy_pct']:>18.2f}{r['macro_f1_pct']:>19.2f}")
    print("-" * 75)
    print("\nĐÃ LƯU KẾT QUẢ VÀO THƯ MỤC:", output_dir)
    for key, path in files.items():
        print(f"- {key}: {path.name}")
    print("\nLưu ý: TT/TS/ST/SS là ablation từ checkpoint 4-mode, không phải đầu vào thiếu mode thực sự.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Đánh giá checkpoint ViST-MoE trên Full/TT/TS/ST/SS, xuất CSV/JSON/TXT."
    )
    parser.add_argument("--project-root", default=None, help="Thư mục KLTN, ví dụ /kaggle/working/KLTN")
    parser.add_argument("--checkpoint", default=None, help="best_model.pt; mặc định outputs/.../sonar/best_model.pt")
    parser.add_argument("--test", default=None, help="File Test .pt; mặc định lấy từ feature_sources trong checkpoint")
    parser.add_argument("--output-dir", default=None, help="Thư mục kết quả; mặc định là thư mục của checkpoint")
    parser.add_argument("--output-prefix", default="single_mode_test", help="Tiền tố tên file kết quả")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("--batch-size >= 1 và --num-workers >= 0.")
    return args


def main(
    test_path: str | Path | None = "Features/ViNLI/test.pt",
    output_dir: str | Path | None = "outputs/evaluate/ViNLI",
    *,
    argv: list[str] | None = None,
) -> None:
    """Evaluate a selected feature file; CLI paths override these defaults."""
    args = parse_args(argv)
    if args.test is None and test_path is not None:
        args.test = str(test_path)
    if args.output_dir is None and output_dir is not None:
        args.output_dir = str(output_dir)
    evaluate(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"\nLỖI: {exc}", file=sys.stderr)
        sys.exit(1)
