"""Reproducible Member 2 transformer training on the team's unchanged shared splits."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, get_linear_schedule_with_warmup

LABELS = ["Genetics", "Immunology", "Interventions", "Metabolism", "Neuroscience"]


@dataclass
class Config:
    model_name: str = "distilbert/distilbert-base-uncased"
    revision: str = "12040accade4e8a0f71eabdb258fecc2e7e948be"
    seed: int = 42
    epochs: int = 4
    learning_rate: float = 3e-5
    max_length: int = 256
    batch_size: int = 8
    gradient_accumulation_steps: int = 2
    weight_decay: float = 0.01
    warmup_ratio: float = 0.10
    max_grad_norm: float = 1.0
    cpu_threads: int = 4


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def audit_data(root):
    """Inspect only test IDs: do not read test text/labels or evaluate on test data."""
    data = root / "Data" / "Processed"
    frames = {s: pd.read_csv(data / f"{s}.csv", dtype=str, keep_default_na=False) for s in ("train", "validation")}
    for split, frame in frames.items():
        if not {"PMID", "Title", "Abstract", "Primary_Category"}.issubset(frame.columns):
            raise ValueError(f"Missing required columns: {split}")
        if not frame.PMID.is_unique or frame.PMID.eq("").any():
            raise ValueError(f"Missing/duplicate PMID: {split}")
        if frame.Abstract.str.strip().eq("").any() or not frame.Primary_Category.isin(LABELS).all():
            raise ValueError(f"Missing text or invalid label: {split}")
    test_ids = pd.read_csv(data / "test.csv", usecols=["PMID"], dtype=str).PMID
    ids = {s: set(df.PMID) for s, df in frames.items()}
    ids["test"] = set(test_ids)
    if not test_ids.is_unique:
        raise ValueError("Duplicate test IDs")
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if ids[a] & ids[b]:
            raise ValueError(f"PMID overlap: {a}/{b}")
    normalized = {s: set(df.Abstract.str.lower().str.split().str.join(" ")) for s, df in frames.items()}
    exact_overlap = len(normalized["train"] & normalized["validation"])
    if exact_overlap:
        raise ValueError("Exact normalized abstract overlap across train/validation")
    audit = {
        "counts": {**{s: len(df) for s, df in frames.items()}, "test_reserved": len(test_ids)},
        "class_counts": {s: {label: int((df.Primary_Category == label).sum()) for label in LABELS} for s, df in frames.items()},
        "train_validation_exact_normalized_abstract_overlap": exact_overlap,
        "all_three_splits_pmid_disjoint": True,
        "test_text_and_labels_read": False,
        "sha256": {s: hashlib.sha256((data / f"{s}.csv").read_bytes()).hexdigest() for s in frames},
        "input_column": "Abstract",
        "text_preprocessing": "No manual normalization; Hugging Face uncased tokenizer. Title and annotation metadata excluded.",
        "near_duplicate_audit_performed": False,
    }
    return frames, audit


class EncodedDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.encodings = tokenizer(list(texts), truncation=True, max_length=max_length)
        self.labels = [LABELS.index(x) for x in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {**{k: v[index] for k, v in self.encodings.items()}, "labels": self.labels[index]}


def metric_summary(truth, predicted):
    report = classification_report(truth, predicted, labels=LABELS, output_dict=True, zero_division=0)
    metrics = {"accuracy": float(accuracy_score(truth, predicted))}
    for name in ("macro", "weighted"):
        for key in ("precision", "recall", "f1-score"):
            metrics[f"{name}_{'f1' if key == 'f1-score' else key}"] = float(report[f"{name} avg"][key])
    return metrics, report


def predict_logits(model, loader, device):
    model.eval()
    logits, loss_sum, count = [], 0.0, 0
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            logits.append(outputs.logits.cpu())
            n = len(batch["labels"])
            loss_sum += outputs.loss.item() * n
            count += n
    return torch.cat(logits).numpy(), loss_sum / count


def run(root, config=None, local_model=None):
    root = Path(root).resolve()
    cfg = config or Config()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.cpu_threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    results = root / "results" / "transformer"
    model_dir = root / "Models" / "distilbert_topic_classifier"
    results.mkdir(parents=True, exist_ok=True)
    frames, audit = audit_data(root)
    save_json(results / "dataset_audit.json", audit)
    train, val = frames["train"], frames["validation"]
    source = str(local_model) if local_model else cfg.model_name
    kwargs = {"local_files_only": True} if local_model else {"revision": cfg.revision}
    tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={v: k for k, v in enumerate(LABELS)}, **kwargs,
    ).to(device)
    encoded = {s: EncodedDataset(df.Abstract, df.Primary_Category, tokenizer, cfg.max_length) for s, df in frames.items()}
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    generator = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(encoded["train"], batch_size=cfg.batch_size, shuffle=True, collate_fn=collator, generator=generator)
    val_loader = DataLoader(encoded["validation"], batch_size=cfg.batch_size, shuffle=False, collate_fn=collator)
    token_lengths = {s: [len(x) for x in tokenizer(list(df.Abstract), truncation=False, verbose=False)["input_ids"]] for s, df in frames.items()}
    audit["tokenization"] = {s: {"median_tokens": float(np.median(ls)), "truncated_articles": sum(n > cfg.max_length for n in ls), "max_length": cfg.max_length} for s, ls in token_lengths.items()}
    save_json(results / "dataset_audit.json", audit)
    decay = [p for n, p in model.named_parameters() if p.requires_grad and not ("bias" in n or "LayerNorm.weight" in n or "layer_norm.weight" in n)]
    no_decay = [p for n, p in model.named_parameters() if p.requires_grad and ("bias" in n or "LayerNorm.weight" in n or "layer_norm.weight" in n)]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}], lr=cfg.learning_rate)
    steps_per_epoch = (len(train_loader) + cfg.gradient_accumulation_steps - 1) // cfg.gradient_accumulation_steps
    total_steps = cfg.epochs * steps_per_epoch
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * cfg.warmup_ratio), total_steps)
    print(json.dumps({"device": str(device), "config": asdict(cfg), "dataset": audit["counts"], "optimizer_steps": total_steps}), flush=True)
    print("Training all transformer parameters on training abstracts only.", flush=True)
    start = time.monotonic()
    best_f1, best_loss, best_epoch, best_preds, best_logits = -1.0, float("inf"), None, None, None
    history = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses, examples = 0.0, 0
        epoch_start = time.monotonic()
        for i, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            output = model(**batch)
            n = len(batch["labels"])
            # Weight each microbatch by its examples, including the short final group.
            group_start = (i // cfg.gradient_accumulation_steps) * cfg.gradient_accumulation_steps * cfg.batch_size
            group_examples = min(cfg.gradient_accumulation_steps * cfg.batch_size, len(train) - group_start)
            (output.loss * n / group_examples).backward()
            losses += output.loss.item() * n
            examples += n
            if (i + 1) % cfg.gradient_accumulation_steps == 0 or i + 1 == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (i + 1) % 15 == 0:
                print(f"epoch {epoch}/{cfg.epochs} batch {i+1}/{len(train_loader)} loss={losses/examples:.4f} elapsed={time.monotonic()-epoch_start:.1f}s", flush=True)
        logits, val_loss = predict_logits(model, val_loader, device)
        predictions = [LABELS[i] for i in logits.argmax(axis=1)]
        metrics, _ = metric_summary(val.Primary_Category, predictions)
        entry = {"epoch": epoch, "training_loss": losses / examples, "validation_loss": val_loss, **metrics, "elapsed_seconds": time.monotonic() - start}
        history.append(entry)
        save_json(results / "training_history.json", history)
        print("EPOCH_RESULT " + json.dumps(entry), flush=True)
        if metrics["macro_f1"] > best_f1 or (metrics["macro_f1"] == best_f1 and val_loss < best_loss):
            best_f1, best_loss, best_epoch = metrics["macro_f1"], val_loss, epoch
            best_preds, best_logits = predictions, logits
            model.save_pretrained(model_dir, safe_serialization=True, max_shard_size="90MB")
            tokenizer.save_pretrained(model_dir)
            print(f"Saved best checkpoint from epoch {epoch}", flush=True)
    metrics, report = metric_summary(val.Primary_Category, best_preds)
    summary = {"model": "DistilBERT (full fine-tuning)", "pretrained_model": cfg.model_name, "pretrained_revision": cfg.revision,
        "training_articles": len(train), "validation_articles": len(val), "test_articles_reserved": audit["counts"]["test_reserved"],
        "evaluation_split": "validation", "selected_epoch": best_epoch, "selection_metric": "validation macro-F1; ties resolved by lower validation loss",
        "validation_accuracy": metrics["accuracy"], **metrics, "random_seed": cfg.seed,
        "training_seconds": time.monotonic() - start, "test_evaluated": False, "config": asdict(cfg)}
    save_json(results / "transformer_validation_metrics.json", summary)
    pd.DataFrame(report).T.to_csv(results / "transformer_classification_report.csv", index_label="category")
    matrix = confusion_matrix(val.Primary_Category, best_preds, labels=LABELS)
    pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(results / "transformer_confusion_matrix.csv", index_label="actual_category")
    fig, ax = plt.subplots(figsize=(9, 7))
    ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(ax=ax, cmap="Blues", xticks_rotation=35, colorbar=False)
    ax.set_title(f"DistilBERT validation confusion matrix (n={len(val)})")
    fig.tight_layout()
    fig.savefig(results / "transformer_confusion_matrix.png", dpi=160)
    plt.close(fig)
    probabilities = torch.softmax(torch.tensor(best_logits), dim=1).numpy()
    predictions = val[["PMID", "Title", "Primary_Category"]].copy()
    predictions["Predicted_Category"] = best_preds
    predictions["Model_Probability"] = probabilities.max(axis=1)
    predictions["Correct"] = predictions.Primary_Category.eq(predictions.Predicted_Category)
    for i, label in enumerate(LABELS):
        predictions[f"probability_{label}"] = probabilities[:, i]
    predictions.to_csv(results / "transformer_validation_predictions.csv", index=False)
    errors = predictions.loc[~predictions.Correct].copy()
    errors["Abstract"] = val.loc[~predictions.Correct, "Abstract"]
    errors.to_csv(results / "transformer_validation_errors.csv", index=False)
    # Rebuild, rather than deserialize a downloaded pickle. Match notebook 01 exactly.
    baseline = Pipeline([("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=2000, random_state=42))])
    baseline.fit(train.Abstract, train.Primary_Category)
    baseline_preds = baseline.predict(val.Abstract)
    baseline_metrics, baseline_report = metric_summary(val.Primary_Category, baseline_preds)
    save_json(results / "baseline_reproduced_metrics.json", baseline_metrics)
    pd.DataFrame(baseline_report).T.to_csv(results / "baseline_reproduced_classification_report.csv", index_label="category")
    recorded_baseline = json.loads((root / "results" / "baseline_validation_metrics.json").read_text())
    comparison = pd.DataFrame([{"model": "TF-IDF + Logistic Regression (reproduced)", **baseline_metrics}, {"model": "DistilBERT", **metrics}])
    comparison.to_csv(results / "model_comparison.csv", index=False)
    paired = predictions[["PMID", "Primary_Category", "Predicted_Category", "Correct"]].rename(columns={"Predicted_Category": "Transformer_Prediction", "Correct": "Transformer_Correct"})
    paired["Baseline_Prediction"] = baseline_preds
    paired["Baseline_Correct"] = val.Primary_Category.eq(baseline_preds)
    paired.to_csv(results / "paired_validation_predictions.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(3)
    keys = ["accuracy", "macro_f1", "weighted_f1"]
    for j, (name, scores) in enumerate((("TF-IDF baseline", baseline_metrics), ("DistilBERT", metrics))):
        bars = ax.bar(x + (j - .5) * .34, [scores[k] for k in keys], .34, label=name)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax.set_xticks(x, ["Accuracy", "Macro-F1", "Weighted-F1"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Validation score")
    ax.set_title("Same 128 validation abstracts, same labels")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(results / "model_comparison.png", dpi=160)
    plt.close(fig)
    packages = ["torch", "transformers", "huggingface-hub", "tokenizers", "safetensors", "numpy", "pandas", "scikit-learn", "matplotlib"]
    environment = {"python": platform.python_version(), "platform": platform.platform(), "device": str(device),
        "packages": {p: importlib.metadata.version(p) for p in packages}, "config": asdict(cfg),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "baseline_matches_recorded_accuracy": bool(abs(baseline_metrics["accuracy"] - recorded_baseline["validation_accuracy"]) < 1e-12),
        "deterministic_algorithms": "enabled with warnings; bitwise reproducibility across hardware not guaranteed"}
    save_json(results / "run_manifest.json", environment)
    (results / "requirements_lock.txt").write_text("\n".join(f"{p}=={environment['packages'][p]}" for p in packages) + "\n")
    save_json(model_dir / "training_metadata.json", {"metrics": summary, "dataset_sha256": audit["sha256"], "source_commit": environment["source_commit"]})
    print("FINAL_RESULT " + json.dumps(summary), flush=True)
    print("BASELINE_REPRODUCED " + json.dumps(baseline_metrics), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--local-model", type=Path)
    args = parser.parse_args()
    run(args.root, local_model=args.local_model)
