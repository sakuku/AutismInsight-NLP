"""Independent saved-checkpoint and metric verification; never evaluate final test data."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
from train_transformer import LABELS, Config, EncodedDataset, audit_data, metric_summary, predict_logits, save_json

root = Path(__file__).resolve().parents[1]
out = root / "results/transformer"
cfg = Config()
torch.set_num_threads(cfg.cpu_threads)
frames, audit = audit_data(root)
recorded_audit = json.loads((out / "dataset_audit.json").read_text())
assert audit["sha256"] == recorded_audit["sha256"]
metrics = json.loads((out / "transformer_validation_metrics.json").read_text())
tokenizer = AutoTokenizer.from_pretrained(root / "Models/distilbert_topic_classifier", local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(root / "Models/distilbert_topic_classifier", local_files_only=True)
assert [model.config.id2label[i] for i in range(len(LABELS))] == LABELS
val = frames["validation"]
ds = EncodedDataset(val.Abstract, val.Primary_Category, tokenizer, cfg.max_length)
loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=DataCollatorWithPadding(tokenizer))
logits, loss = predict_logits(model, loader, torch.device("cpu"))
preds = [LABELS[i] for i in logits.argmax(axis=1)]
saved = pd.read_csv(out / "transformer_validation_predictions.csv", dtype={"PMID": str})
assert list(saved.PMID) == list(val.PMID)
assert list(saved.Predicted_Category) == preds
computed, report = metric_summary(val.Primary_Category, preds)
for key, value in computed.items():
    assert abs(value - metrics[key]) < 1e-12, key
probabilities = torch.softmax(torch.tensor(logits), dim=-1).numpy()
np.testing.assert_allclose(probabilities, saved[[f"probability_{x}" for x in LABELS]].to_numpy(), atol=1e-5, rtol=1e-5)
matrix = pd.read_csv(out / "transformer_confusion_matrix.csv", index_col=0).to_numpy()
assert matrix.sum() == len(val) and np.trace(matrix) == sum(np.array(preds) == val.Primary_Category.to_numpy())
assert abs(matrix.trace() / matrix.sum() - metrics["accuracy"]) < 1e-12
history = json.loads((out / "training_history.json").read_text())
best = sorted(history, key=lambda e: (-e["macro_f1"], e["validation_loss"]))[0]
assert metrics["selected_epoch"] == best["epoch"]
result = {"saved_model_reload": "passed", "validation_predictions_matched": len(preds),
    "probabilities_matched_within_1e_5": True, "all_summary_metrics_recomputed": True,
    "confusion_matrix_total_and_diagonal_verified": True, "checkpoint_selection_verified": True,
    "dataset_hashes_unchanged": True, "test_evaluated": False}
save_json(out / "verification.json", result)
print(json.dumps(result, indent=2))
