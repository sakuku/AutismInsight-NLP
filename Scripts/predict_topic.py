"""Load the saved Hugging Face model for later project integration."""
import argparse
from pathlib import Path
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def predict_topic(abstract, model_dir=None):
    """Return topic probabilities. These are not scientific-evidence certainty scores."""
    model_dir = Path(model_dir) if model_dir else Path(__file__).resolve().parents[1] / "Models" / "distilbert_topic_classifier"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    model.eval()
    inputs = tokenizer(abstract, truncation=True, max_length=256, return_tensors="pt")
    with torch.inference_mode():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
    i = int(probs.argmax())
    return {"topic": model.config.id2label[i], "topic_probability": float(probs[i]),
            "probabilities": {model.config.id2label[j]: float(p) for j, p in enumerate(probs)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("abstract", help="Research abstract to classify")
    parser.add_argument("--model-dir")
    args = parser.parse_args()
    print(predict_topic(args.abstract, args.model_dir))
