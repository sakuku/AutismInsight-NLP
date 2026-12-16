---
language: en
license: apache-2.0
base_model: distilbert/distilbert-base-uncased
pipeline_tag: text-classification
tags:
- autism-research
- research-topic-classification
---
# AutismInsight NLP: DistilBERT topic classifier

Fine-tuned by Aishwarya Doni's Member 2 workstream using an AI coding assistant.
Five classes: Genetics, Immunology, Interventions, Metabolism, Neuroscience.
Input: research abstract only. Maximum input length: 256 tokens.

Trained on the team's 597 shared training articles; checkpoint selected on 128 validation articles.
Validation accuracy: 0.859375; macro-F1: 0.855507.
The reserved test set was not evaluated. Full model settings, split hashes, error analysis and limitations are in `Documentation/Member_2_Transformer_Report.md` and `results/transformer/`.

This is a research-organization model for a course project, not a clinical tool. Do not use it for diagnosis, treatment choice, evidence quality or scientific certainty. Probabilities are uncalibrated topic-class scores. Labels inherit the shared dataset's annotation limitations, the dataset is small/search-selected, categories overlap, and long abstracts are truncated.

Load the whole directory with `AutoTokenizer.from_pretrained(path)` and `AutoModelForSequenceClassification.from_pretrained(path)`. The label mapping is stored in config.json. Pretrained model revision: `12040accade4e8a0f71eabdb258fecc2e7e948be`. Original model license: Apache 2.0; dataset/article rights are separate.
