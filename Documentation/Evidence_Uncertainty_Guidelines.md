# AutismInsight NLP — Finding-Type and Uncertainty Annotation Guidelines

**Workstream:** Evidence and uncertainty classifier. These labels are separate from the five topic labels (Genetics, Neuroscience, Immunology, Metabolism, Interventions); topic labels are not used to infer them.

## Purpose

The topic classifier addresses what an abstract is about. This workstream addresses two other properties of the same abstract:

1. The kind of evidence it reports (finding type).
2. How firmly the authors state their main conclusion (uncertainty).

The labels are meant for research organization. They do not measure whether the science is correct and are not for clinical decisions.

## Scheme as originally labeled and as modeled

Annotation used four finding types and three uncertainty levels (defined below). After the labeled data was reviewed, the scheme was simplified for modeling only. Raw labels are kept in the annotation sheet.

- **Finding type:** `Synthesis` and `Narrative_Review` are merged into `Review`, because `Synthesis` was applied to many general overviews (about 5 of 60 abstracts labeled `Synthesis` mention a systematic or meta-analytic method). The single `Other` abstract is dropped. Modeled classes: `Primary_Study` and `Review`.
- **Uncertainty:** `Inconclusive` is merged into `Hedged`, because it was mostly applied to tentatively worded conclusions and few abstracts had null or mixed wording. Modeled classes: `Strong` and `Hedged`.
- **Known noise:** some abstracts labeled `Synthesis` are probably primary studies (for example, pilot trials).
- **Dependence between labels:** in this sample, `Strong` conclusions are almost all primary studies and `Hedged` ones are almost all reviews, so the uncertainty model partly reflects study type.

## Label set A — Finding type (one label per abstract)

| Label | Applies when the abstract | Typical cues |
|---|---|---|
| **Primary_Study** | Reports new data collected or analyzed by the authors (trial, cohort, case-control, laboratory or animal work, computational analysis of a dataset). | "we recruited", "participants", "randomized", "mice", "n = ", "we compared" |
| **Synthesis** | Is a systematic review, meta-analysis, or pooled analysis that combines results from multiple studies using a stated method. | "meta-analysis", "systematic review", "pooled", "studies were included" |
| **Narrative_Review** | Summarizes, discusses, or theorizes without new data and without a systematic method (overview, commentary, perspective, theory paper). | "this review", "we discuss", "we propose", "overview" |
| **Other** | Is a protocol, case report, tool or method description, guideline, or cannot be classified. | "protocol", "case report", "we describe a tool" |

A review that includes a small original analysis is labeled by its main contribution.

## Label set B — Uncertainty (one label per abstract)

The label reflects the language used for the main conclusion, usually the last one to three sentences or the Conclusion section, not the background.

| Label | Main conclusion is | Example wording |
|---|---|---|
| **Strong** | Stated as demonstrated or established, without meaningful hedging. | "demonstrated", "confirms", "significantly reduced", "is essential for" |
| **Hedged** | Stated tentatively, with caveats, or as a possibility requiring further work. | "may", "suggests", "preliminary", "further research is needed", "promising" |
| **Inconclusive** | Explicitly null, mixed, conflicting, or described as supported by insufficient evidence. | "no significant difference", "inconsistent findings", "evidence is insufficient" |

Conventions:
- A single mention of future work at the end does not by itself make a firm result `Hedged`; the wording of the result itself decides.
- A null result stated firmly is judged by how firmly the null is claimed; one presented as unresolved or underpowered is `Inconclusive`.
- An abstract with no conclusion language (for example, a background-only paragraph or a protocol) is marked `Needs Discussion` and left without an uncertainty label.

## Annotation procedure

The annotation sheet (`evidence_annotation_sheet.csv`) holds about 200 abstracts sampled from the team's shared train, validation and test files, so each PMID keeps the split it was assigned and there is no leakage across splits. Each abstract is read in full (title and abstract) and given one label per set in `Human_Finding_Type` and `Human_Uncertainty`. `Review_Status` is `Reviewed` when both labels are assigned and `Needs Discussion` otherwise, with an explanation in `Notes` where needed. The `Suggested_*` columns contain keyword-rule guesses that were hidden from the annotator during labeling and are not used as labels.

## Agreement check

Twenty abstracts are flagged `Calibration_Set = True` for independent labeling by a second rater working without access to the first rater's labels. Cohen's kappa is computed for each label set from those 20 abstracts, and disagreements are listed for discussion. As of this version, a second rater's labels have not been added, so agreement has not been measured.

## Limitations

- Labels are at the abstract level; one abstract can contain several claims of different strength.
- Hedging language reflects writing style and field norms as well as true uncertainty.
- The labeled set is small (about 200), so metrics carry wide uncertainty and the test split is very small.
- Annotation was done by a single rater, and the original `Synthesis` and `Inconclusive` classes were applied inconsistently, which is why they were merged for modeling.
- Suggestions were produced by simple keyword rules; final labels are human-assigned.
