# AutismInsight NLP

**Multi-Task Classification of Autism Research and Scientific Evidence Using Transformers**

## Project overview

AutismInsight NLP is a graduate natural language processing project exploring automated categorization of autism-related biomedical research abstracts. The project compares a traditional machine-learning baseline with a transformer-based topic classifier and explores a separate evidence/uncertainty classification task.

**Research use only:** Model outputs summarize patterns in research text. They are not medical advice, clinical diagnoses, or measures of whether a genetic variant causes autism.

## Research tasks

1. **Topic classification:** Assign each abstract one primary research category: Genetics, Neuroscience, Immunology, Metabolism, or Interventions.
2. **Model comparison:** Compare TF-IDF + Logistic Regression against a transformer-based topic classifier using the same validated labels and data splits.
3. **Evidence and uncertainty classification (exploratory):** Develop a separate annotated dataset and classifier for how findings and uncertainty are expressed. Topic labels alone are not sufficient for this task.

## Team notebooks

|Notebook|Team 3 Contributors |Responsibility|
|-|-|-|
|Notebooks/01\_Data\_and\_TFIDF\_Baseline.ipynb|Saba Gebru|Data collection, cleaning, annotation preparation, TF-IDF + Logistic Regression baseline|
|Notebooks/02\_Transformer\_Topic\_Classifier.ipynb||Transformer-based topic classification and evaluation|
|Notebooks/03\_Evidence\_and\_Uncertainty\_Classifier.ipynb||Evidence/uncertainty annotation scheme, model, and evaluation|

## Repository structure

text
AutismInsight\_NLP/
├── Data/
│   ├── Raw/
│   │   └── autisminsight\_raw\_1000.csv
│   ├── Processed/
│   │   └── autisminsight\_pilot\_45.csv
│   ├── autisminsight\_label\_review.csv
│   ├── annotation\_member\_1.csv
│   ├── annotation\_member\_2.csv
│   └── annotation\_member\_3.csv
├── Notebooks/
│   ├── 01\_Data\_and\_TFIDF\_Baseline.ipynb
│   ├── 02\_Transformer\_Topic\_Classifier.ipynb
│   └── 03\_Evidence\_and\_Uncertainty\_Classifier.ipynb
├── Models/
├── Results/
└── Documentation/
    ├── README.md
    └── Annotation\_Guidelines.md  # planned


Some files and notebooks shown above are planned and may not exist yet. Models/ and Results/ will be populated after training and evaluation.

## Dataset status

* Pilot: 50 PubMed search records, reduced to 45 abstracts after deduplication and scope review.
* Expanded collection: 1,000 search/category records across five queries, corresponding to **956 unique PubMed articles**.
* Data/Raw/autisminsight\_raw\_1000.csv retains search/category records, including articles appearing under more than one search category.
* Data/autisminsight\_label\_review.csv contains one row per unique article for human review.
* Three proposed annotation files contain 319, 319, and 318 records respectively. Team assignments and annotation decisions are not yet finalized.

**Important:** PubMed search categories are *candidate labels*, not verified ground truth. Do not train or report final classifier performance using them as if they were independently validated annotations.

## Running the notebooks

1. Download or clone the entire AutismInsight\_NLP project folder; preserve the directory structure.
2. Use a Python environment with Jupyter and the libraries required by the notebook. The data/baseline notebook uses biopython, pandas, numpy, scikit-learn, and matplotlib.
3. Open Jupyter from the project root, or open a notebook while its working directory is Notebooks/.
4. Run the notebook's imports and project configuration cells first. Project paths should be resolved relative to the project folder; no personal absolute paths are required.
5. Use the existing CSV files for downstream analysis. Re-running PubMed downloads is unnecessary unless intentionally refreshing the dataset.
6. Complete and reconcile human annotations before final training/evaluation. Use shared train/validation/test splits and a fixed random seed for reproducible comparisons.

A portable configuration example (assuming Jupyter's working directory is the project root or Notebooks/):

python
from pathlib import Path

project\_dir = Path.cwd()
if project\_dir.name.lower() == "notebooks":
    project\_dir = project\_dir.parent

data\_dir = project\_dir / "Data"
raw\_dir = data\_dir / "Raw"
processed\_dir = data\_dir / "Processed"


## Evaluation plan

Report class-level precision, recall, F1-score, macro-F1, and confusion matrices on a held-out test set. Document class balance, annotation disagreements, data leakage checks, and representative errors. The baseline and transformer must use identical validated topic labels and test splits for a fair comparison.

## Ethics and limitations

* Research abstracts may not represent the full evidence in a paper.
* Search queries can introduce selection bias and overlapping categories.
* Annotation is subjective, especially for interdisciplinary abstracts.
* Model predictions must not be interpreted as clinical conclusions or causal evidence.
* Report data provenance, annotation decisions, limitations, and reproducibility details in the final submission.

## Project status

**In progress.** PubMed collection and annotation-file preparation are complete; human labeling, model training, and evaluation are pending.

