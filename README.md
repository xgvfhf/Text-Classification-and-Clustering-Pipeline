# TopicLens NLP

> A single reproducible pipeline for supervised text classification, unsupervised document clustering, topic inspection, visualisation, and Excel export.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-NLP-F7931E?logo=scikitlearn&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-20%20Newsgroups-8A2BE2)

## Workflow

```mermaid
flowchart LR
    A[20 Newsgroups] --> B[Clean balanced subset]
    B --> C[TF-IDF]
    C --> D[Logistic Regression / Naive Bayes / Linear SVM]
    C --> E[Truncated SVD]
    E --> F[K-Means / Agglomerative clustering]
    D --> G[Metrics and plots]
    F --> G
    G --> H[Excel workbook]
```

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install numpy pandas matplotlib scikit-learn openpyxl
python pipeline.py
```

The first run downloads the selected 20 Newsgroups documents. The pipeline uses 500 documents from each of three categories and writes tabular results and figures to a timestamped output directory.

## Experimental results

### Dataset

The experiment uses a subset of the **20 Newsgroups** dataset with three text categories:

- `rec.sport.hockey`
- `sci.space`
- `talk.politics.mideast`

A total of **1,500 documents** were selected, with **500 documents per category**. This creates a balanced dataset and prevents the evaluation metrics from being dominated by one class.

The dataset was divided into:

- **1,125 training documents** — 75%
- **375 testing documents** — 25%

Headers, footers, and quoted text were removed before training.

### Text Preprocessing

The text documents were transformed into numerical features using **TF-IDF vectorization**.

Main preprocessing parameters:

| Parameter | Value |
|---|---:|
| Maximum TF-IDF features | 5,000 |
| English stop words | Removed |
| Lowercase conversion | Enabled |
| Sublinear term frequency | Enabled |
| Random state | 42 |

For clustering, the TF-IDF matrix was reduced to **100 components** using **Truncated SVD**. Dimensionality reduction makes clustering faster and reduces noise in the sparse text representation.

---

## Classification Results

Three supervised classification algorithms were evaluated:

1. Logistic Regression
2. Multinomial Naive Bayes
3. Linear Support Vector Classifier

The models were evaluated using **test accuracy** and **macro-averaged F1 score**.

| Model | Test Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 0.9467 | 0.9467 |
| Multinomial Naive Bayes | 0.9413 | 0.9414 |
| Linear SVC | 0.9253 | 0.9254 |

<img width="3270" height="2065" alt="classification_performance" src="https://github.com/user-attachments/assets/d4e9ff73-8c40-41bc-a81d-b4e3ce5bc009" />


### Classification Interpretation

**Logistic Regression achieved the best overall result**, with an accuracy and macro F1 score of approximately **94.7%**.

Multinomial Naive Bayes produced a very similar result, reaching approximately **94.1% accuracy**. This indicates that word-frequency-based probabilistic methods work well for this dataset.

Linear SVC achieved approximately **92.5% accuracy**, which is still a strong result but slightly lower than the other two models.

The accuracy and macro F1 values are almost identical for all models. This is expected because the dataset is balanced, with the same number of documents in each class. Therefore, the models perform relatively consistently across all three categories rather than achieving high performance only on one dominant class.

Overall, all three classifiers successfully distinguish between hockey, space, and Middle East politics documents.

---

## Clustering Results

Two unsupervised clustering algorithms were evaluated:

1. K-Means
2. Agglomerative Clustering

The clustering results were compared with the original document categories using:

- **Adjusted Rand Index (ARI)**
- **Normalized Mutual Information (NMI)**

| Algorithm | ARI | NMI | Clusters | SVD Components |
|---|---:|---:|---:|---:|
| K-Means | 0.4003 | 0.5330 | 3 | 100 |
| Agglomerative Clustering | 0.3079 | 0.4373 | 3 | 100 |

<img width="2970" height="2065" alt="clustering_performance" src="https://github.com/user-attachments/assets/7f150032-795d-458b-a34e-1357e1b6cc7b" />


### Clustering Interpretation

**K-Means achieved the best clustering result**, with an ARI of **0.4003** and an NMI of **0.5330**.

Agglomerative Clustering produced lower scores, with an ARI of **0.3079** and an NMI of **0.4373**.

The clustering results are weaker than the classification results because clustering is an unsupervised task. The clustering algorithms do not receive the correct category labels during training and must discover the document groups only from similarities in their vocabulary.

An ARI value close to `1.0` represents almost perfect agreement with the original categories, while a value close to `0.0` represents agreement similar to a random assignment. Therefore, the K-Means ARI of `0.4003` indicates moderate agreement with the real classes.

The higher NMI value shows that the clusters still contain meaningful information about the original topics. However, some documents from different categories likely use overlapping vocabulary and are therefore assigned to the same cluster.

Increasing the number of documents and using 100 SVD components improved the clustering quality compared with the smaller version of the experiment.

---

## Overall Conclusion

The supervised classification models performed significantly better than the unsupervised clustering algorithms.

Logistic Regression was the strongest classification model, achieving approximately **94.7% accuracy**, while K-Means was the strongest clustering algorithm.

The difference between classification and clustering performance is expected:

- Classification models learn from known category labels.
- Clustering algorithms receive no labels and must independently identify the document structure.
- Text documents from different categories may still contain common words and related discussion topics.

The results demonstrate that TF-IDF features are highly effective for supervised text classification. They also provide a useful representation for clustering, although the discovered clusters do not perfectly reproduce the original categories.
