# hw3_text_ml_ultra.py
# Homework 3: Text Classification and Clustering

from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib

# Use a non-interactive backend to save plots without opening windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import fetch_20newsgroups
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    f1_score,
    normalized_mutual_info_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


# ============================================================
# Global configuration
# ============================================================

RANDOM_STATE = 42
DOCUMENTS_PER_CLASS = 30
TEST_SIZE = 0.25
MAX_TFIDF_FEATURES = 1000
SVD_COMPONENTS = 20

np.random.seed(RANDOM_STATE)

CATEGORIES = [
    "sci.space",
    "rec.sport.hockey",
    "talk.politics.mideast",
]


# ============================================================
# 1. Dataset collection
# ============================================================

def collect_dataset():
    """
    Download and prepare a small subset of the 20 Newsgroups dataset.

    Three categories are used. The function selects 30 non-empty
    documents from each category.

    Returns:
        df: DataFrame with text, numeric labels, and category names.
        target_names: List containing the category names.
    """

    try:
        dataset = fetch_20newsgroups(
            subset="train",
            categories=CATEGORIES,
            remove=("headers", "footers", "quotes"),
            shuffle=True,
            random_state=RANDOM_STATE,
        )
    except Exception as error:
        raise RuntimeError(
            "The 20 Newsgroups dataset could not be downloaded. "
            "An internet connection may be required for the first run."
        ) from error

    texts = []
    labels = []

    # Select the required number of non-empty documents from each class
    for class_id in np.unique(dataset.target):
        class_indices = np.where(dataset.target == class_id)[0]
        selected_documents = 0

        for document_index in class_indices:
            text = dataset.data[document_index]

            # Skip empty or invalid documents
            if not isinstance(text, str) or not text.strip():
                continue

            texts.append(text.strip())
            labels.append(int(dataset.target[document_index]))

            selected_documents += 1

            if selected_documents >= DOCUMENTS_PER_CLASS:
                break

        if selected_documents < DOCUMENTS_PER_CLASS:
            raise ValueError(
                f"Only {selected_documents} non-empty documents were found "
                f"for class ID {class_id}."
            )

    target_names = list(dataset.target_names)

    df = pd.DataFrame(
        {
            "text": texts,
            "label_id": labels,
        }
    )

    # Convert numeric labels into readable category names
    label_mapping = {
        class_id: class_name
        for class_id, class_name in enumerate(target_names)
    }

    df["label"] = df["label_id"].map(label_mapping)

    # Shuffle the final dataset
    df = df.sample(
        frac=1,
        random_state=RANDOM_STATE,
    ).reset_index(drop=True)

    return df, target_names


# ============================================================
# 2. Text classification
# ============================================================

def run_classification(df, target_names):
    """
    Train and evaluate three text classification algorithms:

    1. Logistic Regression
    2. Linear Support Vector Classifier
    3. Multinomial Naive Bayes

    TF-IDF is used to convert text into numerical features.

    Returns:
        classification_results: Main metrics for each model.
        classification_reports: Detailed metrics for every class.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label_id"],
        test_size=TEST_SIZE,
        stratify=df["label_id"],
        random_state=RANDOM_STATE,
    )

    classifiers = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            random_state=RANDOM_STATE,
        ),
        "Linear SVC": LinearSVC(
            C=1.0,
            random_state=RANDOM_STATE,
        ),
        "Multinomial Naive Bayes": MultinomialNB(
            alpha=1.0,
        ),
    }

    result_rows = []
    report_rows = []

    class_ids = list(range(len(target_names)))

    for model_name, classifier in classifiers.items():
        print(f"  Training {model_name}...")

        # Create a complete TF-IDF and classification pipeline
        pipeline = Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        stop_words="english",
                        max_features=MAX_TFIDF_FEATURES,
                        lowercase=True,
                    ),
                ),
                ("classifier", classifier),
            ]
        )

        # Train the pipeline
        pipeline.fit(X_train, y_train)

        # Predict labels for the test set
        y_pred = pipeline.predict(X_test)

        # Calculate the main classification metrics
        accuracy = accuracy_score(y_test, y_pred)

        macro_f1 = f1_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0,
        )

        result_rows.append(
            {
                "Model": model_name,
                "Test Accuracy": accuracy,
                "Test F1 Macro": macro_f1,
            }
        )

        # Generate detailed metrics for every class
        report = classification_report(
            y_test,
            y_pred,
            labels=class_ids,
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        )

        for label_name, statistics in report.items():
            if not isinstance(statistics, dict):
                continue

            report_rows.append(
                {
                    "Model": model_name,
                    "Label": label_name,
                    "Precision": statistics.get("precision", np.nan),
                    "Recall": statistics.get("recall", np.nan),
                    "F1 Score": statistics.get("f1-score", np.nan),
                    "Support": statistics.get("support", np.nan),
                }
            )

    classification_results = pd.DataFrame(result_rows)
    classification_reports = pd.DataFrame(report_rows)

    # Sort the models by macro F1 score
    classification_results = classification_results.sort_values(
        by="Test F1 Macro",
        ascending=False,
    ).reset_index(drop=True)

    return classification_results, classification_reports


# ============================================================
# 3. Text clustering
# ============================================================

def run_clustering(df):
    """
    Cluster the documents using K-Means and Agglomerative Clustering.

    TF-IDF is used for vectorization, and Truncated SVD is used
    for dimensionality reduction.

    Returns:
        DataFrame containing ARI and NMI metrics.
    """

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=MAX_TFIDF_FEATURES,
        lowercase=True,
    )

    X_tfidf = vectorizer.fit_transform(df["text"])

    true_labels = df["label_id"].to_numpy()
    number_of_clusters = len(np.unique(true_labels))

    # Select a valid number of SVD components
    number_of_components = min(
        SVD_COMPONENTS,
        X_tfidf.shape[0] - 1,
        X_tfidf.shape[1] - 1,
    )

    if number_of_components < 2:
        raise ValueError(
            "There are not enough documents or TF-IDF features "
            "to perform dimensionality reduction."
        )

    # Reduce the dimensionality of the TF-IDF matrix
    svd = TruncatedSVD(
        n_components=number_of_components,
        random_state=RANDOM_STATE,
    )

    X_reduced = svd.fit_transform(X_tfidf)

    clustering_rows = []

    # --------------------------------------------------------
    # K-Means clustering
    # --------------------------------------------------------

    print("  Running K-Means...")

    kmeans = KMeans(
        n_clusters=number_of_clusters,
        n_init=10,
        random_state=RANDOM_STATE,
    )

    kmeans_predictions = kmeans.fit_predict(X_reduced)

    clustering_rows.append(
        {
            "Algorithm": "K-Means",
            "ARI": adjusted_rand_score(
                true_labels,
                kmeans_predictions,
            ),
            "NMI": normalized_mutual_info_score(
                true_labels,
                kmeans_predictions,
            ),
            "Number of Clusters": number_of_clusters,
            "SVD Components": number_of_components,
        }
    )

    # --------------------------------------------------------
    # Agglomerative clustering
    # --------------------------------------------------------

    print("  Running Agglomerative Clustering...")

    agglomerative = AgglomerativeClustering(
        n_clusters=number_of_clusters,
    )

    agglomerative_predictions = agglomerative.fit_predict(X_reduced)

    clustering_rows.append(
        {
            "Algorithm": "Agglomerative Clustering",
            "ARI": adjusted_rand_score(
                true_labels,
                agglomerative_predictions,
            ),
            "NMI": normalized_mutual_info_score(
                true_labels,
                agglomerative_predictions,
            ),
            "Number of Clusters": number_of_clusters,
            "SVD Components": number_of_components,
        }
    )

    return pd.DataFrame(clustering_rows)


# ============================================================
# 4. Results visualization
# ============================================================

def create_plots(
    df,
    classification_results,
    clustering_results,
):
    """
    Create and save visualizations for the dataset and model results.

    The function creates:
    1. Class distribution plot
    2. Classification model comparison plot
    3. Clustering algorithm comparison plot
    """

    plots_directory = Path("results") / "plots"

    plots_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Plot 1: Class distribution
    # --------------------------------------------------------

    class_counts = (
        df["label"]
        .value_counts()
        .sort_index()
    )

    figure, axis = plt.subplots(figsize=(10, 6))

    axis.bar(
        class_counts.index,
        class_counts.values,
    )

    axis.set_title("Document Distribution by Class")
    axis.set_xlabel("Text Category")
    axis.set_ylabel("Number of Documents")
    axis.set_ylim(0, max(class_counts.values) + 5)

    axis.tick_params(
        axis="x",
        labelrotation=20,
    )

    # Display values above each bar
    for index, value in enumerate(class_counts.values):
        axis.text(
            index,
            value + 0.5,
            str(value),
            ha="center",
        )

    figure.tight_layout()

    class_distribution_path = (
        plots_directory / "class_distribution.png"
    )

    figure.savefig(
        class_distribution_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)

    # --------------------------------------------------------
    # Plot 2: Classification performance
    # --------------------------------------------------------

    classification_plot_data = classification_results.set_index(
        "Model"
    )[
        [
            "Test Accuracy",
            "Test F1 Macro",
        ]
    ]

    axis = classification_plot_data.plot(
        kind="bar",
        figsize=(11, 6),
    )

    axis.set_title("Classification Model Performance")
    axis.set_xlabel("Classification Model")
    axis.set_ylabel("Score")
    axis.set_ylim(0, 1)
    axis.tick_params(
        axis="x",
        labelrotation=15,
    )

    axis.legend(
        title="Metric",
    )

    classification_figure = axis.get_figure()
    classification_figure.tight_layout()

    classification_path = (
        plots_directory / "classification_performance.png"
    )

    classification_figure.savefig(
        classification_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(classification_figure)

    # --------------------------------------------------------
    # Plot 3: Clustering performance
    # --------------------------------------------------------

    clustering_plot_data = clustering_results.set_index(
        "Algorithm"
    )[
        [
            "ARI",
            "NMI",
        ]
    ]

    axis = clustering_plot_data.plot(
        kind="bar",
        figsize=(10, 6),
    )

    axis.set_title("Clustering Algorithm Performance")
    axis.set_xlabel("Clustering Algorithm")
    axis.set_ylabel("Score")

    minimum_score = clustering_plot_data.min().min()
    lower_limit = min(0, minimum_score - 0.1)

    axis.set_ylim(lower_limit, 1)

    axis.tick_params(
        axis="x",
        labelrotation=15,
    )

    axis.legend(
        title="Metric",
    )

    clustering_figure = axis.get_figure()
    clustering_figure.tight_layout()

    clustering_path = (
        plots_directory / "clustering_performance.png"
    )

    clustering_figure.savefig(
        clustering_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(clustering_figure)

    print("\nPlots saved to:")
    print(plots_directory.resolve())


# ============================================================
# 5. Excel engine detection
# ============================================================

def get_excel_engine():
    """
    Detect an available Excel writing engine.

    Returns:
        The name of the available engine, or None if no engine is found.
    """

    try:
        import openpyxl  # noqa: F401

        return "openpyxl"
    except ImportError:
        pass

    try:
        import xlsxwriter  # noqa: F401

        return "xlsxwriter"
    except ImportError:
        return None


# ============================================================
# 6. Results export
# ============================================================

def export_results(
    df,
    classification_results,
    classification_reports,
    clustering_results,
):
    """
    Export the dataset and experiment results to CSV and Excel files.
    """

    output_directory = Path("results")

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    dataset_csv_path = (
        output_directory
        / f"hw3_dataset_{timestamp}.csv"
    )

    classification_csv_path = (
        output_directory
        / f"hw3_classification_results_{timestamp}.csv"
    )

    report_csv_path = (
        output_directory
        / f"hw3_classification_report_{timestamp}.csv"
    )

    clustering_csv_path = (
        output_directory
        / f"hw3_clustering_results_{timestamp}.csv"
    )

    excel_path = (
        output_directory
        / f"hw3_results_{timestamp}.xlsx"
    )

    # Save the text dataset for Orange Data Mining
    df[
        [
            "text",
            "label",
        ]
    ].to_csv(
        dataset_csv_path,
        index=False,
        encoding="utf-8-sig",
    )

    # Save classification summary results
    classification_results.to_csv(
        classification_csv_path,
        index=False,
        encoding="utf-8-sig",
    )

    # Save detailed classification metrics
    classification_reports.to_csv(
        report_csv_path,
        index=False,
        encoding="utf-8-sig",
    )

    # Save clustering metrics
    clustering_results.to_csv(
        clustering_csv_path,
        index=False,
        encoding="utf-8-sig",
    )

    excel_engine = get_excel_engine()

    if excel_engine is not None:
        with pd.ExcelWriter(
            excel_path,
            engine=excel_engine,
        ) as writer:
            df[
                [
                    "text",
                    "label_id",
                    "label",
                ]
            ].to_excel(
                writer,
                sheet_name="dataset",
                index=False,
            )

            classification_results.to_excel(
                writer,
                sheet_name="classification",
                index=False,
            )

            classification_reports.to_excel(
                writer,
                sheet_name="classification_report",
                index=False,
            )

            clustering_results.to_excel(
                writer,
                sheet_name="clustering",
                index=False,
            )

        print("\nExcel results saved to:")
        print(excel_path.resolve())
    else:
        print("\nThe Excel file could not be created.")
        print("Install openpyxl using:")
        print("python -m pip install openpyxl")

    print("\nOrange dataset saved to:")
    print(dataset_csv_path.resolve())

    print("\nClassification results saved to:")
    print(classification_csv_path.resolve())

    print("\nClassification report saved to:")
    print(report_csv_path.resolve())

    print("\nClustering results saved to:")
    print(clustering_csv_path.resolve())


# ============================================================
# Main program
# ============================================================

def main():
    """
    Run the complete text classification and clustering workflow.
    """

    print("=" * 60)
    print("HOMEWORK 3: TEXT CLASSIFICATION AND CLUSTERING")
    print("=" * 60)

    print("\n1. Collecting the dataset...")

    df, target_names = collect_dataset()

    print(f"Total number of documents: {len(df)}")
    print(f"Class distribution: {Counter(df['label'])}")

    print("\n2. Running classification...")

    classification_results, classification_reports = (
        run_classification(
            df,
            target_names,
        )
    )

    print("\nClassification results:")

    print(
        classification_results.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\n3. Running clustering...")

    clustering_results = run_clustering(df)

    print("\nClustering results:")

    print(
        clustering_results.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\n4. Creating plots...")

    create_plots(
        df=df,
        classification_results=classification_results,
        clustering_results=clustering_results,
    )

    print("\n5. Exporting the results...")

    export_results(
        df=df,
        classification_results=classification_results,
        classification_reports=classification_reports,
        clustering_results=clustering_results,
    )

    print("\nThe program has completed successfully.")


if __name__ == "__main__":
    main()