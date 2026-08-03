# pipeline.py
# Homework 3: Text Classification and Clustering Pipeline

import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib

# Use a non-interactive backend for saving plots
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

# Number of documents selected from each category
DOCUMENTS_PER_CLASS = 500

# Percentage of documents used for testing
TEST_SIZE = 0.25

# Maximum number of TF-IDF features
MAX_TFIDF_FEATURES = 5000

# Number of dimensions after Truncated SVD
SVD_COMPONENTS = 100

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
    Download and prepare a subset of the 20 Newsgroups dataset.

    The function selects the specified number of non-empty documents
    from each category.

    Returns:
        df: DataFrame containing texts and labels.
        target_names: List of category names.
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

    # Select documents separately for every class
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
                f"for class ID {class_id}. "
                f"Requested: {DOCUMENTS_PER_CLASS}."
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
    Train and evaluate three text classification models:

    1. Logistic Regression
    2. Linear Support Vector Classifier
    3. Multinomial Naive Bayes

    TF-IDF is used to transform text into numerical features.

    Returns:
        classification_results: Main metrics for each model.
        classification_reports: Detailed metrics for each class.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label_id"],
        test_size=TEST_SIZE,
        stratify=df["label_id"],
        random_state=RANDOM_STATE,
    )

    print(f"  Training documents: {len(X_train)}")
    print(f"  Testing documents: {len(X_test)}")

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

        # Create an independent TF-IDF pipeline for each classifier
        pipeline = Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        stop_words="english",
                        max_features=MAX_TFIDF_FEATURES,
                        lowercase=True,
                        sublinear_tf=True,
                    ),
                ),
                ("classifier", classifier),
            ]
        )

        # Train the model
        pipeline.fit(X_train, y_train)

        # Predict labels for the test set
        y_pred = pipeline.predict(X_test)

        # Calculate summary metrics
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

        # Generate detailed classification metrics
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

    # Sort models by macro F1 score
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
    Cluster text documents using K-Means and Agglomerative Clustering.

    TF-IDF is used for text vectorization, while Truncated SVD
    reduces the number of dimensions.

    Returns:
        DataFrame containing ARI and NMI clustering metrics.
    """

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=MAX_TFIDF_FEATURES,
        lowercase=True,
        sublinear_tf=True,
    )

    X_tfidf = vectorizer.fit_transform(df["text"])

    true_labels = df["label_id"].to_numpy()
    number_of_clusters = len(np.unique(true_labels))

    # Ensure that the number of SVD components is valid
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

    print(f"  TF-IDF matrix shape: {X_tfidf.shape}")
    print(f"  SVD components: {number_of_components}")

    # Reduce TF-IDF dimensionality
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

def add_bar_labels(axis, decimal_places=3):
    """
    Add numeric labels above bars in a Matplotlib bar chart.
    """

    for container in axis.containers:
        labels = []

        for value in container.datavalues:
            labels.append(f"{value:.{decimal_places}f}")

        axis.bar_label(
            container,
            labels=labels,
            padding=3,
            fontsize=8,
        )


def create_plots(
    df,
    classification_results,
    clustering_results,
):
    """
    Create and save plots for the dataset and experiment results.

    Generated plots:
    1. Class distribution
    2. Classification model performance
    3. Clustering algorithm performance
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

    bars = axis.bar(
        class_counts.index,
        class_counts.values,
    )

    axis.set_title("Document Distribution by Class")
    axis.set_xlabel("Text Category")
    axis.set_ylabel("Number of Documents")
    axis.set_ylim(0, max(class_counts.values) * 1.15)

    axis.tick_params(
        axis="x",
        labelrotation=15,
    )

    axis.bar_label(
        bars,
        labels=[str(value) for value in class_counts.values],
        padding=3,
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
        figsize=(11, 7),
    )

    axis.set_title("Classification Model Performance")
    axis.set_xlabel("Classification Model")
    axis.set_ylabel("Score")
    axis.set_ylim(0, 1.05)

    axis.tick_params(
        axis="x",
        labelrotation=15,
    )

    axis.legend(
        title="Metric",
    )

    add_bar_labels(
        axis,
        decimal_places=3,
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
        figsize=(10, 7),
    )

    axis.set_title("Clustering Algorithm Performance")
    axis.set_xlabel("Clustering Algorithm")
    axis.set_ylabel("Score")

    minimum_score = clustering_plot_data.min().min()
    maximum_score = clustering_plot_data.max().max()

    lower_limit = min(0, minimum_score - 0.05)
    upper_limit = min(1, maximum_score + 0.15)

    axis.set_ylim(
        lower_limit,
        upper_limit,
    )

    axis.tick_params(
        axis="x",
        labelrotation=15,
    )

    axis.legend(
        title="Metric",
    )

    add_bar_labels(
        axis,
        decimal_places=3,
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
# 5. Excel-safe text preparation
# ============================================================

# Excel does not allow some control characters in worksheet cells
ILLEGAL_EXCEL_CHARACTERS = re.compile(
    r"[\x00-\x08\x0B\x0C\x0E-\x1F]"
)

# Maximum number of characters allowed in one Excel cell
EXCEL_CELL_CHARACTER_LIMIT = 32767


def clean_excel_value(value):
    """
    Remove characters that are not allowed in Excel cells.

    Long strings are also truncated to the maximum Excel cell length.
    """

    if not isinstance(value, str):
        return value

    cleaned_value = ILLEGAL_EXCEL_CHARACTERS.sub(
        "",
        value,
    )

    return cleaned_value[:EXCEL_CELL_CHARACTER_LIMIT]


def prepare_dataframe_for_excel(dataframe):
    """
    Create an Excel-safe copy of a DataFrame.
    """

    cleaned_dataframe = dataframe.copy()

    text_columns = cleaned_dataframe.select_dtypes(
        include=["object", "string"],
    ).columns

    for column in text_columns:
        cleaned_dataframe[column] = cleaned_dataframe[column].map(
            clean_excel_value
        )

    return cleaned_dataframe


# ============================================================
# 6. Excel engine detection
# ============================================================

def get_excel_engine():
    """
    Detect an available Excel writing engine.

    Returns:
        Name of the available engine or None.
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
# 7. Results export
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

    # Save the original text dataset for Orange Data Mining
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
        # Create Excel-safe copies of all tables
        excel_dataset = prepare_dataframe_for_excel(
            df[
                [
                    "text",
                    "label_id",
                    "label",
                ]
            ]
        )

        excel_classification_results = prepare_dataframe_for_excel(
            classification_results
        )

        excel_classification_reports = prepare_dataframe_for_excel(
            classification_reports
        )

        excel_clustering_results = prepare_dataframe_for_excel(
            clustering_results
        )

        with pd.ExcelWriter(
            excel_path,
            engine=excel_engine,
        ) as writer:
            excel_dataset.to_excel(
                writer,
                sheet_name="dataset",
                index=False,
            )

            excel_classification_results.to_excel(
                writer,
                sheet_name="classification",
                index=False,
            )

            excel_classification_reports.to_excel(
                writer,
                sheet_name="classification_report",
                index=False,
            )

            excel_clustering_results.to_excel(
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
    Run the complete text classification and clustering pipeline.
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