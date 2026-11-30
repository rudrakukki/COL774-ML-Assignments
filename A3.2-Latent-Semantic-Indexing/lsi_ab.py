#!/usr/bin/env python3
"""Build the deterministic LSI representation and Part B CSV files."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags
from sklearn.decomposition import TruncatedSVD

try:
    from indicnlp.tokenize import indic_tokenize
except ImportError as exc:
    raise ImportError(
        "The Indic NLP tokenizer is required. Install it with "
        "`pip install indic-nlp-library`."
    ) from exc


N_COMPONENTS = 20
LANGUAGE_CODES = {"English": "en", "Hindi": "hi"}
OUTPUT_FILES = (
    "U.npy",
    "D.npy",
    "Vt.npy",
    "top_words_B.csv",
    "doc_topics_B.csv",
)


def load_stopwords(path: Path) -> set[str]:
    """Read the UTF-8 stopword file and return its non-empty entries."""
    with path.open("r", encoding="utf-8") as stopword_file:
        return {
            line.strip().lower()
            for line in stopword_file
            if line.strip()
        }


def load_article(line: str, line_number: int, source: Path) -> dict[str, str]:
    """Parse one JSONL record and check the fields used by the assignment."""
    try:
        article = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in {source} at line {line_number}: {exc}"
        ) from exc

    required_fields = ("id", "language", "title", "text")
    missing_fields = [
        field for field in required_fields
        if field not in article or article[field] is None
    ]
    if missing_fields:
        raise ValueError(
            f"Missing required field(s) {missing_fields} in "
            f"{source} at line {line_number}"
        )

    if not all(isinstance(article[field], str) for field in required_fields):
        raise ValueError(
            f"Fields id, language, title and text must be strings in "
            f"{source} at line {line_number}"
        )

    return article


def make_doc_text(article: dict[str, str]) -> str:
    """Join the stripped headline and body using the assignment's rule."""
    title = article["title"].strip()
    body = article["text"].strip()
    return (title + " " + body).replace("\n", " ").replace("\r", " ")


def tokenize_article(article: dict[str, str], stopwords: set[str]) -> list[str]:
    """Tokenize an article and apply the common filtering steps."""
    language = article["language"].strip()
    lang_code = LANGUAGE_CODES.get(language)
    if lang_code is None:
        raise ValueError(
            f"Unsupported language {article['language']!r} for article "
            f"{article['id']!r}; expected 'English' or 'Hindi'."
        )

    tokens = indic_tokenize.trivial_tokenize(
        make_doc_text(article), lang=lang_code
    )
    kept_tokens = []
    for item in tokens:
        token = item.lower().strip()
        has_letter = any(character.isalpha() for character in token)
        if len(token) >= 3 and token not in stopwords and has_letter:
            kept_tokens.append(token)

    return kept_tokens


def iter_articles(path: Path):
    """Yield (line number, article) pairs in the original file order."""
    with path.open("r", encoding="utf-8") as data_file:
        for line_number, line in enumerate(data_file, start=1):
            if not line.strip():
                raise ValueError(f"Blank line found in {path} at line {line_number}")
            yield line_number, load_article(line, line_number, path)


def build_vocabulary(
    train_path: Path, stopwords: set[str]
) -> tuple[list[str], int]:
    """Collect all retained terms and sort them for deterministic row indices."""
    vocabulary_set = set()
    document_count = 0

    for _, article in iter_articles(train_path):
        document_count += 1
        vocabulary_set.update(tokenize_article(article, stopwords))

    vocabulary = sorted(vocabulary_set)
    if document_count < N_COMPONENTS or len(vocabulary) < N_COMPONENTS:
        raise ValueError(
            f"TruncatedSVD with {N_COMPONENTS} components needs at least "
            f"{N_COMPONENTS} documents and vocabulary terms; found "
            f"N={document_count}, |V|={len(vocabulary)}."
        )

    return vocabulary, document_count


def build_count_matrix(
    train_path: Path,
    stopwords: set[str],
    vocabulary: list[str],
    document_count: int,
) -> tuple[csr_matrix, list[str]]:
    """Build a vocabulary-by-document sparse term-count matrix."""
    word_to_row = {word: row for row, word in enumerate(vocabulary)}
    rows = []
    columns = []
    values = []
    article_ids = []

    for column, (_, article) in enumerate(iter_articles(train_path)):
        if column >= document_count:
            raise RuntimeError(
                "The input file changed between the vocabulary and matrix passes."
            )

        article_ids.append(article["id"])
        term_counts = Counter(tokenize_article(article, stopwords))
        for word, count in term_counts.items():
            rows.append(word_to_row[word])
            columns.append(column)
            values.append(float(count))

    if len(article_ids) != document_count:
        raise RuntimeError(
            "The input file changed between the vocabulary and matrix passes."
        )

    matrix = csr_matrix(
        (
            np.asarray(values, dtype=np.float64),
            (
                np.asarray(rows, dtype=np.int32),
                np.asarray(columns, dtype=np.int32),
            ),
        ),
        shape=(len(vocabulary), document_count),
        dtype=np.float64,
    )
    return matrix, article_ids


def write_csv(path: Path, rows: list[list[object]]) -> None:
    """Write rows without adding an index or a header."""
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file, lineterminator="\n")
        writer.writerows(rows)


def run(data_path: Path, stopwords_path: Path, output_folder_path: Path) -> None:
    output_folder_path.mkdir(parents=True, exist_ok=True)
    stopwords = load_stopwords(stopwords_path)

    print("Building the sorted vocabulary...", flush=True)
    vocabulary, document_count = build_vocabulary(data_path, stopwords)

    print(
        f"Building the sparse count matrix ({len(vocabulary):,} terms, "
        f"{document_count:,} documents)...",
        flush=True,
    )
    count_matrix, article_ids = build_count_matrix(
        data_path, stopwords, vocabulary, document_count
    )

    print("Applying smoothed IDF and document-wise L2 normalization...", flush=True)
    document_frequency = np.asarray(
        count_matrix.getnnz(axis=1), dtype=np.float64
    ).ravel()
    idf = np.log(
        (1.0 + document_count) / (1.0 + document_frequency)
    ) + 1.0

    tfidf_matrix = diags(idf, offsets=0, format="csr") @ count_matrix
    column_norms = np.sqrt(
        np.asarray(
            tfidf_matrix.multiply(tfidf_matrix).sum(axis=0),
            dtype=np.float64,
        ).ravel()
    )
    inverse_norms = np.zeros_like(column_norms, dtype=np.float64)
    nonzero_columns = column_norms > 0.0
    inverse_norms[nonzero_columns] = 1.0 / column_norms[nonzero_columns]
    tfidf_matrix = tfidf_matrix @ diags(
        inverse_norms, offsets=0, format="csc"
    )
    tfidf_matrix = tfidf_matrix.tocsr().astype(np.float64, copy=False)

    print(
        f"Running TruncatedSVD with {N_COMPONENTS} components...",
        flush=True,
    )
    svd = TruncatedSVD(n_components=N_COMPONENTS, random_state=42)

    # The input matrix is vocabulary-by-document, so U has one row per term
    # and Vt has one column per document.
    left_vectors_times_sigma = svd.fit_transform(tfidf_matrix)
    singular_values = np.asarray(svd.singular_values_, dtype=np.float64)
    right_vectors_transpose = np.asarray(svd.components_, dtype=np.float64)

    left_vectors = np.zeros_like(left_vectors_times_sigma, dtype=np.float64)
    nonzero_singular_values = singular_values > 0.0
    left_vectors[:, nonzero_singular_values] = (
        left_vectors_times_sigma[:, nonzero_singular_values]
        / singular_values[nonzero_singular_values]
    )

    np.save(output_folder_path / "U.npy", left_vectors)
    np.save(output_folder_path / "D.npy", singular_values)
    np.save(output_folder_path / "Vt.npy", right_vectors_transpose)

    print("Selecting the 20 highest-magnitude terms in each component...", flush=True)
    top_words_rows = []
    for component in range(N_COMPONENTS):
        term_indices = np.argsort(
            -np.abs(left_vectors[:, component]), kind="stable"
        )[:20]
        top_words_rows.append([vocabulary[index] for index in term_indices])
    write_csv(output_folder_path / "top_words_B.csv", top_words_rows)

    print("Selecting the 5 highest-magnitude components per document...", flush=True)
    top_components = np.argsort(
        -np.abs(right_vectors_transpose), axis=0, kind="stable"
    )[:5, :]
    document_topic_rows = [
        [article_ids[column], *[int(value) for value in top_components[:, column]]]
        for column in range(document_count)
    ]
    write_csv(output_folder_path / "doc_topics_B.csv", document_topic_rows)

    print("Parts A and B are complete. Files written:", flush=True)
    for filename in OUTPUT_FILES:
        print(f"  {output_folder_path / filename}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the deterministic LSI outputs for Parts A and B."
    )
    parser.add_argument(
        "--data_path", required=True, type=Path, help="Path to train.jsonl"
    )
    parser.add_argument(
        "--stopwords_path", required=True, type=Path, help="Path to stopwords.txt"
    )
    parser.add_argument(
        "--output_folder_path", required=True, type=Path, help="Directory for output files"
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        arguments = parse_args()
        run(
            arguments.data_path,
            arguments.stopwords_path,
            arguments.output_folder_path,
        )
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise
