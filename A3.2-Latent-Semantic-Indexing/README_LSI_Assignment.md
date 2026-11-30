# LSI and Cross-Lingual Topic Modelling Assignment

This package contains the two required scripts:

- `lsi_ab.py`: deterministic Parts A and B.
- `lsi_c.py`: cross-lingual Part C.

## Environment

Use the environment supplied with the assignment. The scripts use only the allowed
packages: Python standard library, NumPy, SciPy, scikit-learn, and the Indic NLP
Library (`indic-nlp-library`). No pretrained embeddings, transformer models, LLMs,
external translation services, or network calls are used.

Install the tokenization package if it is not already installed:

```bash
pip install indic-nlp-library
```

## Part A and Part B

```bash
python lsi_ab.py \
  --data_path /path/to/train.jsonl \
  --stopwords_path /path/to/stopwords.txt \
  --output_folder_path ./output_ab
```

The script follows the handout literally:

1. Forms each document as `title.strip() + " " + text.strip()` and replaces LF/CR
   characters with spaces.
2. Uses `indic_tokenize.trivial_tokenize` with `lang="en"` or `lang="hi"`.
3. Lowercases and strips each token; retains it only when its length is at least
   three, it is not in the supplied stopword set, and it contains an alphabetic
   character.
4. Sorts the global vocabulary lexicographically.
5. Builds the sparse `|V| x N` count matrix, applies
   `idf_i = ln((1+N)/(1+df_i)) + 1`, and normalizes every document column to unit
   L2 norm.
6. Runs `TruncatedSVD(n_components=20, random_state=42)`. Since
   `fit_transform(M)` returns `U Sigma`, the script divides each column by its
   corresponding singular value to obtain `U`.
7. Uses stable descending absolute-value sorting for both Part B CSV files.

Files written to `output_ab`:

- `U.npy`: shape `(|V|, 20)`, float64.
- `D.npy`: shape `(20,)`, float64.
- `Vt.npy`: shape `(20, N)`, float64.
- `top_words_B.csv`: 20 rows, 20 words per row, no header.
- `doc_topics_B.csv`: N rows, `id` plus five component indices, no header.

## Part C method

Run:

```bash
python lsi_c.py \
  --train_path /path/to/train.jsonl \
  --data_path /path/to/test.jsonl \
  --stopwords_path /path/to/stopwords.txt \
  --output_folder_path ./output_c
```

The model is trained only on `train_path`; `data_path` is transformed using the
fitted vectorizer and NMF model. This is important because the grading test split
must remain unseen during fitting.

### Cross-lingual representation

A bilingual pivot lexicon maps selected English and Hindi terms to the same
canonical concept. For example, English `election` and Hindi `चुनाव` become the
same feature. The lexicon is grouped into ten interpretable news domains:
politics, business, sports, entertainment, health, technology, education, crime,
world affairs, and environment.

The document representation has three feature types:

- **Shared pivot features** (`p_*`): bilingual lexical concepts. These are the
  main cross-language bridge.
- **Anchor features** (`a_*`): one of ten domain indicators, weighted more
  strongly to help align latent components with semantic domains.
- **Residual features** (`e_*`, `h_*`): frequent language-specific words selected
  from the training split. They add local context but are down-weighted so that
  the factorization is less likely to split purely by language.

A single ten-component non-negative matrix factorization (NMF) is fitted jointly
on English and Hindi training documents. The components are matched one-to-one
to the ten anchor domains with the Hungarian assignment algorithm. Test documents
are projected through the frozen TF-IDF and NMF models. The three largest aligned
NMF activations are emitted in decreasing order.

The approach is intentionally interpretable and reproducible. Its limitation is
that coverage depends on the bilingual pivot lexicon. The report should discuss
this limitation and document any lexicon extensions or alternative models you
actually test.

Files written to `output_c`:

- `topics_C.csv`: 10 rows x 20 comma-separated terms, no header.
- `doc_topics_C.csv`: one row per article in `data_path`, containing `id` and the
  top three aligned topic indices, no header.

## Validation before submission

After running on the supplied dataset, check:

```bash
python - <<'PY'
import csv
import numpy as np
from pathlib import Path

out = Path('./output_ab')
U = np.load(out / 'U.npy')
D = np.load(out / 'D.npy')
Vt = np.load(out / 'Vt.npy')
print('A shapes:', U.shape, D.shape, Vt.shape)
with (out / 'top_words_B.csv').open(encoding='utf-8') as f:
    rows = list(csv.reader(f))
print('B top words:', len(rows), 'rows;', sorted(set(map(len, rows))))
with (out / 'doc_topics_B.csv').open(encoding='utf-8') as f:
    rows = list(csv.reader(f))
print('B document rows:', len(rows), 'columns:', sorted(set(map(len, rows))))

out = Path('./output_c')
with (out / 'topics_C.csv').open(encoding='utf-8') as f:
    topics = list(csv.reader(f))
with (out / 'doc_topics_C.csv').open(encoding='utf-8') as f:
    docs = list(csv.reader(f))
print('C topics:', len(topics), 'columns:', sorted(set(map(len, topics))))
print('C document rows:', len(docs), 'columns:', sorted(set(map(len, docs))))
PY
```

For the Part C report, include actual dataset-dependent results, not guessed
numbers. Useful unsupervised evaluation measures include topic coherence (e.g.
UMass coherence), topic diversity (unique top words divided by 200), and per-topic
English/Hindi assignment balance. Also inspect representative English and Hindi
documents from each topic. If the dataset contains no gold topic labels, explain
that these are intrinsic/qualitative evaluations rather than supervised accuracy.
