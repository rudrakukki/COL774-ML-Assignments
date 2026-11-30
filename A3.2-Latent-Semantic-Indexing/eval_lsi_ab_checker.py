#!/usr/bin/env python3
"""
Evaluator for Part 1.1: Bernoulli Naive Bayes (Safe vs Unsafe Prompt Classification)
COL774 Machine Learning - Assignment 3

Usage:
    python eval_nb1_1.py --script <path_to_nb1_1.py> --train <path_to_train.jsonl> --test <path_to_valid_or_test.jsonl>
"""

import argparse
import ast
import difflib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter

PART_NAME = "lsi_ab"
PART_TITLE = "Part A and B"
# TARGET_FIELD = "prompt_label"
# VALID_LABELS = {"safe", "unsafe"}

NO_DOCUMENTS = 100000
DEFAULT_TIMEOUT = 600
_V_ = 394515
ALLOWED_EXTERNAL_MODULES = {"numpy", "indicnlp", "pandas", "sklearn", "scipy", "nltk"}
# sklearn's decomposition.TruncatedSVD and scipy.sparse are allowed other functions and modules of sklearn and scipy are forbidden

# Explicitly prohibited ML/DL/Data libraries
PROHIBITED_MODULES = {
    # "sklearn": "scikit-learn is strictly prohibited.",
    # "scipy": "scipy is strictly prohibited. Implement from scratch using numpy.",
    "torch": "PyTorch is strictly prohibited.",
    "torchvision": "torchvision is strictly prohibited.",
    "torchaudio": "torchaudio is strictly prohibited.",
    "tensorflow": "TensorFlow is strictly prohibited.",
    "keras": "Keras is strictly prohibited.",
    "jax": "JAX is strictly prohibited.",
    "transformers": "HuggingFace transformers is strictly prohibited.",
    # "nltk": "nltk is strictly prohibited (use indic-nlp-library as specified).",
    "spacy": "spaCy is strictly prohibited.",
    "gensim": "gensim is strictly prohibited.",
    # "pandas": "pandas is not in the allowed libraries list (use standard library json).",
    "polars": "polars is strictly prohibited.",
    "xgboost": "xgboost is strictly prohibited.",
    "lightgbm": "lightgbm is strictly prohibited.",
    "catboost": "catboost is strictly prohibited.",
}

# print(PROHIBITED_MODULES)

def fail(msg: str) -> None:
    print(f"\n[FAIL] {msg}")
    print("\n" + "=" * 70)
    print(f"FINAL RESULT ({PART_NAME}): FAIL")
    print("=" * 70)
    sys.exit(1)


def info(msg: str) -> None:
    print(f"[INFO] {msg}")


def ok(msg: str) -> None:
    print(f"[PASS] {msg}")


def check_allowed_libraries(script_path: str) -> None:
    """Verify via AST that the script only imports allowed libraries."""
    info(f"Checking imported libraries in {script_path}...")
    try:
        with open(script_path, "r", encoding="utf-8") as f:
            source = f.read()
        tree = ast.parse(source, filename=script_path)
    except SyntaxError as e:
        fail(f"SyntaxError in {script_path} at line {e.lineno}: {e.msg}")
    except Exception as e:
        fail(f"Could not read or parse {script_path}: {e}")

    bool_indicator = uses_forbidden_sklearn_scipy(tree)

    if bool_indicator:
        fail("Disallowed library imports detected from sklearn and scipy detected")
    else:
        print("No Disallowed library imports detected from sklearn and scipy detected")

    stdlib_modules = getattr(sys, "stdlib_module_names", set())
    script_dir = os.path.dirname(os.path.abspath(script_path))

    imported_roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                imported_roots.add(node.module.split(".")[0])

    disallowed = []
    for mod in sorted(imported_roots):
        if mod in PROHIBITED_MODULES:
            disallowed.append(f"'{mod}' ({PROHIBITED_MODULES[mod]})")
        elif (
            mod not in ALLOWED_EXTERNAL_MODULES
            and mod not in stdlib_modules
            and not mod.startswith("_")
        ):
            # Check if it's a local helper file in the same directory
            local_py = os.path.join(script_dir, f"{mod}.py")
            if os.path.isfile(local_py):
                disallowed.append(
                    f"'{mod}' (Local module import '{mod}.py' detected. Your script must be standalone or only import allowed libraries: numpy, indic-nlp-library, and Python stdlib.)"
                )
            else:
                disallowed.append(
                    f"'{mod}' (Not in allowed libraries: numpy, indic-nlp-library, and Python standard library.)"
                )

    if disallowed:
        fail("Disallowed library imports detected:\n  - " + "\n  - ".join(disallowed))

    ok(f"Library check passed. Imported modules: {sorted(imported_roots)}")


# def uses_forbidden_sklearn_scipy(tree):

#     def is_forbidden_path(path):
#         if path == 'sklearn' or path.startswith('sklearn.'):
#             if path != 'sklearn.decomposition.TruncatedSVD':
#                 return True
#         if path == 'scipy' or path.startswith('scipy.'):
#             if not (path == 'scipy.sparse' or path.startswith('scipy.sparse.')):
#                 return True
#         return False

#     # Known forbidden keywords that act as a fallback if imports are hidden/missing
#     forbidden_indicators = {
#         'feature_extraction', 'CountVectorizer', 'TfidfVectorizer', 
#         'HashingVectorizer', 'TfidfTransformer'
#     }

#     for node in ast.walk(tree):
#         # 1. Catch Imports (Handles full module loading and aliasing)
#         if isinstance(node, ast.Import):
#             for alias in node.names:
#                 if is_forbidden_path(alias.name):
#                     return True
                    
#         elif isinstance(node, ast.ImportFrom):
#             module = node.module or ""
#             for alias in node.names:
#                 full_path = f"{module}.{alias.name}" if module else alias.name
#                 if is_forbidden_path(full_path):
#                     return True
                    
#         # Catch dynamic imports: __import__('sklearn')
#         elif isinstance(node, ast.Call):
#             if isinstance(node.func, ast.Name) and node.func.id == '__import__':
#                 if node.args and isinstance(node.args[0], ast.Constant):
#                     if is_forbidden_path(node.args[0].value):
#                         return True
#             elif isinstance(node.func, ast.Attribute) and node.func.attr == 'import_module':
#                 if node.args and isinstance(node.args[0], ast.Constant):
#                     if is_forbidden_path(node.args[0].value):
#                         return True

#         # 2. Catch Attributes (Catches sk.feature_extraction.text.CountVectorizer)
#         elif isinstance(node, ast.Attribute):
#             if node.attr in forbidden_indicators:
#                 return True
#             # Ban explicit library names used as attributes (e.g. module.sklearn)
#             if node.attr in ('sklearn', 'scipy'):
#                 return True

#         # 3. Catch Names (Catches CountVectorizer() called directly)
#         elif isinstance(node, ast.Name):
#             if node.id in forbidden_indicators:
#                 return True
#             # Ban explicit base library names used as variables (e.g. sklearn.svm)
#             if node.id in ('sklearn', 'scipy'):
#                 return True

#     return False




def uses_forbidden_sklearn_scipy(tree):
    aliases = {}
    def is_forbidden_full_path(path):
        if path == 'sklearn' or path.startswith('sklearn.'):
            if path in ('sklearn', 'sklearn.decomposition', 'sklearn.decomposition.TruncatedSVD'):
                return False
            if path.startswith('sklearn.decomposition.TruncatedSVD.'):
                return False
            return True
        if path == 'scipy' or path.startswith('scipy.'):
            if path == 'scipy' or path == 'scipy.sparse' or path.startswith('scipy.sparse.'):
                return False
            return True
        return False
    def get_full_name(node):
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Attribute):
            base = get_full_name(node.value)
            if base:
                return f"{base}.{node.attr}"
        return None

    forbidden_indicators = {
        'feature_extraction', 'CountVectorizer', 'TfidfVectorizer', 
        'HashingVectorizer', 'TfidfTransformer'
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local_name = alias.asname or alias.name
                aliases[local_name] = alias.name
                
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                full_path = f"{module}.{alias.name}" if module else alias.name
                local_name = alias.asname or alias.name
                aliases[local_name] = full_path
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if is_forbidden_full_path(alias.name):
                    return True
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                full_path = f"{module}.{alias.name}" if module else alias.name
                if is_forbidden_full_path(full_path):
                    return True

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == '__import__':
                if node.args and isinstance(node.args[0], ast.Constant):
                    if is_forbidden_full_path(node.args[0].value):
                        return True
            elif isinstance(node.func, ast.Attribute) and node.func.attr == 'import_module':
                if node.args and isinstance(node.args[0], ast.Constant):
                    if is_forbidden_full_path(node.args[0].value):
                        return True
        elif isinstance(node, (ast.Attribute, ast.Name)):
            full_name = get_full_name(node)
            if full_name:
                parts = full_name.split('.')
                if any(part in forbidden_indicators for part in parts):
                    return True
                root = parts[0]
                if root in aliases:
                    true_path = aliases[root] + (full_name[len(root):] if len(full_name) > len(root) else "")
                else:
                    true_path = full_name
                if is_forbidden_full_path(true_path):
                    return True
    return False







import pandas as pd
import numpy as np


def verify_and_evaluate(
    pred_path: str) -> float:
    """Verify output format and compute accuracy against test_path."""

    # act_doc_topics_B = pd.read_csv(os.path.join(actual_path, "doc_topics_B.csv"))
    # act_top_words_B = pd.read_csv(os.path.join(actual_path, "top_words_B.csv"))
    # act_U = np.load(os.path.join(actual_path, "U.npy"))
    # act_Vt = np.load(os.path.join(actual_path, "Vt.npy"))
    # act_D = np.load(os.path.join(actual_path, "D.npy"))


    if not os.path.isfile(os.path.join(pred_path, "doc_topics_B.csv")):
        fail("No doc_topics_B.csv file located")
    pred_doc_topics_B = pd.read_csv(os.path.join(pred_path, "doc_topics_B.csv"), header=None)
    if pred_doc_topics_B.shape != (NO_DOCUMENTS, 6):
        fail(f"doc_topics_B.csv dataframe shape is incorrect, got {pred_doc_topics_B.shape} expected (NO_DOCUMENTS, 6)")


    if not os.path.isfile(os.path.join(pred_path, "top_words_B.csv")):
        fail("No top_words_B.csv")
    pred_top_words_B = pd.read_csv(os.path.join(pred_path, "top_words_B.csv"), header=None)
    if pred_top_words_B.shape != (20,20):
        fail(f"top_words_B.csv dataframe shape is incorrect, got {pred_top_words_B.shape} expected (20,20)")



    if not os.path.isfile(os.path.join(pred_path, "U.npy")):
        fail("No U.npy")
    pred_U = np.load(os.path.join(pred_path, "U.npy"))
    if (_V_, 20) != pred_U.shape:
        fail(f"U shape is incorrect, got {pred_U.shape} expected ({_V_}, 20)")
    if pred_U.dtype != np.float64:
        fail(f"U need to be np.float64 but got {pred_U.dtype}")
    

    if not os.path.isfile(os.path.join(pred_path, "Vt.npy")):
        fail("No Vt.npy")
    pred = np.load(os.path.join(pred_path, "Vt.npy"))
    if (20, NO_DOCUMENTS) != pred.shape:
        fail(f"Vt shape is incorrect, got {pred.shape} expected (20, {NO_DOCUMENTS})")
    if pred.dtype != np.float64:
        fail(f"Vt need to be np.float64 but got {pred.dtype}")


    if not os.path.isfile(os.path.join(pred_path, "D.npy")):
        fail("No D.npy")
    pred = np.load(os.path.join(pred_path, "D.npy"))
    if (20,) != pred.shape:
        fail(f"D shape is incorrect, got {pred.shape} expected (20,)")
    if pred.dtype != np.float64:
        fail(f"D need to be np.float64 but got {pred.dtype}")

    return "The Output looks okay"

    



def main() -> None:
    parser = argparse.ArgumentParser(description=f"Evaluator for {PART_TITLE}")
    parser.add_argument(
        "--script",
        type=str,
        default="lsi_ab.py",
        help="Path to student script (default: lsi_ab.py)",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to train.jsonl",
    )
    parser.add_argument(
        "--stopwords_path",
        type=str,
        required=True,
        help="path to stopwords.txt",
    )
    
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help=f"Execution timeout in seconds (default: {DEFAULT_TIMEOUT}s)",
    )
    parser.add_argument(
        "--keep-tmp",
        action="store_true",
        help="Keep the temporary output directory after evaluation",
    )

    

    # Support positional script path as convenience if someone runs: python eval_nb1_1.py path/to/nb1_1.py --train ...
    args, unknown = parser.parse_known_args()
    if unknown:
        if (
            len(unknown) == 1
            and not unknown[0].startswith("-")
            and args.script == "nb1_1.py"
        ):
            args.script = unknown[0]
        else:
            fail(f"Unrecognized arguments: {unknown}")

    print("=" * 70)
    print(f"Evaluating {PART_TITLE}")
    print("=" * 70)
    # print(args.student_id)

    # int("kp")


    # 1. Verify arguments & file paths
    script_path = os.path.abspath(args.script)
    train_path = os.path.abspath(args.data_path)
    stopword_path = os.path.abspath(args.stopwords_path)

    if not os.path.isfile(script_path):
        fail(f"Student script not found at: {script_path}")
    if not os.path.isfile(train_path):
        fail(f"Training file not found at: {train_path}")
    if not os.path.isfile(stopword_path):
        fail(f"stopwords file file not found at: {stopword_path}")

    ok("Input paths verified.")

    # 2. Verify allowed libraries
    check_allowed_libraries(script_path)
    # int("lp")
    # 3. Create output folder in /tmp for this part
    out_dir = tempfile.mkdtemp(prefix=f"col774_{PART_NAME}")

    # out_file = os.path.join(tmp_dir, f"{PART_NAME}.txt")
    
    info(f"Created output directory: {out_dir}")

    try:
            # 4. Run the provided student script
        cmd = [
            sys.executable,
            script_path,
            "--data_path",
            train_path,
            "--stopwords_path",
            stopword_path,
            "--output_folder_path",
            out_dir,
        ]
        info(f"Running command: {' '.join(cmd)}")
        t0 = time.time()
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=args.timeout,
            )
        except subprocess.TimeoutExpired:
            fail(
                f"Script execution timed out after {args.timeout} seconds! "
                "Optimize your implementation (use vectorized NumPy operations and avoid dense O(m*|V|) matrices)."
            )
        elapsed = time.time() - t0

        if proc.returncode != 0:
            fail(
                f"Script exited with non-zero return code ({proc.returncode}) after {elapsed:.2f}s.\n"
                f"--- STDOUT ---\n{proc.stdout.strip()}\n"
                f"--- STDERR ---\n{proc.stderr.strip()}"
            )

        ok(f"Script finished successfully in {elapsed:.2f}s.")

        # 5 & 6. Compare output with expected labels and check accuracy
        score = verify_and_evaluate(out_dir)
        # int("lp")

        print("\n" + "=" * 70)
        print(f"FINAL RESULT ({PART_NAME}): {score}")
        print("=" * 70)

    finally:
        if args.keep_tmp:
            info(f"Temporary output preserved at: {out_dir}")
        else:
            import shutil

            shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
