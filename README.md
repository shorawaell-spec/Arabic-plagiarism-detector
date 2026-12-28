# Arabic Plagiarism Detector

A hybrid Arabic plagiarism detection pipeline that combines **lexical similarity (TF-IDF)** and **semantic similarity (fine-tuned MiniLM)** to detect both verbatim copy-pasting and paraphrasing in Arabic text.

## Overview

Basic word-matching tools catch exact copy-paste but miss reworded sentences. This project adapts the hybrid approach by **Birwadkar (2025)** from English to Arabic by averaging two complementary signals:

$$\text{Hybrid Score} = \frac{\text{Lexical Score (TF-IDF)} + \text{Semantic Score (Fine-tuned MiniLM)}}{2}$$

* **Lexical Similarity (`lexical_similarity`):** Uses `TfidfVectorizer(ngram_range=(1, 2))` with cosine similarity on cleaned Arabic text (stripping tashkeel, tatweel, and unifying alef variants `أ إ آ` → `ا`).
* **Semantic Similarity (`semantic_similarity`):** Uses `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` fine-tuned on Arabic sentence pairs, computing cosine similarity via normalized dot product (`ea @ eb.T`).

## Fine-Tuning Results (`Arabic-stsb`)

Fine-tuned for **4 epochs** (`batch_size=16`, `lr=2e-5`, `fp16=True`) using `CosineSimilarityLoss` on the `Omartificial-Intelligence-Space/Arabic-stsb` training split (5,749 pairs) and evaluated on the 1,379 unseen test pairs:

| Metric | Before Training (Base) | After Training (Fine-Tuned) | Change |
| :--- | :---: | :---: | :---: |
| **Spearman (cosine)** | 0.783 | **0.823** | +0.040 |
| **Pearson (cosine)** | 0.773 | **0.821** | +0.048 |

## Benchmark Evaluation (`Arabic-Paraphrasing-Benchmark`)

Evaluated on the external 1,010-pair **Arabic Paraphrasing Benchmark** (759 paraphrases / 251 non-paraphrases). The first half was used to tune the cutoff threshold, and the second half was held out for reporting:

| Method | Threshold | Accuracy | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Same words only (TF-IDF) | 0.05 | 0.780 | 0.779 | 0.997 | **0.875** |
| Meaning only (before training) | 0.45 | 0.774 | 0.779 | 0.987 | 0.871 |
| Meaning only (after training) | 0.05 | 0.770 | 0.770 | 1.000 | 0.870 |
| Hybrid (before training) | 0.35 | 0.780 | 0.784 | 0.987 | 0.874 |
| **Hybrid (after training)** | **0.30** | **0.780** | **0.781** | **0.992** | **0.874** |
| Dummy Baseline (always paraphrase) | 0.00 | 0.770 | 0.770 | 1.000 | 0.870 |

> **Note on class imbalance:** Because 77% of the test split are paraphrases, the constant dummy baseline already scores `0.770` accuracy and `0.870` F1. High recall across all methods reflects this skew.

## Demo Output

Comparing a 3-sentence Arabic submission (1 verbatim copy, 1 paraphrase, 1 original) against a 3-sentence reference using the `0.30` hybrid threshold correctly flags **2 of 3 sentences (67% similarity)**.

## How to Run

1. Open `Arabic_plagiarism_project.ipynb` in **Google Colab** (recommended with a **T4 GPU**).
2. Run all cells from top to bottom.
3. Modify `REFERENCE` and `SUBMISSION` in Section **9. Demo: check a text** to test your own Arabic paragraphs.

## Credits & References

* **Datasets:**
  * [`Omartificial-Intelligence-Space/Arabic-stsb`](https://huggingface.co/datasets/Omartificial-Intelligence-Space/Arabic-stsb) (Hugging Face)
  * Arabic Paraphrasing Benchmark (`marwah2001/Arabic-Paraphrasing-Benchmark`, GitHub)
* **Base Model:** [`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
* **Code Inspiration:** TF-IDF similarity architecture adapted and simplified from `Darlington-chinokwetu-codes-dev/Plagiarism-Detection-Engine` (Apache-2.0) and the official `sentence-transformers` training documentation.

## Limitations & Future Work

* Use the `Arabic-stsb` **validation** split for checkpoint selection and early stopping during fine-tuning.
* Replace the single 50/50 benchmark split with stratified cross-validation and test on a balanced, document-level academic corpus (e.g., PAN).
* Add quotation/citation filtering and handle additional Arabic normalization cases (`ى`/`ي`, `ة`/`ه`, stemming).

---
*Built by Shora Wael.*
