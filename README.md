
# Detecting Shortcuts in Natural Language via Semantic Neighborhood Drift

This repository contains the implementation and experiments accompanying our paper *Detecting Shortcuts in Natural Language via Semantic Neighborhood Drift* (Leo Steiner, Gemma Roig, Sari Sadiya).

---

## 1. Abstract

Shortcut learning occurs when models rely on spurious correlations rather than task-relevant features. Identifying such shortcuts in natural language is particularly challenging, as they may involve complex multi-world lexical patterns. We propose a pipeline combining gradient-based saliency, frequent pattern mining, and representation-space analysis to identify single- and multi-token shortcuts. We evaluate BERT and GPT-2 on IMDB and BeerAdvocate, and recover previously documented shortcuts, including multi-token expressions. A Matched-anchor analysis further reveals pronounced post fine-tuning neighborhood reorganization of shortcut-associated expressions. These findings demonstrate representational neighborhood shifts and can be used as a signal for identifying lexical shortcuts in language models.

---

## 2. Methodology

Our approach combines three complementary methods for identifying lexical shortcuts in language models:

- **Gradient-Based Saliency:** Identification of influential tokens using Grad-L2 saliency and aggregated input salience.
- **Frequent Pattern Mining:** Identification of recurring salient token combinations using FP-Growth.
- **Representation-Space Analysis:** Investigation of semantic neighborhood changes between pre-trained and fine-tuned models using matched-anchor analysis.

<p align="center">
  <img src="figures/imdb_beer_euclidean_v2.png" width="95%">
  <br>
  <em>Figure 1: Mean absolute Euclidean neighborhood-distance shifts of shortcut-associated and other mined patterns across transformer layers for IMDB and BeerAdvocate.</em>
</p>

---

## 3. Prerequisites

Create a virtual environment and install the required dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3.1 Datasets

We focus on two datasets representing naturally occurring and artificially introduced shortcut correlations:

- **IMDB:** Binary sentiment classification of movie reviews, containing naturally occurring numerical rating shortcuts.
- **BeerAdvocate (Concept Correlation):** Palate rating classification with artificially introduced correlations between aroma sentiment and palate ratings.

### 3.2 Models

We investigate two transformer architectures of comparable size:

- **BERT Base:** Bidirectional encoder architecture.
- **GPT-2 Small:** Decoder-only architecture with causal self-attention.

Both architectures are fine-tuned on the respective classification tasks. Their corresponding pre-trained models serve as reference models for representation-space analysis.

---

## 4. Experiments

### 4.1 Embedding-Layer Analysis

An exploratory investigation of BERT's embedding layer before and after fine-tuning on IMDB. We examine token-level embedding shifts and their relationship with input saliency.

<p align="center">
  <img src="figures/embedding_shift_v2.png" width="65%">
  <br>
  <em>Figure 2: Task-specific embedding shifts of numerical and lexical tokens during fine-tuning on IMDB.</em>
</p>


Notebook:
- [`1_tokendirft_saliency_in_embedding_layer.ipynb`](1_tokendirft_saliency_in_embedding_layer.ipynb)

### 4.2 IMDB

We investigate naturally occurring numerical rating shortcuts in movie reviews. Saliency-based pattern mining identifies single- and multi-token shortcut candidates, while matched-anchor analysis quantifies their neighborhood changes across transformer layers.

Notebooks:
- [`21_imdb_fpgrowth_bert.ipynb`](21_imdb_fpgrowth_bert.ipynb): BERT
- [`22_imdb_fpgrowth_gpt2.ipynb`](22_imdb_fpgrowth_gpt2.ipynb): GPT-2

### 4.3 BeerAdvocate — Concept Correlation

We evaluate the proposed pipeline in a controlled setting with artificially introduced shortcut correlations. Aroma-associated lexical patterns are investigated as potential shortcuts for palate rating classification.

Notebooks:
- [`31_beer_correlation_fpgrowth_bert.ipynb`](31_beer_correlation_fpgrowth_bert.ipynb): BERT
- [`32_beer_correlation_fpgrowth_gpt_2.ipynb`](32_beer_correlation_fpgrowth_gpt_2.ipynb): GPT-2

---

## 5. Additional Experiments

The repository includes supplementary experiments extending the analysis to alternative pattern mining methods, shortcut types, and classification datasets.

### 5.1 Sequential Pattern Mining

Exploration of PrefixSpan as an alternative to FP-Growth, preserving the sequential order of salient tokens in IMDB reviews.

- [`23_imdb_prefixspan_bert.ipynb`](23_imdb_prefixspan_bert.ipynb)

### 5.2 BeerAdvocate — Occurrence Shortcuts

Investigation of occurrence-based shortcuts as an alternative to concept-based shortcut correlations.

- [`4_beer_occurence_fpgrowth_bert.ipynb`](4_beer_occurence_fpgrowth_bert.ipynb)

### 5.3 Amazon Polarity

Application of the saliency-based shortcut identification pipeline to sentiment classification of Amazon product reviews.

- [`51_amazon_polarity_fpgrwoth_bert.ipynb`](51_amazon_polarity_fpgrwoth_bert.ipynb)

### 5.4 WILDS Civil Comments

Exploration of lexical shortcut candidates in the context of toxicity classification.

- [`6_ngrams_wilds_fpgrowth_bert.ipynb`](6_ngrams_wilds_fpgrowth_bert.ipynb)
