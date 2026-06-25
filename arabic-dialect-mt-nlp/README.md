# Arabic Dialect Machine Translation — NLP Project

**Course:** Natural Language Processing | University of Management and Technology (UMT)  
**Authors:** Muhammad Saad (F2023266520) · Muhammad Furqan (F2023266520) · Shahryar Ahmad (F2023266526)  
**Date:** June 2026

---

## Problem Statement

Standard Machine Translation (MT) systems are trained on **Modern Standard Arabic (MSA)** and fail on regional dialects like Moroccan, Levantine, Gulf, and Tunisian Arabic because:

- Dialects have very limited parallel data (low-resource)
- Dialects differ in vocabulary, morphology, and spelling from MSA
- Models trained from scratch on small datasets generalize poorly

---

## Solution: Transfer Learning with AraBERT

We implement and compare two approaches:

| Approach | Model | Idea |
|----------|-------|------|
| **Baseline** | Seq2Seq (GRU) from scratch | Represents the problem — poor accuracy with limited data |
| **BERT-Enhanced** | AraBERT + GRU Decoder | Fine-tunes a model pre-trained on 77GB Arabic text |

---

## Project Structure

```
arabic-dialect-mt-nlp/
│
├── src/
│   ├── baseline_model.py     # Seq2Seq without pre-training (the problem)
│   ├── bert_model.py         # AraBERT-enhanced model (the solution)
│   └── compare_models.py     # Run both and compare results ← START HERE
│
├── results/                  # Saved models and comparison JSON
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run baseline only
```bash
cd src
python baseline_model.py
```

### 3. Run BERT model only
```bash
cd src
python bert_model.py
```

### 4. Run full comparison (recommended for viva)
```bash
cd src
python compare_models.py
```

> **Note:** First run of `bert_model.py` downloads AraBERT (~500MB). Subsequent runs use local cache.

---

## Architecture

```
BASELINE:
  Arabic Dialect → Character Embedding → GRU Encoder → GRU Decoder → English

BERT-ENHANCED:
  Arabic Dialect → AraBERT Tokenizer → AraBERT Encoder (768-dim)
                → Linear Projection → GRU Decoder → English
```

---

## Dialects Covered

| Code | Dialect | Example |
|------|---------|---------|
| MA | Moroccan Arabic | كيداير → "How are you" |
| LEV | Levantine Arabic | كيفك → "How are you" |
| GLF | Gulf Arabic | كيف حالك → "How are you" |
| TUN | Tunisian Arabic | شنوة احوالك → "How are you" |

---

## Literature Review Papers

1. Hedderich et al. — *A Survey on Recent Approaches for NLP in Low-Resource Scenarios*
2. Kumar et al. — *Machine Translation into Low-resource Language Varieties*
3. Erdmann & Habash — *Low Resourced MT via Morpho-syntactic Modeling: The Case of Dialectal Arabic*

---

## Key Concepts for Viva

- **Transfer Learning:** Using knowledge from a large pre-trained model (AraBERT) and adapting it to a specific low-resource task
- **Fine-tuning:** Updating pre-trained weights with a small learning rate (2e-5) on dialect data
- **AraBERT:** BERT pre-trained on 77GB Arabic text by Auburn University Mind Lab
- **Low-resource NLP:** When labeled/parallel data is scarce — a major challenge for dialectal Arabic
