# Arabic Dialect → English Machine Translation

**Transfer learning for low-resource dialectal Arabic: a from-scratch Seq2Seq baseline compared against an AraBERT-encoder model, implemented in PyTorch.**

Course project for *Natural Language Processing* at the University of Management and Technology (UMT), Lahore, June 2026.
Authors: Muhammad Saad, Muhammad Furqan, Shahryar Ahmad. The accompanying paper is in [`docs/research-paper-ieee.docx`](docs/research-paper-ieee.docx).

---

## Problem

Most machine translation systems for Arabic are trained on **Modern Standard Arabic (MSA)**. They break down on the dialects people actually speak (Moroccan, Levantine, Gulf, Tunisian) for three reasons:

- **Low resource:** parallel dialect-to-English corpora are tiny compared with MSA corpora.
- **Divergence:** dialects differ from MSA, and from each other, in vocabulary, morphology and spelling. For example, *"I want water"* is بغيت الماء (MA), بدي مي (LEV), ابي ماء (GLF) and نحب الماء (TUN).
- **Generalisation:** a model trained from scratch on a few hundred sentences barely learns anything.

This project tests the standard remedy for low-resource NLP, **transfer learning**: reuse an encoder pre-trained on large amounts of Arabic text and train only the task-specific parts on dialect data.

## Approach

Two models are trained on the same data and compared:

| | Baseline | BERT-enhanced |
|---|---|---|
| Encoder | Character embedding + GRU, trained from scratch | [`aubmindlab/bert-base-arabertv2`](https://huggingface.co/aubmindlab/bert-base-arabertv2), fine-tuned |
| Bridge | n/a | Linear projection 768 → decoder hidden size |
| Decoder | GRU with teacher forcing | GRU with teacher forcing |
| Optimiser | Adam, lr 1e-2 | Adam, lr 2e-5 (standard fine-tuning rate) |

```mermaid
flowchart LR
    subgraph Baseline
      A1[Dialect text] --> B1[Char embedding] --> C1[GRU encoder] --> D1[GRU decoder] --> E1[English]
    end
    subgraph BERT-enhanced
      A2[Dialect text] --> B2[AraBERT tokenizer] --> C2[AraBERT encoder<br/>768-d] --> P[Linear projection] --> D2[GRU decoder] --> E2[English]
    end
```

The AraBERT `[CLS]` vector, after projection, initialises the decoder's hidden state.

## Data

The dataset is **20 hand-written sentence pairs**: 5 short everyday phrases ("How are you", "I want water", "Who are you", ...) in each of 4 dialects, defined in `src/baseline_model.py`. It is deliberately tiny, to mimic an extreme low-resource setting and keep the experiment runnable on a laptop CPU.

| Code | Dialect | Example → "How are you" |
|---|---|---|
| MA | Moroccan | كيداير |
| LEV | Levantine | كيفك |
| GLF | Gulf | كيف حالك |
| TUN | Tunisian | شنوة احوالك |

## Evaluation and limitations

The scripts report **exact-match accuracy** (prediction equals reference after lower-casing), overall and per dialect.

Please read the numbers for what they are:

- **There is no held-out test set.** Models are evaluated on the same 20 pairs they were trained on, so the score measures how easily each architecture fits the data, not how well it generalises to unseen sentences.
- With 20 pairs, results vary noticeably between runs (no fixed random seed).
- Exact match is a strict proxy. BLEU or chrF on a held-out set would be the right metric at scale.

So this repository is a **working, inspectable implementation of the transfer-learning pipeline**, not a benchmark result. The natural next step is to train and evaluate on a real dialect corpus such as [MADAR](https://camel.abudhabi.nyu.edu/madar-parallel-corpus/) with a proper train/test split and BLEU/chrF.

If `transformers` is not installed, `bert_model.py` falls back to a clearly labelled *simulation mode* that uses random encoder embeddings so that the code path still runs. Results from that mode are meaningless.

## Project structure

```
.
├── src/
│   ├── baseline_model.py   # Vocabulary, GRU encoder/decoder, training + evaluation
│   ├── bert_model.py       # AraBERT encoder + projection + GRU decoder
│   └── compare_models.py   # Trains both and prints a side-by-side comparison
├── results/                # Saved .pt checkpoints and comparison_summary.json (git-ignored output)
├── docs/
│   └── research-paper-ieee.docx
└── requirements.txt
```

## Getting started

Requires Python 3.9+. A CPU is enough.

```bash
git clone https://github.com/saad92005/arabic-dialect-mt-nlp.git
cd arabic-dialect-mt-nlp
pip install -r requirements.txt

cd src
python compare_models.py   # trains both models and prints the comparison
# or individually:
python baseline_model.py
python bert_model.py
```

The first run of the BERT model downloads AraBERT (~500 MB) from Hugging Face and caches it locally.

## Tech stack

Python · PyTorch · Hugging Face Transformers · AraBERT v2

## References

1. Hedderich et al. *A Survey on Recent Approaches for Natural Language Processing in Low-Resource Scenarios.* NAACL 2021.
2. Kumar et al. *Machine Translation into Low-resource Language Varieties.* ACL 2021.
3. Erdmann, Habash et al. *Low Resourced Machine Translation via Morpho-syntactic Modeling: The Case of Dialectal Arabic.* MT Summit 2017.
4. Antoun, Baly & Hajj. *AraBERT: Transformer-based Model for Arabic Language Understanding.* OSACT 2020.
