# Arabic Dialect → English Machine Translation

**Low-resource dialect Arabic → English translation, evaluated properly: four systems, a held-out test set of 688 real dialect sentences, BLEU and chrF per dialect.**

Fine-tuning a pretrained MT model on about 1,100 dialect sentences takes BLEU from **13.0 to 29.0**, while models trained from scratch stay near zero.

Course project for *Natural Language Processing* at the University of Management and Technology (UMT), Lahore, June 2026.
Authors: Muhammad Saad, Muhammad Furqan, Shahryar Ahmad. The accompanying paper is in [`docs/research-paper-ieee.docx`](docs/research-paper-ieee.docx).

---

## Problem

Most machine translation systems for Arabic are trained on **Modern Standard Arabic (MSA)**. They break down on the dialects people actually speak (Moroccan, Levantine, Gulf, Tunisian) for three reasons:

- **Low resource:** parallel dialect-to-English corpora are tiny compared with MSA corpora.
- **Divergence:** dialects differ from MSA, and from each other, in vocabulary, morphology and spelling. For example, *"I want water"* is بغيت الماء (MA), بدي مي (LEV), ابي ماء (GLF) and نحب الماء (TUN).
- **Generalisation:** a model trained from scratch on a few hundred sentences barely learns anything.

This project tests the standard remedy for low-resource NLP, **transfer learning**: reuse an encoder pre-trained on large amounts of Arabic text and train only the task-specific parts on dialect data.

## Results

Held-out test set: **688 real dialect sentences** from the [Tatoeba Challenge](https://github.com/Helsinki-NLP/Tatoeba-Challenge) (CC-BY 2.0 FR). Scores are corpus BLEU and chrF from sacreBLEU. Higher is better.

| System | BLEU | chrF |
|---|---:|---:|
| GRU Seq2Seq, trained from scratch | 0.6 | 12.4 |
| AraBERT encoder + GRU decoder, fine-tuned | 0.2 | 11.4 |
| [Marian `opus-mt-ar-en`](https://huggingface.co/Helsinki-NLP/opus-mt-ar-en), zero-shot | 13.0 | 31.0 |
| **Marian `opus-mt-ar-en`, fine-tuned on dialect data** | **29.0** | **45.3** |

**Per dialect (chrF)**

| Dialect | Test sentences | Zero-shot | Fine-tuned | Δ |
|---|---:|---:|---:|---:|
| Algerian (`arq`) | 415 | 23.3 | 40.9 | +17.6 |
| Egyptian (`arz`) | 209 | 43.4 | 51.6 | +8.1 |
| Gulf (`afb`) | 36 | 62.2 | 68.7 | +6.4 |
| Moroccan (`ary`) | 19 | 45.4 | 55.5 | +10.1 |
| Levantine (`apc`) | 6 | 38.7 | 41.9 | n/a (too few) |
| Iraqi (`acm`) | 3 | 44.3 | 46.9 | n/a (too few) |

### What the numbers say

1. **Pretraining is everything at this data size.** With about 1,100 training sentences, both models trained from scratch learn little beyond common English words (chrF ≈ 12). A translation model already trained on MSA → English starts at chrF 31.0 with no dialect data at all.
2. **A small amount of dialect data helps a lot.** Fine-tuning that model on the dialect training split more than doubles BLEU (13.0 → 29.0). The largest gain is on Algerian, the dialect furthest from MSA in vocabulary, where many words come from French or Berber.
3. **Bolting AraBERT onto a character-level GRU decoder did not help.** An encoder pretrained on Arabic is not enough when the English decoder has to be learned from scratch on 1,100 sentences, and 3 epochs on a laptop CPU was not enough either. The pretrained encoder–decoder (Marian) is the right tool here. This answers the question the original course project set out to test.

### Examples (Algerian → English, from the test set)

| Source | Reference | Zero-shot | Fine-tuned |
|---|---|---|---|
| افتح لبيبان. | Open the doors. | Open for Beppan. | Open the doors. |
| بوسطن ماشي كيما شيكاڤو ڤاع. | Boston is not at all like Chicago. | Boston Machie Kima Chikafu Waa. | Boston is not at all like Chicago. |
| ادا ما تاكولش تموت. | If you don't eat, you die. | As long as Taculch dies. | If you don't eat it, you'll die. |
| زدت و كبرت في دزاير. | I was born and grew up in Algeria. | I grew up in Dzayer. | I grew up in **Zaire**. ✗ |

The zero-shot model often treats dialect words it doesn't know as names (*Beppan*, *Chikafu*). After fine-tuning it translates them, though it still makes confident mistakes, like the last row. All 688 outputs are in [`results/test_translations.tsv`](results/test_translations.tsv), and the full metrics are in [`results/metrics.json`](results/metrics.json).

## Method

```mermaid
flowchart LR
    T[Tatoeba ara-eng<br/>dev + test] --> F[Keep dialect-labelled rows<br/>drop MSA]
    F --> S{Split}
    S -->|official test| TE[Test · 688]
    S -->|official dev, stratified 90/10| TR[Train · 1,134]
    S --> VA[Validation · 126]
    TR --> M1[GRU from scratch]
    TR --> M2[AraBERT + GRU]
    TR --> M4[Marian fine-tune]
    VA -->|pick best epoch by chrF| M1 & M2 & M4
    M1 & M2 & M3[Marian zero-shot] & M4 --> E[BLEU + chrF on test only]
```

- **No leakage:** the test set is Tatoeba's official test split, and any training sentence whose source also appears in the test set is removed.
- **Model selection on validation only.** The best epoch for each trained system is chosen by validation chrF; the test set is scored once.
- **Fixed seed (42)** for splits and initialisation.
- **Hyperparameters.** GRU: char-level, 2×256, Adam 1e-3, 15 epochs. AraBERT + GRU: `bert-base-arabertv2` at lr 2e-5 with a randomly initialised decoder at 1e-3 (a single learning rate leaves the new decoder untrained), 3 epochs. Marian: AdamW 3e-5, batch 16, 5 epochs, beam 4.
- **Runtime:** about 1 h 45 min on a laptop CPU (`python src/experiment.py`).

### Limitations

- Tatoeba sentences are short and conversational, so this says little about long or domain-specific text.
- Levantine (6 sentences) and Iraqi (3 sentences) are too small to draw conclusions per dialect.
- Each system was trained once. With more compute, several seeds and more Marian epochs would be the next step, since validation chrF was still rising at epoch 5.
- The models trained from scratch would do better with subword vocabularies and far more data. The point here is the gap at this data size, not their ceiling.

## The original toy setup

The first version of this project (`baseline_model.py`, `bert_model.py`, `compare_models.py`) trains on 20 hand-written sentence pairs and scores exact match on those same pairs. It still runs and is a quick way to see the architectures, but it measures memorisation, not translation. Use `experiment.py` for real numbers.

## Project structure

```
.
├── src/
│   ├── baseline_model.py   # Vocabulary, GRU encoder/decoder, training + evaluation
│   ├── bert_model.py       # AraBERT encoder + projection + GRU decoder
│   ├── compare_models.py   # Toy comparison on the 20-pair sample
│   └── experiment.py       # Real experiment: data, 4 systems, BLEU/chrF
├── results/                # metrics.json + test_translations.tsv (committed); checkpoints ignored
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
python experiment.py --quick   # 2-minute smoke test on a tiny subset
python experiment.py           # full run (~1h45 on CPU), writes results/
```

The first run of the BERT model downloads AraBERT (~500 MB) from Hugging Face and caches it locally.

## Tech stack

Python · PyTorch · Hugging Face Transformers · MarianMT · AraBERT v2 · sacreBLEU

## References

1. Hedderich et al. *A Survey on Recent Approaches for Natural Language Processing in Low-Resource Scenarios.* NAACL 2021.
2. Kumar et al. *Machine Translation into Low-resource Language Varieties.* ACL 2021.
3. Erdmann, Habash et al. *Low Resourced Machine Translation via Morpho-syntactic Modeling: The Case of Dialectal Arabic.* MT Summit 2017.
4. Tiedemann. *The Tatoeba Translation Challenge: Realistic Data Sets for Low Resource and Multilingual MT.* WMT 2020.
5. Tiedemann & Thottingal. *OPUS-MT: Building open translation services for the World.* EAMT 2020.
6. Antoun, Baly & Hajj. *AraBERT: Transformer-based Model for Arabic Language Understanding.* OSACT 2020.
