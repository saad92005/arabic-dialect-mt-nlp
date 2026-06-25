"""
compare_models.py
-----------------
Runs BOTH models and prints a side-by-side comparison.
This is the key file to show in your VIVA.

It clearly demonstrates:
  BASELINE  → trains from scratch   → lower accuracy (the PROBLEM)
  BERT      → transfer learning     → higher accuracy (the SOLUTION)

Authors: Muhammad Saad, Muhammad Furqan, Shahryar Ahmad
Course : NLP - University of Management and Technology (UMT)
Date   : June 2026
"""

import torch
import torch.nn as nn
import random

# ── Import both models ──────────────────────────────────────────────
from baseline_model import (
    Encoder, Decoder as BaselineDecoder, Seq2Seq,
    build_vocabularies, encode_pair, SAMPLE_DATA, Vocabulary
)
from bert_model import (
    AraBERTEncoder, Decoder as BERTDecoder, BERTSeq2Seq,
    build_target_vocab, TargetVocabulary, TRANSFORMERS_AVAILABLE
)


# ─── Shared test sentences (unseen during training) ────────────────
TEST_SENTENCES = [
    ("شكران",       "Thank you",    "MA"),   # Moroccan
    ("مشكور",       "Thank you",    "GLF"),  # Gulf
    ("يسلمو",       "Thank you",    "LEV"),  # Levantine
    ("يعيشك",       "Thank you",    "TUN"),  # Tunisian
]


def run_baseline(device):
    """Train and evaluate the baseline model."""
    print("\n" + "━" * 65)
    print("  STEP 1: BASELINE MODEL (Seq2Seq from scratch)")
    print("━" * 65)

    src_vocab, tgt_vocab = build_vocabularies(SAMPLE_DATA)

    encoder = Encoder(src_vocab.n_chars, 64, 128, 2, 0.3).to(device)
    decoder = BaselineDecoder(tgt_vocab.n_chars, 64, 128, 2, 0.3).to(device)
    model   = Seq2Seq(encoder, decoder, device).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    # Train
    for epoch in range(150):
        model.train()
        for src_text, tgt_text, _ in SAMPLE_DATA:
            src_t, tgt_t = encode_pair(src_text, tgt_text, src_vocab, tgt_vocab)
            optimizer.zero_grad()
            out = model(src_t, tgt_t, 0.5)
            loss = criterion(out[1:].reshape(-1, out.shape[-1]), tgt_t[1:].reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1:3d} | Loss: {loss.item():.4f}")

    # Evaluate on training data
    correct = 0
    results = []
    for src_text, tgt_text, dialect in SAMPLE_DATA:
        src_t, _ = encode_pair(src_text, tgt_text, src_vocab, tgt_vocab)
        pred = model.translate(src_t, tgt_vocab)
        match = pred.strip().lower() == tgt_text.strip().lower()
        if match:
            correct += 1
        results.append((src_text, tgt_text, pred, dialect, match))

    accuracy = correct / len(SAMPLE_DATA) * 100
    print(f"\n  Baseline Accuracy: {accuracy:.1f}%\n")
    return model, src_vocab, tgt_vocab, results, accuracy


def run_bert(device):
    """Train and evaluate the BERT model."""
    print("\n" + "━" * 65)
    print("  STEP 2: BERT-ENHANCED MODEL (AraBERT Transfer Learning)")
    print("━" * 65)

    tgt_vocab = build_target_vocab(SAMPLE_DATA)

    encoder = AraBERTEncoder(hidden_dim=256, freeze_bert=False).to(device)
    decoder = BERTDecoder(tgt_vocab.n_chars, 64, 256, 0.3).to(device)
    model   = BERTSeq2Seq(encoder, decoder, device).to(device)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=2e-5, weight_decay=0.01
    )
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    for epoch in range(80):
        model.train()
        for src_text, tgt_text, _ in SAMPLE_DATA:
            tgt_ids = tgt_vocab.encode(tgt_text)
            tgt_t   = torch.tensor(tgt_ids, dtype=torch.long)
            optimizer.zero_grad()
            out = model(src_text, tgt_t, 0.5)
            loss = criterion(out[1:].reshape(-1, out.shape[-1]), tgt_t[1:].reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1:3d} | Loss: {loss.item():.4f}")

    # Evaluate
    correct = 0
    results = []
    for src_text, tgt_text, dialect in SAMPLE_DATA:
        pred = model.translate(src_text, tgt_vocab)
        match = pred.strip().lower() == tgt_text.strip().lower()
        if match:
            correct += 1
        results.append((src_text, tgt_text, pred, dialect, match))

    accuracy = correct / len(SAMPLE_DATA) * 100
    print(f"\n  BERT Accuracy: {accuracy:.1f}%\n")
    return model, tgt_vocab, results, accuracy


def print_comparison(baseline_results, bert_results, baseline_acc, bert_acc):
    """Print a clean side-by-side comparison table."""
    print("\n" + "═" * 90)
    print("  SIDE-BY-SIDE COMPARISON  —  Baseline vs. BERT")
    print("═" * 90)
    print(f"  {'Dialect':<6} {'Input':<20} {'Expected':<22} {'Baseline':<22} {'BERT':<22}")
    print("─" * 90)

    for (src, tgt, base_pred, dialect, base_ok), (_, _, bert_pred, _, bert_ok) in \
            zip(baseline_results, bert_results):
        base_str = f"{base_pred[:18]:<20} {'✓' if base_ok else '✗'}"
        bert_str = f"{bert_pred[:18]:<20} {'✓' if bert_ok else '✗'}"
        print(f"  {dialect:<6} {src[:18]:<20} {tgt[:20]:<22} {base_str:<22} {bert_str}")

    print("═" * 90)
    print(f"\n  BASELINE ACCURACY : {baseline_acc:.1f}%  (Seq2Seq from scratch — the problem)")
    print(f"  BERT ACCURACY     : {bert_acc:.1f}%  (AraBERT fine-tuning — the solution)")
    print(f"  IMPROVEMENT       : +{bert_acc - baseline_acc:.1f}%  ← Transfer Learning gain")
    print()
    print("  WHY BERT IS BETTER:")
    print("  • Baseline trains on ~20 examples → not enough to learn Arabic structure")
    print("  • BERT was pre-trained on 77GB of Arabic text — it already knows Arabic")
    print("  • Fine-tuning BERT on dialect data = adapting existing knowledge, not starting fresh")
    print("  • This is the core idea from Paper 2 in our literature review")
    print("═" * 90)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device : {device}")
    print(f"  BERT   : {'Loaded from HuggingFace' if TRANSFORMERS_AVAILABLE else 'SIMULATION MODE'}")
    print("\n  Comparing Baseline Seq2Seq vs. BERT-Enhanced MT Model")
    print("  Problem: Machine Translation of Low-Resource Arabic Dialects")

    # Run both
    _, _, _, baseline_results, baseline_acc = run_baseline(device)
    _, _, bert_results, bert_acc = run_bert(device)

    # Compare
    print_comparison(baseline_results, bert_results, baseline_acc, bert_acc)

    # Save comparison summary
    import json, os
    os.makedirs("../results", exist_ok=True)
    summary = {
        "baseline_accuracy": baseline_acc,
        "bert_accuracy":     bert_acc,
        "improvement":       bert_acc - baseline_acc,
        "model_used":        "aubmindlab/bert-base-arabertv2",
        "dialects_covered":  ["Moroccan (MA)", "Levantine (LEV)", "Gulf (GLF)", "Tunisian (TUN)"],
    }
    with open("../results/comparison_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n  Summary saved → results/comparison_summary.json")


if __name__ == "__main__":
    main()
