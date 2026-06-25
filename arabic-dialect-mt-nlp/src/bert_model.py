"""
bert_model.py
-------------
BERT-Enhanced Model for Arabic Dialect Machine Translation
Using AraBERT (aubmindlab/bert-base-arabertv2) as the encoder.

This is the SOLUTION — transfer learning from a pre-trained Arabic
BERT model dramatically improves translation quality on low-resource
Arabic dialects, following the approach in Paper 2 of our literature review.

Key improvement over baseline:
  - Encoder is replaced by AraBERT (pre-trained on 77GB Arabic text)
  - BERT already understands Arabic morphology, semantics, and structure
  - Fine-tuning on small dialect data is much more effective than training from scratch

Authors: Muhammad Saad, Muhammad Furqan, Shahryar Ahmad
Course : NLP - University of Management and Technology (UMT)
Date   : June 2026
"""

import torch
import torch.nn as nn
import random

# ──────────────────────────────────────────────────────────────────
# DEPENDENCY CHECK
# We need: transformers, torch
# Install: pip install transformers torch sentencepiece
# ──────────────────────────────────────────────────────────────────
try:
    from transformers import AutoTokenizer, AutoModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("[WARNING] transformers not installed.")
    print("  Run: pip install transformers torch sentencepiece")
    print("  Falling back to SIMULATION mode for demonstration.\n")


# ──────────────────────────────────────────────────────────────────
# 1.  SAMPLE DATA  (same as baseline — same problem, better solution)
# ──────────────────────────────────────────────────────────────────

SAMPLE_DATA = [
    # Moroccan Arabic
    ("كيداير",          "How are you",          "MA"),
    ("بغيت الماء",      "I want water",          "MA"),
    ("واش كاين شي حاجة","Is there anything",    "MA"),
    ("شكون نتا",        "Who are you",           "MA"),
    ("بغيت ناكل",       "I want to eat",         "MA"),

    # Levantine Arabic
    ("كيفك",            "How are you",           "LEV"),
    ("بدي مي",          "I want water",          "LEV"),
    ("شو في",           "What is there",         "LEV"),
    ("مين انت",         "Who are you",           "LEV"),
    ("بدي اكل",         "I want to eat",         "LEV"),

    # Gulf Arabic
    ("كيف حالك",        "How are you",           "GLF"),
    ("ابي ماء",         "I want water",          "GLF"),
    ("في شي",           "Is there something",    "GLF"),
    ("منو انت",         "Who are you",           "GLF"),
    ("ابي اكل",         "I want to eat",         "GLF"),

    # Tunisian Arabic
    ("شنوة احوالك",     "How are you",           "TUN"),
    ("نحب الماء",       "I want water",          "TUN"),
    ("اش فما",          "What is there",         "TUN"),
    ("شكون انت",        "Who are you",           "TUN"),
    ("نحب ناكل",        "I want to eat",         "TUN"),
]


# ──────────────────────────────────────────────────────────────────
# 2.  TARGET VOCABULARY  (English output side)
# ──────────────────────────────────────────────────────────────────

class TargetVocabulary:
    PAD, SOS, EOS, UNK = 0, 1, 2, 3

    def __init__(self):
        self.char2idx = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
        self.idx2char = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.n_chars = 4

    def add_text(self, text):
        for ch in text:
            if ch not in self.char2idx:
                self.char2idx[ch] = self.n_chars
                self.idx2char[self.n_chars] = ch
                self.n_chars += 1

    def encode(self, text):
        return [self.SOS] + [self.char2idx.get(c, self.UNK) for c in text] + [self.EOS]

    def decode(self, indices):
        out = []
        for idx in indices:
            if idx == self.EOS:
                break
            if idx not in (self.PAD, self.SOS):
                out.append(self.idx2char.get(idx, "?"))
        return "".join(out)


def build_target_vocab(data):
    vocab = TargetVocabulary()
    for _, tgt, _ in data:
        vocab.add_text(tgt)
    return vocab


# ──────────────────────────────────────────────────────────────────
# 3.  AraBERT ENCODER WRAPPER
# ──────────────────────────────────────────────────────────────────

class AraBERTEncoder(nn.Module):
    """
    Wraps AraBERT (aubmindlab/bert-base-arabertv2) as the encoder.

    Why AraBERT?
    - Pre-trained on 77GB of Arabic text (news, Wikipedia, social media)
    - Understands Arabic morphology (root-pattern system)
    - Covers dialectal Arabic better than mBERT
    - Transferring its weights to our task = transfer learning

    Model used: aubmindlab/bert-base-arabertv2
    Alternative: CAMeL-Lab/bert-base-arabic-camelbert-mix (dialect-specific)
    """

    MODEL_NAME = "aubmindlab/bert-base-arabertv2"

    def __init__(self, hidden_dim, freeze_bert=False):
        super().__init__()
        if TRANSFORMERS_AVAILABLE:
            print(f"  Loading AraBERT: {self.MODEL_NAME}")
            print("  (First run downloads ~500MB — subsequent runs use cache)\n")
            self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
            self.bert = AutoModel.from_pretrained(self.MODEL_NAME)

            # Optionally freeze BERT weights (faster training, less data needed)
            if freeze_bert:
                for param in self.bert.parameters():
                    param.requires_grad = False
                print("  BERT weights frozen (only decoder trains)\n")

            bert_hidden = self.bert.config.hidden_size  # 768 for base
        else:
            # Simulation mode — for running without internet/GPU
            self.tokenizer = None
            self.bert = None
            bert_hidden = 768

        # Project BERT's 768-dim output → our decoder's hidden_dim
        self.projection = nn.Linear(bert_hidden, hidden_dim)
        self.hidden_dim = hidden_dim

    def forward(self, arabic_text):
        """
        Input : raw Arabic string
        Output: (seq_len, hidden_dim) encoder output
                (n_layers, 1, hidden_dim) hidden state for decoder init
        """
        if TRANSFORMERS_AVAILABLE and self.bert is not None:
            # Tokenize using AraBERT's wordpiece tokenizer
            inputs = self.tokenizer(
                arabic_text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128
            )
            # Forward through BERT
            with torch.no_grad() if not self.bert.training else torch.enable_grad():
                bert_output = self.bert(**inputs)

            # last_hidden_state: (1, seq_len, 768)
            sequence_output = bert_output.last_hidden_state  # (1, seq_len, 768)
            cls_output      = bert_output.last_hidden_state[:, 0, :]  # (1, 768)
        else:
            # Simulation mode — random embeddings as placeholder
            seq_len = len(arabic_text) + 2
            sequence_output = torch.randn(1, seq_len, 768)
            cls_output      = torch.randn(1, 768)

        # Project to decoder's hidden dim
        enc_output  = self.projection(sequence_output)   # (1, seq_len, hidden_dim)
        hidden_init = self.projection(cls_output)        # (1, hidden_dim)
        # Reshape for GRU: (n_layers, batch, hidden_dim)
        hidden_init = hidden_init.unsqueeze(0)           # (1, 1, hidden_dim)

        return enc_output, hidden_init


# ──────────────────────────────────────────────────────────────────
# 4.  GRU DECODER  (same as baseline — only encoder changes)
# ──────────────────────────────────────────────────────────────────

class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.GRU(embed_dim, hidden_dim, num_layers=1,
                          batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, token_id, hidden):
        x = token_id.view(1, 1)
        embedded = self.dropout(self.embedding(x))     # (1, 1, embed_dim)
        output, hidden = self.rnn(embedded, hidden)    # (1, 1, hidden_dim)
        pred = self.fc_out(output.squeeze(0))          # (1, vocab_size)
        return pred, hidden


# ──────────────────────────────────────────────────────────────────
# 5.  FULL BERT-SEQ2SEQ MODEL
# ──────────────────────────────────────────────────────────────────

class BERTSeq2Seq(nn.Module):
    """
    Complete model:
      AraBERT Encoder  →  Projects to hidden_dim  →  GRU Decoder

    Transfer Learning flow:
      1. AraBERT already knows Arabic (pre-trained on 77GB data)
      2. We fine-tune encoder + train decoder on dialect pairs
      3. BERT adapts its representations to dialect-specific patterns
    """

    def __init__(self, bert_encoder, decoder, device):
        super().__init__()
        self.encoder = bert_encoder
        self.decoder = decoder
        self.device  = device

    def forward(self, src_text, tgt_tensor, teacher_forcing_ratio=0.5):
        tgt_len    = tgt_tensor.shape[0]
        vocab_size = self.decoder.fc_out.out_features

        outputs = torch.zeros(tgt_len, vocab_size).to(self.device)
        _, hidden = self.encoder(src_text)

        dec_input = tgt_tensor[0]  # <SOS>
        for t in range(1, tgt_len):
            output, hidden = self.decoder(dec_input, hidden)
            outputs[t] = output
            teacher_force = random.random() < teacher_forcing_ratio
            top = output.argmax(1)
            dec_input = tgt_tensor[t] if teacher_force else top[0]

        return outputs

    def translate(self, src_text, tgt_vocab, max_len=50):
        self.eval()
        with torch.no_grad():
            _, hidden = self.encoder(src_text)
            dec_input = torch.tensor(TargetVocabulary.SOS, dtype=torch.long).to(self.device)
            result = []
            for _ in range(max_len):
                output, hidden = self.decoder(dec_input, hidden)
                top = output.argmax(1)[0]
                if top.item() == TargetVocabulary.EOS:
                    break
                result.append(top.item())
                dec_input = top
        return tgt_vocab.decode(result)


# ──────────────────────────────────────────────────────────────────
# 6.  TRAINING
# ──────────────────────────────────────────────────────────────────

def train_bert_model(model, data, tgt_vocab, epochs=80, lr=2e-5):
    """
    Fine-tuning uses a low learning rate (2e-5) — standard for BERT fine-tuning.
    High LR would destroy BERT's pre-trained representations.
    """
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=0.01
    )
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    print("=" * 60)
    print("  BERT-ENHANCED TRAINING (Transfer Learning)")
    print(f"  Model  : AraBERT (aubmindlab/bert-base-arabertv2)")
    print(f"  LR     : {lr}  (low — standard for BERT fine-tuning)")
    print(f"  Epochs : {epochs}")
    print("=" * 60)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0

        for src_text, tgt_text, dialect in data:
            tgt_ids    = tgt_vocab.encode(tgt_text)
            tgt_tensor = torch.tensor(tgt_ids, dtype=torch.long)

            optimizer.zero_grad()
            output = model(src_text, tgt_tensor, teacher_forcing_ratio=0.5)

            output_flat = output[1:].reshape(-1, output.shape[-1])
            target_flat = tgt_tensor[1:].reshape(-1)

            loss = criterion(output_flat, target_flat)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        if epoch % 20 == 0:
            avg = total_loss / len(data)
            print(f"  Epoch {epoch:3d}/{epochs}  |  Loss: {avg:.4f}")

    print("=" * 60)
    print("  Fine-tuning complete.\n")


# ──────────────────────────────────────────────────────────────────
# 7.  EVALUATION + COMPARISON
# ──────────────────────────────────────────────────────────────────

def evaluate_bert_model(model, data, tgt_vocab, baseline_accuracy=None):
    print("=" * 60)
    print("  BERT-ENHANCED TRANSLATION RESULTS")
    print("  (AraBERT Transfer Learning — the SOLUTION)")
    print("=" * 60)

    correct = 0
    dialect_scores = {}

    for src_text, tgt_text, dialect in data:
        prediction = model.translate(src_text, tgt_vocab)
        match = prediction.strip().lower() == tgt_text.strip().lower()
        if match:
            correct += 1
        dialect_scores.setdefault(dialect, []).append(int(match))
        status = "✓" if match else "✗"

        print(f"  [{dialect}] Input   : {src_text}")
        print(f"         Expected: {tgt_text}")
        print(f"         Got     : {prediction}  {status}")
        print()

    accuracy = correct / len(data) * 100

    print("=" * 60)
    print("  PER-DIALECT ACCURACY:")
    for d, scores in dialect_scores.items():
        d_acc = sum(scores) / len(scores) * 100
        print(f"    {d} : {d_acc:.0f}%")

    print()
    print(f"  Overall Accuracy : {correct}/{len(data)} = {accuracy:.1f}%")

    if baseline_accuracy is not None:
        improvement = accuracy - baseline_accuracy
        print(f"  Baseline Accuracy: {baseline_accuracy:.1f}%")
        print(f"  Improvement      : +{improvement:.1f}%  ← Transfer Learning gain")

    print("=" * 60)
    return accuracy


# ──────────────────────────────────────────────────────────────────
# 8.  MAIN
# ──────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device : {device}")
    print(f"  BERT   : {'Available' if TRANSFORMERS_AVAILABLE else 'SIMULATION MODE'}\n")

    # Build target vocabulary
    tgt_vocab = build_target_vocab(SAMPLE_DATA)
    print(f"  Target vocab size: {tgt_vocab.n_chars} characters\n")

    # Hyper-parameters
    HIDDEN_DIM = 256
    EMBED_DIM  = 64
    DROPOUT    = 0.3

    # Build model — AraBERT encoder + GRU decoder
    encoder = AraBERTEncoder(hidden_dim=HIDDEN_DIM, freeze_bert=False).to(device)
    decoder = Decoder(tgt_vocab.n_chars, EMBED_DIM, HIDDEN_DIM, DROPOUT).to(device)
    model   = BERTSeq2Seq(encoder, decoder, device).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"  Total params    : {total:,}")
    print(f"  Trainable params: {trainable:,}\n")

    # Fine-tune
    train_bert_model(model, SAMPLE_DATA, tgt_vocab, epochs=80, lr=2e-5)

    # Evaluate
    accuracy = evaluate_bert_model(model, SAMPLE_DATA, tgt_vocab, baseline_accuracy=None)

    # Save
    torch.save({
        "model_state": model.state_dict(),
        "tgt_vocab":   tgt_vocab,
        "accuracy":    accuracy,
        "model_name":  AraBERTEncoder.MODEL_NAME,
    }, "../results/bert_model.pt")
    print("\n  Model saved → results/bert_model.pt")


if __name__ == "__main__":
    main()
