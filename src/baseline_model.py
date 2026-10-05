"""
baseline_model.py
-----------------
Baseline Seq2Seq model for Arabic Dialect Machine Translation
WITHOUT any pre-trained language model (BERT).

This represents the "problem" - poor translation quality when
training from scratch with limited low-resource dialect data.

Authors: Muhammad Saad, Muhammad Furqan, Shahryar Ahmad
Course : NLP - University of Management and Technology (UMT)
Date   : June 2026
"""

import torch
import torch.nn as nn
import random


# ──────────────────────────────────────────────
# 1.  SAMPLE DATA  (Dialectal Arabic → English)
# ──────────────────────────────────────────────
# Small synthetic dataset simulating low-resource conditions.
# Dialects: Moroccan (MA), Levantine (LEV), Gulf (GLF), Tunisian (TUN)

SAMPLE_DATA = [
    # Moroccan Arabic
    ("كيداير", "How are you", "MA"),
    ("بغيت الماء", "I want water", "MA"),
    ("واش كاين شي حاجة", "Is there anything", "MA"),
    ("شكون نتا", "Who are you", "MA"),
    ("بغيت ناكل", "I want to eat", "MA"),

    # Levantine Arabic
    ("كيفك", "How are you", "LEV"),
    ("بدي مي", "I want water", "LEV"),
    ("شو في", "What is there", "LEV"),
    ("مين انت", "Who are you", "LEV"),
    ("بدي اكل", "I want to eat", "LEV"),

    # Gulf Arabic
    ("كيف حالك", "How are you", "GLF"),
    ("ابي ماء", "I want water", "GLF"),
    ("في شي", "Is there something", "GLF"),
    ("منو انت", "Who are you", "GLF"),
    ("ابي اكل", "I want to eat", "GLF"),

    # Tunisian Arabic
    ("شنوة احوالك", "How are you", "TUN"),
    ("نحب الماء", "I want water", "TUN"),
    ("اش فما", "What is there", "TUN"),
    ("شكون انت", "Who are you", "TUN"),
    ("نحب ناكل", "I want to eat", "TUN"),
]


# ──────────────────────────────────────────────
# 2.  VOCABULARY BUILDER
# ──────────────────────────────────────────────

class Vocabulary:
    """Character-level vocabulary for Arabic and English."""

    PAD, SOS, EOS, UNK = 0, 1, 2, 3

    def __init__(self, name):
        self.name = name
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
        return [self.char2idx.get(ch, self.UNK) for ch in text]

    def decode(self, indices):
        chars = []
        for idx in indices:
            if idx == self.EOS:
                break
            if idx not in (self.PAD, self.SOS):
                chars.append(self.idx2char.get(idx, "?"))
        return "".join(chars)


def build_vocabularies(data):
    src_vocab = Vocabulary("arabic")
    tgt_vocab = Vocabulary("english")
    for src, tgt, _ in data:
        src_vocab.add_text(src)
        tgt_vocab.add_text(tgt)
    return src_vocab, tgt_vocab


def encode_pair(src_text, tgt_text, src_vocab, tgt_vocab):
    src_ids = [Vocabulary.SOS] + src_vocab.encode(src_text) + [Vocabulary.EOS]
    tgt_ids = [Vocabulary.SOS] + tgt_vocab.encode(tgt_text) + [Vocabulary.EOS]
    return torch.tensor(src_ids, dtype=torch.long), torch.tensor(tgt_ids, dtype=torch.long)


# ──────────────────────────────────────────────
# 3.  ENCODER
# ──────────────────────────────────────────────

class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.GRU(embed_dim, hidden_dim, n_layers,
                          dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        # src: (seq_len,)  → add batch dim
        x = src.unsqueeze(0)                   # (1, seq_len)
        embedded = self.dropout(self.embedding(x))  # (1, seq_len, embed_dim)
        outputs, hidden = self.rnn(embedded)
        return outputs, hidden


# ──────────────────────────────────────────────
# 4.  DECODER
# ──────────────────────────────────────────────

class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.GRU(embed_dim, hidden_dim, n_layers,
                          dropout=dropout, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, token, hidden):
        # token: scalar → (1, 1)
        x = token.unsqueeze(0).unsqueeze(0)
        embedded = self.dropout(self.embedding(x))  # (1, 1, embed_dim)
        output, hidden = self.rnn(embedded, hidden)
        prediction = self.fc_out(output.squeeze(0))  # (1, vocab_size)
        return prediction, hidden


# ──────────────────────────────────────────────
# 5.  SEQ2SEQ MODEL
# ──────────────────────────────────────────────

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        tgt_len = tgt.shape[0]
        tgt_vocab_size = self.decoder.fc_out.out_features

        outputs = torch.zeros(tgt_len, tgt_vocab_size).to(self.device)
        _, hidden = self.encoder(src)

        dec_input = tgt[0]  # <SOS>
        for t in range(1, tgt_len):
            output, hidden = self.decoder(dec_input, hidden)
            outputs[t] = output
            teacher_force = random.random() < teacher_forcing_ratio
            top = output.argmax(1)
            dec_input = tgt[t] if teacher_force else top[0]

        return outputs

    def translate(self, src, tgt_vocab, max_len=50):
        self.eval()
        with torch.no_grad():
            _, hidden = self.encoder(src)
            dec_input = torch.tensor(Vocabulary.SOS, dtype=torch.long).to(self.device)
            result = []
            for _ in range(max_len):
                output, hidden = self.decoder(dec_input, hidden)
                top = output.argmax(1)[0]
                if top.item() == Vocabulary.EOS:
                    break
                result.append(top.item())
                dec_input = top
        return tgt_vocab.decode(result)


# ──────────────────────────────────────────────
# 6.  TRAINING
# ──────────────────────────────────────────────

def train_baseline(model, data, src_vocab, tgt_vocab, epochs=100, lr=0.01):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    print("=" * 55)
    print("  BASELINE SEQ2SEQ TRAINING (No Pre-trained Model)")
    print("=" * 55)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0

        for src_text, tgt_text, dialect in data:
            src_tensor, tgt_tensor = encode_pair(src_text, tgt_text, src_vocab, tgt_vocab)

            optimizer.zero_grad()
            output = model(src_tensor, tgt_tensor, teacher_forcing_ratio=0.5)

            # output: (tgt_len, vocab_size); ignore index 0 (<SOS>)
            output = output[1:].reshape(-1, output.shape[-1])
            target = tgt_tensor[1:].reshape(-1)

            loss = criterion(output, target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        if epoch % 20 == 0:
            avg = total_loss / len(data)
            print(f"  Epoch {epoch:3d}/{epochs}  |  Loss: {avg:.4f}")

    print("=" * 55)
    print("  Training complete.\n")


# ──────────────────────────────────────────────
# 7.  EVALUATION
# ──────────────────────────────────────────────

def evaluate_baseline(model, data, src_vocab, tgt_vocab):
    print("=" * 55)
    print("  BASELINE TRANSLATION RESULTS")
    print("  (Without pre-trained model — low-resource problem)")
    print("=" * 55)
    correct = 0
    for src_text, tgt_text, dialect in data:
        src_tensor, _ = encode_pair(src_text, tgt_text, src_vocab, tgt_vocab)
        prediction = model.translate(src_tensor, tgt_vocab)
        match = prediction.strip().lower() == tgt_text.strip().lower()
        if match:
            correct += 1
        status = "✓" if match else "✗"
        print(f"  [{dialect}] Input   : {src_text}")
        print(f"         Expected: {tgt_text}")
        print(f"         Got     : {prediction}  {status}")
        print()

    accuracy = correct / len(data) * 100
    print(f"  Accuracy: {correct}/{len(data)} = {accuracy:.1f}%")
    print(f"  (Low accuracy expected — this is the PROBLEM being solved)")
    print("=" * 55)
    return accuracy


# ──────────────────────────────────────────────
# 8.  MAIN
# ──────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}\n")

    # Build vocab
    src_vocab, tgt_vocab = build_vocabularies(SAMPLE_DATA)
    print(f"  Source vocab size : {src_vocab.n_chars} characters")
    print(f"  Target vocab size : {tgt_vocab.n_chars} characters\n")

    # Hyper-parameters
    EMBED_DIM  = 64
    HIDDEN_DIM = 128
    N_LAYERS   = 2
    DROPOUT    = 0.3

    encoder = Encoder(src_vocab.n_chars, EMBED_DIM, HIDDEN_DIM, N_LAYERS, DROPOUT).to(device)
    decoder = Decoder(tgt_vocab.n_chars, EMBED_DIM, HIDDEN_DIM, N_LAYERS, DROPOUT).to(device)
    model   = Seq2Seq(encoder, decoder, device).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model parameters  : {total_params:,}\n")

    # Train
    train_baseline(model, SAMPLE_DATA, src_vocab, tgt_vocab, epochs=100)

    # Evaluate
    accuracy = evaluate_baseline(model, SAMPLE_DATA, src_vocab, tgt_vocab)

    # Save model
    torch.save({
        "model_state": model.state_dict(),
        "src_vocab": src_vocab,
        "tgt_vocab": tgt_vocab,
        "accuracy": accuracy,
    }, "../results/baseline_model.pt")
    print("\n  Model saved → results/baseline_model.pt")


if __name__ == "__main__":
    main()
