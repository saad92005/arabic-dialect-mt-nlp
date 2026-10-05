"""
Held-out evaluation of dialectal Arabic -> English translation.

Data   : Tatoeba Challenge ara-eng dev/test sets (CC-BY 2.0 FR), keeping only sentences
         labelled with a dialect code (not MSA). The official Tatoeba *test* split is our
         test set; the official *dev* split is divided into train / validation.
Systems: 1. GRU Seq2Seq trained from scratch          (baseline_model.py)
         2. AraBERT encoder + GRU decoder, fine-tuned  (bert_model.py)
         3. Pretrained Marian ar->en MT, zero-shot     (Helsinki-NLP/opus-mt-ar-en)
         4. Same Marian model fine-tuned on dialect train split
Metrics: corpus BLEU and chrF (sacreBLEU), overall and per dialect, on the test split only.
         Best epoch for trained systems is chosen on validation chrF, never on test.

Run from src/:  python experiment.py            (full run, CPU ~1.5-2 h)
                python experiment.py --quick    (smoke test on a tiny subset)
"""

import argparse
import copy
import json
import random
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sacrebleu
import torch
import torch.nn as nn

from baseline_model import Decoder as GRUDecoder
from baseline_model import Encoder as GRUEncoder
from baseline_model import Seq2Seq, Vocabulary, build_vocabularies, encode_pair
from bert_model import AraBERTEncoder, BERTSeq2Seq, TargetVocabulary, build_target_vocab
from bert_model import Decoder as BERTDecoder

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
TATOEBA = "https://raw.githubusercontent.com/Helsinki-NLP/Tatoeba-Challenge/master/data/{split}/ara-eng/{split}.txt"
DIALECTS = {
    "arq": "Algerian", "arz": "Egyptian", "afb": "Gulf",
    "ary": "Moroccan", "apc": "Levantine", "acm": "Iraqi",
}
MARIAN = "Helsinki-NLP/opus-mt-ar-en"
SEED = 42


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ───────────────────────────── data ─────────────────────────────

def load_split(split):
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / f"tatoeba-ara-eng-{split}.txt"
    if not path.exists():
        print(f"  downloading Tatoeba {split} split ...")
        urllib.request.urlretrieve(TATOEBA.format(split=split), path)
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) == 4 and parts[0] in DIALECTS:
            rows.append((parts[2].strip(), parts[3].strip(), parts[0]))
    return rows


def make_splits(quick=False):
    test = list(dict.fromkeys(load_split("test")))
    test_src = {s for s, _, _ in test}
    dev = [r for r in dict.fromkeys(load_split("dev")) if r[0] not in test_src]

    # Stratified 90/10 train/validation split of the dev data, by dialect.
    rng = random.Random(SEED)
    by_dialect = defaultdict(list)
    for r in dev:
        by_dialect[r[2]].append(r)
    train, val = [], []
    for rows in by_dialect.values():
        rng.shuffle(rows)
        k = max(1, round(len(rows) * 0.1))
        val += rows[:k]
        train += rows[k:]
    rng.shuffle(train)

    if quick:
        train, val, test = train[:60], val[:15], test[:30]
    return train, val, test


# ─────────────────────────── metrics ────────────────────────────

def score(hyps, rows):
    refs = [t for _, t, _ in rows]
    out = {
        "n": len(rows),
        "bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
        "chrf": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2),
    }
    per = {}
    groups = defaultdict(list)
    for i, (_, _, d) in enumerate(rows):
        groups[d].append(i)
    for d, idx in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        h = [hyps[i] for i in idx]
        r = [refs[i] for i in idx]
        per[d] = {
            "n": len(idx),
            "bleu": round(sacrebleu.corpus_bleu(h, [r]).score, 2),
            "chrf": round(sacrebleu.corpus_chrf(h, [r]).score, 2),
        }
    out["per_dialect"] = per
    return out


def chrf(hyps, rows):
    return sacrebleu.corpus_chrf(hyps, [[t for _, t, _ in rows]]).score


# ─────────────────── trainable char-level systems ───────────────────

def train_char_model(name, model, optimizer, encode_fn, translate_fn, train, val, epochs):
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    best, best_state, history = -1.0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for src, tgt, _ in train:
            src_in, tgt_tensor = encode_fn(src, tgt)
            optimizer.zero_grad()
            out = model(src_in, tgt_tensor, teacher_forcing_ratio=0.5)
            loss = criterion(out[1:].reshape(-1, out.shape[-1]), tgt_tensor[1:].reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        val_chrf = chrf([translate_fn(s) for s, _, _ in val], val)
        history.append({"epoch": epoch, "train_loss": round(total / len(train), 4), "val_chrf": round(val_chrf, 2)})
        print(f"  [{name}] epoch {epoch:2d}  loss {total / len(train):.3f}  val chrF {val_chrf:5.2f}  ({time.time() - t0:.0f}s)")
        if val_chrf > best:
            best, best_state = val_chrf, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return history


def run_gru(train, val, test, epochs):
    seed_everything()
    src_vocab, tgt_vocab = build_vocabularies(train)
    model = Seq2Seq(GRUEncoder(src_vocab.n_chars, 64, 256, 2, 0.3), GRUDecoder(tgt_vocab.n_chars, 64, 256, 2, 0.3), "cpu")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    def encode_fn(s, t):
        return encode_pair(s, t, src_vocab, tgt_vocab)

    def translate_fn(s):
        src = torch.tensor([Vocabulary.SOS] + src_vocab.encode(s) + [Vocabulary.EOS])
        return model.translate(src, tgt_vocab, max_len=150)

    history = train_char_model("GRU", model, opt, encode_fn, translate_fn, train, val, epochs)
    return [translate_fn(s) for s, _, _ in test], history


def run_arabert(train, val, test, epochs):
    seed_everything()
    tgt_vocab = build_target_vocab(train)
    encoder = AraBERTEncoder(hidden_dim=256)
    model = BERTSeq2Seq(encoder, BERTDecoder(tgt_vocab.n_chars, 64, 256, 0.3), "cpu")
    # Pretrained encoder gets the usual small fine-tuning LR; the randomly initialised
    # projection + decoder need a normal LR or they barely move.
    bert_params = list(encoder.bert.parameters())
    bert_ids = {id(p) for p in bert_params}
    other = [p for p in model.parameters() if id(p) not in bert_ids]
    opt = torch.optim.AdamW([{"params": bert_params, "lr": 2e-5}, {"params": other, "lr": 1e-3}], weight_decay=0.01)

    def encode_fn(s, t):
        return s, torch.tensor(tgt_vocab.encode(t), dtype=torch.long)

    def translate_fn(s):
        return model.translate(s, tgt_vocab, max_len=150)

    history = train_char_model("AraBERT", model, opt, encode_fn, translate_fn, train, val, epochs)
    return [translate_fn(s) for s, _, _ in test], history


# ─────────────────────────── Marian MT ───────────────────────────

def marian_translate(model, tok, sentences, batch=16):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(sentences), batch):
            enc = tok(sentences[i:i + batch], return_tensors="pt", padding=True, truncation=True, max_length=128)
            gen = model.generate(**enc, num_beams=4, max_new_tokens=128)
            out += tok.batch_decode(gen, skip_special_tokens=True)
    return out


def run_marian(train, val, test, epochs):
    from transformers import MarianMTModel, MarianTokenizer

    seed_everything()
    tok = MarianTokenizer.from_pretrained(MARIAN)
    model = MarianMTModel.from_pretrained(MARIAN)
    srcs = [s for s, _, _ in test]

    zero_shot = marian_translate(model, tok, srcs)
    print(f"  [Marian zero-shot] test chrF {chrf(zero_shot, test):.2f}")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    best, best_state, history = chrf(marian_translate(model, tok, [s for s, _, _ in val]), val), None, []
    history.append({"epoch": 0, "val_chrf": round(best, 2)})
    for epoch in range(1, epochs + 1):
        model.train()
        rows = train[:]
        random.shuffle(rows)
        t0, total, steps = time.time(), 0.0, 0
        for i in range(0, len(rows), 16):
            chunk = rows[i:i + 16]
            enc = tok([s for s, _, _ in chunk], text_target=[t for _, t, _ in chunk],
                      return_tensors="pt", padding=True, truncation=True, max_length=128)
            enc["labels"][enc["labels"] == tok.pad_token_id] = -100
            loss = model(**enc).loss
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total, steps = total + loss.item(), steps + 1
        val_chrf = chrf(marian_translate(model, tok, [s for s, _, _ in val]), val)
        history.append({"epoch": epoch, "train_loss": round(total / steps, 4), "val_chrf": round(val_chrf, 2)})
        print(f"  [Marian FT] epoch {epoch}  loss {total / steps:.3f}  val chrF {val_chrf:5.2f}  ({time.time() - t0:.0f}s)")
        if val_chrf > best:
            best, best_state = val_chrf, copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    return zero_shot, marian_translate(model, tok, srcs), history


# ───────────────────────────── main ─────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny subset, 1 epoch each (smoke test)")
    ap.add_argument("--skip", nargs="*", default=[], choices=["gru", "arabert", "marian"])
    args = ap.parse_args()
    q = args.quick
    torch.set_num_threads(max(1, torch.get_num_threads()))

    train, val, test = make_splits(quick=q)
    counts = {name: dict(Counter(d for _, _, d in rows)) for name, rows in [("train", train), ("val", val), ("test", test)]}
    print(f"  train {len(train)} · val {len(val)} · test {len(test)}")
    print(f"  {counts}")

    results = {"data": {"source": "Tatoeba Challenge ara-eng dev/test (dialect-labelled rows only)", "counts": counts},
               "systems": {}, "training_curves": {}}
    hyps = {}
    t_start = time.time()

    if "gru" not in args.skip:
        hyps["gru_scratch"], results["training_curves"]["gru_scratch"] = run_gru(train, val, test, 1 if q else 15)
    if "arabert" not in args.skip:
        hyps["arabert_gru"], results["training_curves"]["arabert_gru"] = run_arabert(train, val, test, 1 if q else 3)
    if "marian" not in args.skip:
        hyps["marian_zero_shot"], hyps["marian_finetuned"], results["training_curves"]["marian_finetuned"] = \
            run_marian(train, val, test, 1 if q else 5)

    for name, h in hyps.items():
        results["systems"][name] = score(h, test)
    results["runtime_minutes"] = round((time.time() - t_start) / 60, 1)

    RESULTS_DIR.mkdir(exist_ok=True)
    suffix = "-quick" if q else ""
    (RESULTS_DIR / f"metrics{suffix}.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(RESULTS_DIR / f"test_translations{suffix}.tsv", "w", encoding="utf-8") as f:
        f.write("\t".join(["dialect", "source", "reference", *hyps.keys()]) + "\n")
        for i, (s, t, d) in enumerate(test):
            f.write("\t".join([d, s, t, *(hyps[k][i] for k in hyps)]) + "\n")

    print("\n  TEST RESULTS (held-out)")
    print(f"  {'system':<20}{'BLEU':>8}{'chrF':>8}")
    for name, r in results["systems"].items():
        print(f"  {name:<20}{r['bleu']:>8.2f}{r['chrf']:>8.2f}")


if __name__ == "__main__":
    main()
