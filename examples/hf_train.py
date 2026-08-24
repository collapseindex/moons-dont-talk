"""A tiny, fully offline Hugging Face Trainer job wired to mdt.

No downloads: a 2-layer GPT-2 is built from config with random weights and a
BPE tokenizer is trained on the example data. Everything else is the real
transformers Trainer, which is the point: this is the adapter's live test.

    python examples/make_data.py
    mdt gate -c examples/mdt_hf.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import (
    DataCollatorForLanguageModeling,
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
)

from moons_dont_talk.adapters.hf import MDTCallback, apply_directives

VOCAB_SIZE = 512
MAX_LEN = 32
N_LAYER, N_HEAD, N_EMBD = 2, 2, 64


def read_texts(path: Path) -> list[str]:
    out = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line)["text"])
    return out


def build_tokenizer(texts: list[str]) -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=["[UNK]", "[PAD]"])
    tok.train_from_iterator(texts, trainer)
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]")


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, texts, tokenizer):
        self.enc = tokenizer(texts, truncation=True, max_length=MAX_LEN, padding="max_length")

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        return {k: torch.tensor(v[i]) for k, v in self.enc.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--output-dir", default="runs/hf")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--model", default=None, help="HF hub id to fine-tune instead of the tiny random GPT-2 (downloads)")
    args = ap.parse_args(argv)

    texts = read_texts(Path(args.train))
    torch.manual_seed(0)
    if args.model:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.model)
    else:
        tokenizer = build_tokenizer(texts)
        config = GPT2Config(
            vocab_size=len(tokenizer), n_positions=MAX_LEN, n_layer=N_LAYER, n_head=N_HEAD, n_embd=N_EMBD,
            pad_token_id=tokenizer.pad_token_id,
        )
        model = GPT2LMHeadModel(config)

    targs = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=args.steps,
        per_device_train_batch_size=8,
        learning_rate=args.lr,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        use_cpu=not torch.cuda.is_available(),
        disable_tqdm=True,
        seed=0,
    )
    resume = apply_directives(targs)  # honors MDT_* when mdt is driving; no-op otherwise

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=TextDataset(texts, tokenizer),
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
        callbacks=[MDTCallback()],
    )
    trainer.train(resume_from_checkpoint=resume)
    return 0


if __name__ == "__main__":
    sys.exit(main())
