from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from datasets import load_from_disk
from torch.optim import AdamW
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from transformers import (
    BertConfig,
    BertForMaskedLM,
    BertTokenizerFast,
    DebertaV2Config,
    DebertaV2ForMaskedLM,
)

from common import ensure_dirs, load_config, log_line, set_seed


class MLMCollator:
    def __init__(self, tokenizer: BertTokenizerFast, probability: float):
        self.tokenizer = tokenizer
        self.probability = probability
        self.special_ids = {
            tokenizer.pad_token_id,
            tokenizer.cls_token_id,
            tokenizer.sep_token_id,
            tokenizer.mask_token_id,
        }

    def __call__(self, examples):
        values = [ex["input_ids"] for ex in examples]
        if isinstance(values[0], torch.Tensor):
            input_ids = torch.stack(values).long()
        else:
            input_ids = torch.tensor(values, dtype=torch.long)
        labels = input_ids.clone()
        probability_matrix = torch.full(labels.shape, self.probability)
        special_mask = torch.zeros(labels.shape, dtype=torch.bool)
        for special_id in self.special_ids:
            special_mask |= input_ids.eq(special_id)
        probability_matrix.masked_fill_(special_mask, 0.0)

        masked = torch.bernoulli(probability_matrix).bool()
        labels[~masked] = -100

        replace_mask = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked
        input_ids[replace_mask] = self.tokenizer.mask_token_id

        random_mask = (
            torch.bernoulli(torch.full(labels.shape, 0.5)).bool()
            & masked
            & ~replace_mask
        )
        random_words = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)
        input_ids[random_mask] = random_words[random_mask]

        attention_mask = torch.ones_like(input_ids)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


class SpanMLMCollator(MLMCollator):
    def __init__(self, tokenizer: BertTokenizerFast, probability: float, mean_span: float, max_span: int):
        super().__init__(tokenizer, probability)
        self.mean_span = max(1.0, mean_span)
        self.max_span = max(1, max_span)

    def _sample_span_len(self) -> int:
        # Geometric lengths with a small cap, close to span masking used in compact MLM recipes.
        p = 1.0 / self.mean_span
        length = 1
        while length < self.max_span and torch.rand(()) > p:
            length += 1
        return length

    def __call__(self, examples):
        values = [ex["input_ids"] for ex in examples]
        if isinstance(values[0], torch.Tensor):
            input_ids = torch.stack(values).long()
        else:
            input_ids = torch.tensor(values, dtype=torch.long)
        labels = input_ids.clone()
        masked = torch.zeros(labels.shape, dtype=torch.bool)
        special_mask = torch.zeros(labels.shape, dtype=torch.bool)
        for special_id in self.special_ids:
            special_mask |= input_ids.eq(special_id)

        for row in range(input_ids.size(0)):
            candidates = (~special_mask[row]).nonzero(as_tuple=False).flatten()
            if candidates.numel() == 0:
                continue
            target = max(1, int(round(candidates.numel() * self.probability)))
            attempts = 0
            while int(masked[row].sum()) < target and attempts < target * 10:
                attempts += 1
                start = int(candidates[torch.randint(candidates.numel(), (1,))])
                span_len = self._sample_span_len()
                end = min(input_ids.size(1), start + span_len)
                span_positions = torch.arange(start, end)
                span_positions = span_positions[~special_mask[row, span_positions]]
                if span_positions.numel() == 0:
                    continue
                masked[row, span_positions] = True

        labels[~masked] = -100

        replace_mask = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked
        input_ids[replace_mask] = self.tokenizer.mask_token_id

        random_mask = (
            torch.bernoulli(torch.full(labels.shape, 0.5)).bool()
            & masked
            & ~replace_mask
        )
        random_words = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)
        input_ids[random_mask] = random_words[random_mask]

        attention_mask = torch.ones_like(input_ids)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


class WholeWordNgramCollator(MLMCollator):
    def __init__(
        self,
        tokenizer: BertTokenizerFast,
        probability: float,
        max_ngram: int,
        token_mask_mix: float,
    ):
        super().__init__(tokenizer, probability)
        self.max_ngram = max(1, max_ngram)
        self.token_mask_mix = min(1.0, max(0.0, token_mask_mix))

    def __call__(self, examples):
        values = [ex["input_ids"] for ex in examples]
        words = [ex.get("word_ids") for ex in examples]
        if isinstance(values[0], torch.Tensor):
            input_ids = torch.stack(values).long()
        else:
            input_ids = torch.tensor(values, dtype=torch.long)
        if words[0] is None:
            return super().__call__(examples)
        if isinstance(words[0], torch.Tensor):
            word_ids = torch.stack(words).long()
        else:
            word_ids = torch.tensor(words, dtype=torch.long)

        labels = input_ids.clone()
        masked = torch.zeros(labels.shape, dtype=torch.bool)
        special_mask = torch.zeros(labels.shape, dtype=torch.bool)
        for special_id in self.special_ids:
            special_mask |= input_ids.eq(special_id)

        for row in range(input_ids.size(0)):
            candidates = (~special_mask[row]).nonzero(as_tuple=False).flatten()
            if candidates.numel() == 0:
                continue
            target = max(1, int(round(candidates.numel() * self.probability)))
            if torch.rand(()) < self.token_mask_mix:
                probability_matrix = torch.full((input_ids.size(1),), self.probability)
                probability_matrix.masked_fill_(special_mask[row], 0.0)
                masked[row] = torch.bernoulli(probability_matrix).bool()
                continue

            segments = []
            prev = None
            current = []
            for pos, wid in enumerate(word_ids[row].tolist()):
                if wid < 0 or special_mask[row, pos]:
                    if current:
                        segments.append(current)
                        current = []
                    prev = None
                    continue
                if wid != prev and current:
                    segments.append(current)
                    current = []
                current.append(pos)
                prev = wid
            if current:
                segments.append(current)
            if not segments:
                continue

            attempts = 0
            while int(masked[row].sum()) < target and attempts < target * 10:
                attempts += 1
                start_idx = int(torch.randint(len(segments), (1,)))
                ngram = int(torch.randint(1, self.max_ngram + 1, (1,)))
                chosen_segments = segments[start_idx : start_idx + ngram]
                if not chosen_segments:
                    continue
                selected = torch.zeros(input_ids.size(1), dtype=torch.bool)
                for segment in chosen_segments:
                    selected[segment] = True
                masked[row] |= selected

        labels[~masked] = -100

        replace_mask = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked
        input_ids[replace_mask] = self.tokenizer.mask_token_id

        random_mask = (
            torch.bernoulli(torch.full(labels.shape, 0.5)).bool()
            & masked
            & ~replace_mask
        )
        random_words = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)
        input_ids[random_mask] = random_words[random_mask]

        attention_mask = torch.ones_like(input_ids)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def make_optimizer(model, lr: float, weight_decay: float):
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.endswith("bias") or "LayerNorm.weight" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    return AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def lr_at_step(step: int, max_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, loader, device, eval_batches: int, dtype) -> float:
    model.eval()
    losses = []
    for idx, batch in enumerate(loader):
        if idx >= eval_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=device.type == "cuda"):
            out = model(**batch)
        losses.append(float(out.loss.detach().cpu()))
    model.train()
    return sum(losses) / max(1, len(losses))


def save_checkpoint(model, tokenizer, out_dir: Path, step: int) -> None:
    ckpt = out_dir / f"step-{step:06d}"
    ckpt.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt, safe_serialization=True)
    tokenizer.save_pretrained(ckpt)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--aux_fraction", type=float, default=None, help="override training.aux_fraction")
    parser.add_argument("--ckpt_suffix", default="", help="suffix appended to checkpoint_dir/log_file (for probe runs)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.aux_fraction is not None:
        cfg["training"]["aux_fraction"] = args.aux_fraction
    if args.ckpt_suffix:
        cfg["paths"]["checkpoint_dir"] = cfg["paths"]["checkpoint_dir"] + args.ckpt_suffix
        lf = cfg["paths"]["log_file"]
        cfg["paths"]["log_file"] = lf.replace(".log", f"{args.ckpt_suffix}.log") if lf.endswith(".log") else lf + args.ckpt_suffix
    ensure_dirs(cfg)
    set_seed(int(cfg["project"]["seed"]))
    torch.set_float32_matmul_precision("high")

    tr_cfg = cfg["training"]
    device = torch.device("cuda" if tr_cfg["device"] == "cuda" and torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if tr_cfg["dtype"] == "bfloat16" else torch.float16
    log_path = cfg["paths"]["log_file"]

    tokenizer = BertTokenizerFast.from_pretrained(cfg["paths"]["tokenizer_dir"])
    model_type = cfg.get("model_type") or cfg.get("model", {}).get("model_type", "bert")
    model_params = dict(cfg["model"])
    model_params.pop("model_type", None)
    if model_type == "deberta_v2":
        model_cfg = DebertaV2Config(**model_params)
    elif model_type == "bert":
        model_cfg = BertConfig(**model_params)
    else:
        raise ValueError(f"unsupported model_type={model_type}")
    model_cfg.vocab_size = len(tokenizer)
    if args.resume:
        model = DebertaV2ForMaskedLM.from_pretrained(args.resume) if model_type == "deberta_v2" else BertForMaskedLM.from_pretrained(args.resume)
    else:
        model = DebertaV2ForMaskedLM(model_cfg) if model_type == "deberta_v2" else BertForMaskedLM(model_cfg)
    model.to(device)

    params = sum(p.numel() for p in model.parameters())
    log_line(log_path, f"device={device} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    log_line(log_path, f"params={params:,} tokenizer={len(tokenizer):,}")

    ds = load_from_disk(cfg["paths"]["tokenized_dir"])
    train_ds = ds["train"].with_format("torch")
    eval_ds = ds["test"].with_format("torch")
    if tr_cfg.get("masking_strategy", "token") == "wwm_ngram":
        collator = WholeWordNgramCollator(
            tokenizer,
            float(tr_cfg["mlm_probability"]),
            int(tr_cfg.get("max_ngram", 3)),
            float(tr_cfg.get("token_mask_mix", 0.2)),
        )
    elif tr_cfg.get("masking_strategy", "token") == "span":
        collator = SpanMLMCollator(
            tokenizer,
            float(tr_cfg["mlm_probability"]),
            float(tr_cfg.get("mean_span_length", 3.0)),
            int(tr_cfg.get("max_span_length", 10)),
        )
    else:
        collator = MLMCollator(tokenizer, float(tr_cfg["mlm_probability"]))
    batch_size = args.batch_size or int(tr_cfg["batch_size"])
    aux_dir = cfg["paths"].get("aux_tokenized_dir")
    aux_fraction = float(tr_cfg.get("aux_fraction", 0.0))
    if aux_dir and aux_fraction > 0.0:
        aux_ds = load_from_disk(aux_dir)["train"].with_format("torch")
        n_nat, n_aux = len(train_ds), len(aux_ds)
        combined = ConcatDataset([train_ds, aux_ds])
        w_nat = (1.0 - aux_fraction) / max(1, n_nat)
        w_aux = aux_fraction / max(1, n_aux)
        weights = torch.tensor([w_nat] * n_nat + [w_aux] * n_aux, dtype=torch.double)
        num_samples = int(n_nat / max(1e-6, 1.0 - aux_fraction))
        sampler = WeightedRandomSampler(weights, num_samples=num_samples, replacement=True)
        train_loader = DataLoader(
            combined,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=int(tr_cfg["dataloader_workers"]),
            pin_memory=device.type == "cuda",
            collate_fn=collator,
            drop_last=True,
        )
        log_line(
            log_path,
            f"aux_sampling: natural={n_nat} aux={n_aux} aux_fraction={aux_fraction} "
            f"samples_per_epoch={num_samples}",
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=int(tr_cfg["dataloader_workers"]),
            pin_memory=device.type == "cuda",
            collate_fn=collator,
            drop_last=True,
        )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(tr_cfg["dataloader_workers"]),
        pin_memory=device.type == "cuda",
        collate_fn=collator,
        drop_last=False,
    )

    optimizer = make_optimizer(model, float(tr_cfg["learning_rate"]), float(tr_cfg["weight_decay"]))
    grad_accum = int(tr_cfg["gradient_accumulation_steps"])
    steps_per_epoch = max(1, len(train_loader) // grad_accum)
    num_epochs = tr_cfg.get("num_epochs", None)
    if args.max_steps:
        max_steps = args.max_steps
    elif num_epochs is not None:
        max_steps = int(num_epochs) * steps_per_epoch
    else:
        max_steps = int(tr_cfg["max_steps"])
    log_every = int(tr_cfg["log_every"])
    save_every = int(tr_cfg["save_every"])
    eval_every = int(tr_cfg["eval_every"])
    lr_schedule_steps = int(tr_cfg.get("lr_schedule_steps", max_steps))
    log_line(
        log_path,
        f"steps_per_epoch={steps_per_epoch} num_epochs={num_epochs} "
        f"max_steps={max_steps} (eff_batch={batch_size * grad_accum})",
    )
    global_step = 0
    running_loss = 0.0
    seen_batches = 0
    epoch = 0
    started = time.time()
    model.train()

    while global_step < max_steps:
        for batch in train_loader:
            lr = lr_at_step(
                global_step,
                lr_schedule_steps,
                int(tr_cfg["warmup_steps"]),
                float(tr_cfg["learning_rate"]),
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=device.type == "cuda"):
                out = model(**batch)
                loss = out.loss / grad_accum
            if not torch.isfinite(loss):
                log_line(log_path, f"nonfinite loss at step={global_step} raw_loss={float(out.loss.detach().cpu())}")
                save_checkpoint(model, tokenizer, Path(cfg["paths"]["checkpoint_dir"]), global_step)
                return
            loss.backward()
            running_loss += float(out.loss.detach().cpu())
            seen_batches += 1

            if seen_batches % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr_cfg["max_grad_norm"]))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % log_every == 0:
                    elapsed = time.time() - started
                    log_line(
                        log_path,
                        f"step={global_step} loss={running_loss / max(1, log_every * grad_accum):.4f} "
                        f"lr={lr:.6g} elapsed_min={elapsed / 60:.1f}",
                    )
                    running_loss = 0.0

                if global_step % eval_every == 0:
                    eval_loss = evaluate(
                        model,
                        eval_loader,
                        device,
                        int(tr_cfg["eval_batches"]),
                        dtype,
                    )
                    log_line(log_path, f"eval step={global_step} loss={eval_loss:.4f}")

                if global_step % save_every == 0:
                    save_checkpoint(model, tokenizer, Path(cfg["paths"]["checkpoint_dir"]), global_step)
                    log_line(log_path, f"saved step={global_step}")

                if global_step >= max_steps:
                    break

        epoch += 1
        eval_loss = evaluate(model, eval_loader, device, int(tr_cfg["eval_batches"]), dtype)
        save_checkpoint(model, tokenizer, Path(cfg["paths"]["checkpoint_dir"]), global_step)
        log_line(
            log_path,
            f"epoch={epoch} done step={global_step}/{max_steps} "
            f"eval_loss={eval_loss:.4f} saved",
        )

    save_checkpoint(model, tokenizer, Path(cfg["paths"]["checkpoint_dir"]), global_step)
    log_line(log_path, f"done epochs={epoch} step={global_step}")


if __name__ == "__main__":
    main()
