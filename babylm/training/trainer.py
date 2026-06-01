import logging
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from babylm.models.babybert import BabyBERT
from babylm.models.config import BabyBERTConfig
from babylm.data.tokenizer import CharTokenizer
from babylm.data.dataset import MLMDataset
from babylm.training.optimizer import create_optimizer_and_scheduler
from babylm.training.checkpoint import save_checkpoint

log = logging.getLogger(__name__)


class Trainer:
    def __init__(self, config: dict):
        self.args = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.n_gpu = torch.cuda.device_count()
        log.info(f"Device: {self.device}, GPUs: {self.n_gpu}")

    def setup(self):
        args = self.args
        self.tokenizer = CharTokenizer(args['char_info'])

        self.dataset = MLMDataset(args['corpus'], self.tokenizer,
                                  max_len=args.get('max_len', 64),
                                  mlm_prob=args.get('mlm_prob', 0.15))

        val_size = min(2000, len(self.dataset) // 10)
        train_size = len(self.dataset) - val_size
        self.train_ds, self.val_ds = torch.utils.data.random_split(
            self.dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(42))
        log.info(f"Train: {len(self.train_ds)}  Val: {len(self.val_ds)}")

        batch_size = args.get('batch_size', 256)
        self.train_loader = DataLoader(self.train_ds, batch_size=batch_size,
                                       shuffle=True, num_workers=4, pin_memory=True)
        self.val_loader = DataLoader(self.val_ds, batch_size=batch_size,
                                     shuffle=False, num_workers=2, pin_memory=True)

        cfg = BabyBERTConfig(
            vocab_size=self.tokenizer.vocab_size,
            n_initial=self.tokenizer.n_initial,
            n_final=self.tokenizer.n_final,
            n_tone=self.tokenizer.n_tone,
            n_comp=self.tokenizer.n_comp,
            n_struct=self.tokenizer.n_struct,
            hidden_size=args.get('hidden_size', 256),
            num_layers=args.get('num_layers', 4),
            num_heads=args.get('num_heads', 4),
            ffn_size=args.get('ffn_size', 1024),
            max_len=args.get('max_len', 64),
            dropout=args.get('dropout', 0.1),
            pad_id=self.tokenizer.pad_id,
            unk_id=self.tokenizer.unk_id,
        )
        log.info("Using unk_token_id from tokenizer token2id['[UNK]']: %d", self.tokenizer.unk_id)
        self.model = BabyBERT(cfg)
        log.info(f"Parameters: {self.model.num_parameters():,}")

        if self.n_gpu > 1:
            self.model = nn.DataParallel(self.model)
        self.model = self.model.to(self.device)

        total_steps = (args.get('max_steps')
                       or len(self.train_loader) * args.get('epochs', 30))
        self.optimizer, self.scheduler = create_optimizer_and_scheduler(
            self.model, args.get('lr', 5e-4), args.get('weight_decay', 0.01), total_steps)

        self.output_dir = Path(args.get('output_dir', './outputs/checkpoints'))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        cfg.save(str(self.output_dir / 'config.json'))
        self.tokenizer.save(str(self.output_dir / 'tokenizer.json'))

    def train(self):
        args = self.args
        epochs = args.get('epochs', 30)
        max_steps = args.get('max_steps')
        log_every = args.get('log_every', 50)
        lambda_tlm = args.get('lambda_tlm', 0.3)

        log.info("Starting training...")
        global_step = 0
        best_val_loss = float('inf')

        for epoch in range(epochs):
            self.model.train()
            total_loss = total_mlm = total_tlm = 0.0
            n_batches = 0

            for batch in self.train_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                out_dict = self.model(
                    input_ids=batch['input_ids'],
                    initial_ids=batch['initial_ids'],
                    final_ids=batch['final_ids'],
                    tone_ids=batch['tone_ids'],
                    radical_ids=batch['radical_ids'],
                    phonetic_ids=batch['phonetic_ids'],
                    struct_ids=batch['struct_ids'],
                    mlm_labels=batch['mlm_labels'],
                    tlm_initial_labels=batch['tlm_initial_labels'],
                    tlm_final_labels=batch['tlm_final_labels'],
                    tlm_tone_labels=batch['tlm_tone_labels'],
                    lambda_tlm=lambda_tlm,
                )
                loss = out_dict['loss']
                if self.n_gpu > 1:
                    loss = loss.mean()

                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()

                total_loss += loss.item()
                total_mlm += out_dict['mlm_loss'].mean().item()
                total_tlm += out_dict['tlm_loss'].mean().item()
                n_batches += 1
                global_step += 1

                if global_step % log_every == 0:
                    log.info(
                        f"step {global_step:>5} | ep {epoch+1} | "
                        f"loss={total_loss/n_batches:.4f} "
                        f"mlm={total_mlm/n_batches:.4f} "
                        f"tlm={total_tlm/n_batches:.4f} | "
                        f"lr={self.scheduler.get_last_lr()[0]:.2e}")

                if max_steps and global_step >= max_steps:
                    break

            val_loss = self._validate()
            log.info(f"epoch {epoch+1} | val_loss={val_loss:.4f} | ppl={math.exp(val_loss):.2f}")

            m = self.model.module if hasattr(self.model, 'module') else self.model
            save_checkpoint(m, self.optimizer, self.scheduler,
                            global_step, val_loss, m.cfg,
                            str(self.output_dir), f'epoch{epoch+1:02d}')
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(m, self.optimizer, self.scheduler,
                                global_step, val_loss, m.cfg,
                                str(self.output_dir), 'best')
                log.info("  best checkpoint saved")

            if max_steps and global_step >= max_steps:
                break

        log.info(f"Training finished. best_val_loss={best_val_loss:.4f}")

    def _validate(self):
        self.model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in self.val_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                out_dict = self.model(
                    input_ids=batch['input_ids'],
                    initial_ids=batch['initial_ids'],
                    final_ids=batch['final_ids'],
                    tone_ids=batch['tone_ids'],
                    radical_ids=batch['radical_ids'],
                    phonetic_ids=batch['phonetic_ids'],
                    struct_ids=batch['struct_ids'],
                    mlm_labels=batch['mlm_labels'],
                    lambda_tlm=0.0,
                )
                val_loss += out_dict['mlm_loss'].mean().item()
        return val_loss / len(self.val_loader)
