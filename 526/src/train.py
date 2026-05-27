"""
Chinese BabyLM — 训练脚本（字音字形版）
=========================================
只用 train_all.txt（结构句+拼音句+关系句），不需要主语料。

用法：
    # 调试
    python train.py --char_info char_info.json --corpus train_all.txt \
                    --output_dir ./checkpoints_debug \
                    --batch_size 64 --max_steps 300 --gpus 0

    # 正式训练（双卡）
    python train.py --char_info char_info.json --corpus train_all.txt \
                    --output_dir ./checkpoints \
                    --batch_size 512 --epochs 30 --gpus 0,1
"""

import os, json, math, random, argparse, logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s [%(levelname)s] %(message)s',
                    datefmt='%H:%M:%S')
log = logging.getLogger(__name__)

SPECIAL_TOKENS = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']
PUNCT = list('，。！？、；：""''（）【】《》…—～·')
STRUCT_TYPES = ['原子','左右','上下','左中右','上中下','包围',
                '上三包围','下三包围','左三包围','左上包围',
                '右上包围','左下包围','交叉','未知']

# ══════════════════════════════════════════════
# Tokenizer
# ══════════════════════════════════════════════

class CharTokenizer:
    def __init__(self, char_info_path: str):
        with open(char_info_path, encoding='utf-8') as f:
            data = json.load(f)
        self.char_info: Dict = data['chars']
        self.comp_vocab: List[str] = data['comp_vocab']

        hanzi_list = list(self.char_info.keys())
        all_tokens = SPECIAL_TOKENS + hanzi_list + PUNCT
        seen, unique = set(), []
        for t in all_tokens:
            if t not in seen:
                seen.add(t); unique.append(t)
        self.token2id = {t: i for i, t in enumerate(unique)}
        self.id2token = {i: t for t, i in self.token2id.items()}
        self.vocab_size = len(unique)

        self.pad_id  = self.token2id['[PAD]']
        self.unk_id  = self.token2id['[UNK]']
        self.cls_id  = self.token2id['[CLS]']
        self.sep_id  = self.token2id['[SEP]']
        self.mask_id = self.token2id['[MASK]']

        all_initials = sorted(set(v['initial'] for v in self.char_info.values()))
        self.initial2id = {s: i for i, s in enumerate(all_initials)}
        self.n_initial = len(all_initials)

        all_finals = sorted(set(v['final'] for v in self.char_info.values()))
        self.final2id = {s: i for i, s in enumerate(all_finals)}
        self.n_final = len(all_finals)

        self.tone2id = {'0':0,'1':1,'2':2,'3':3,'4':4}
        self.n_tone = 5

        comp_tokens = ['[UNK_COMP]'] + self.comp_vocab
        self.comp2id = {c: i for i, c in enumerate(comp_tokens)}
        self.n_comp = len(comp_tokens)

        self.struct2id = {s: i for i, s in enumerate(STRUCT_TYPES)}
        self.n_struct = len(STRUCT_TYPES)

        log.info(f"词表: {self.vocab_size} | 声母:{self.n_initial} "
                 f"韵母:{self.n_final} 部件:{self.n_comp} 结构:{self.n_struct}")

    def encode(self, text: str) -> List[int]:
        return [self.token2id.get(ch, self.unk_id) for ch in text]

    def get_pinyin_ids(self, char: str) -> Tuple[int, int, int]:
        info = self.char_info.get(char)
        if info is None:
            return 0, 0, 0
        return (self.initial2id.get(info['initial'], 0),
                self.final2id.get(info['final'], 0),
                self.tone2id.get(info['tone'], 0))

    def get_struct_ids(self, char: str) -> Tuple[int, int, int]:
        info = self.char_info.get(char)
        if info is None:
            return 0, 0, 0
        return (self.comp2id.get(info.get('radical', ''), 0),
                self.comp2id.get(info.get('phonetic', ''), 0),
                self.struct2id.get(info.get('struct', '未知'), self.struct2id['未知']))

    def save(self, path: str):
        obj = {'token2id': self.token2id, 'initial2id': self.initial2id,
               'final2id': self.final2id, 'comp2id': self.comp2id,
               'struct2id': self.struct2id}
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(obj, f, ensure_ascii=False)

# ══════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════

class MLMDataset(Dataset):
    def __init__(self, corpus_path: str, tokenizer: CharTokenizer,
                 max_len: int = 64, mlm_prob: float = 0.15):
        self.tok = tokenizer
        self.max_len = max_len
        self.mlm_prob = mlm_prob

        self.sentences = []
        with open(corpus_path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    self.sentences.append(line)
        log.info(f"语料: {len(self.sentences)} 句")

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.sentences[idx]
        tok = self.tok

        char_ids = tok.encode(text)[: self.max_len - 2]
        chars    = list(text)[: self.max_len - 2]

        input_ids = [tok.cls_id] + char_ids + [tok.sep_id]
        chars     = ['[CLS]']   + chars     + ['[SEP]']
        L = len(input_ids)

        # 拼音 ids
        initial_ids, final_ids, tone_ids = [0], [0], [0]
        for ch in chars[1:-1]:
            i, f, t = tok.get_pinyin_ids(ch)
            initial_ids.append(i); final_ids.append(f); tone_ids.append(t)
        initial_ids.append(0); final_ids.append(0); tone_ids.append(0)

        # 部件 ids
        radical_ids, phonetic_ids, struct_ids = [0], [0], [0]
        for ch in chars[1:-1]:
            r, p, s = tok.get_struct_ids(ch)
            radical_ids.append(r); phonetic_ids.append(p); struct_ids.append(s)
        radical_ids.append(0); phonetic_ids.append(0); struct_ids.append(0)

        # MLM masking
        input_ids_masked = input_ids[:]
        mlm_labels = [-100] * L
        for i in range(1, L - 1):
            if random.random() < self.mlm_prob:
                mlm_labels[i] = input_ids[i]
                r = random.random()
                if r < 0.8:
                    input_ids_masked[i] = tok.mask_id
                elif r < 0.9:
                    input_ids_masked[i] = random.randint(5, tok.vocab_size - 1)

        # padding
        pad_len = self.max_len - L
        def pad(lst, val=0):
            return lst + [val] * pad_len

        return {
            'input_ids':    torch.tensor(pad(input_ids_masked), dtype=torch.long),
            'mlm_labels':   torch.tensor(pad(mlm_labels, -100), dtype=torch.long),
            'initial_ids':  torch.tensor(pad(initial_ids),  dtype=torch.long),
            'final_ids':    torch.tensor(pad(final_ids),    dtype=torch.long),
            'tone_ids':     torch.tensor(pad(tone_ids),     dtype=torch.long),
            'radical_ids':  torch.tensor(pad(radical_ids),  dtype=torch.long),
            'phonetic_ids': torch.tensor(pad(phonetic_ids), dtype=torch.long),
            'struct_ids':   torch.tensor(pad(struct_ids),   dtype=torch.long),
            'tlm_initial_labels': torch.tensor(
                [initial_ids[i] if mlm_labels[i] != -100 else -100
                 for i in range(L)] + [-100]*pad_len, dtype=torch.long),
            'tlm_final_labels': torch.tensor(
                [final_ids[i] if mlm_labels[i] != -100 else -100
                 for i in range(L)] + [-100]*pad_len, dtype=torch.long),
            'tlm_tone_labels': torch.tensor(
                [tone_ids[i] if mlm_labels[i] != -100 else -100
                 for i in range(L)] + [-100]*pad_len, dtype=torch.long),
        }

# ══════════════════════════════════════════════
# 模型
# ══════════════════════════════════════════════

class BabyBERTConfig:
    def __init__(self, **kwargs):
        self.vocab_size       = kwargs.get('vocab_size', 11200)
        self.n_initial        = kwargs.get('n_initial', 25)
        self.n_final          = kwargs.get('n_final', 38)
        self.n_tone           = kwargs.get('n_tone', 5)
        self.n_comp           = kwargs.get('n_comp', 2006)
        self.n_struct         = kwargs.get('n_struct', 14)
        self.hidden_size      = kwargs.get('hidden_size', 256)
        self.num_layers       = kwargs.get('num_layers', 4)
        self.num_heads        = kwargs.get('num_heads', 4)
        self.ffn_size         = kwargs.get('ffn_size', 1024)
        self.max_len          = kwargs.get('max_len', 64)
        self.dropout          = kwargs.get('dropout', 0.1)
        self.pinyin_embed_dim = kwargs.get('pinyin_embed_dim', 64)
        self.struct_embed_dim = kwargs.get('struct_embed_dim', 32)
        self.pad_id           = kwargs.get('pad_id', 0)

    def save(self, path):
        with open(path, 'w') as f:
            json.dump(self.__dict__, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))


class AugmentedEmbedding(nn.Module):
    def __init__(self, cfg: BabyBERTConfig):
        super().__init__()
        self.char_emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_id)
        self.pos_emb  = nn.Embedding(cfg.max_len, cfg.hidden_size)

        d = cfg.pinyin_embed_dim
        self.initial_emb = nn.Embedding(cfg.n_initial, d)
        self.final_emb   = nn.Embedding(cfg.n_final,   d)
        self.tone_emb    = nn.Embedding(cfg.n_tone,    d)
        self.pinyin_proj = nn.Linear(d * 3, cfg.hidden_size, bias=False)

        s = cfg.struct_embed_dim
        self.radical_emb  = nn.Embedding(cfg.n_comp,   s)
        self.phonetic_emb = nn.Embedding(cfg.n_comp,   s)
        self.struct_emb   = nn.Embedding(cfg.n_struct,  s)
        self.struct_proj  = nn.Linear(s * 3, cfg.hidden_size, bias=False)

        self.norm    = nn.LayerNorm(cfg.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(cfg.dropout)

        for emb in [self.char_emb, self.pos_emb, self.initial_emb,
                    self.final_emb, self.tone_emb, self.radical_emb,
                    self.phonetic_emb, self.struct_emb]:
            nn.init.normal_(emb.weight, std=0.02)

    def forward(self, input_ids, initial_ids, final_ids, tone_ids,
                radical_ids, phonetic_ids, struct_ids):
        B, L = input_ids.shape
        pos = torch.arange(L, device=input_ids.device).unsqueeze(0)
        x = self.char_emb(input_ids) + self.pos_emb(pos)
        py = torch.cat([self.initial_emb(initial_ids),
                        self.final_emb(final_ids),
                        self.tone_emb(tone_ids)], dim=-1)
        x = x + self.pinyin_proj(py)
        st = torch.cat([self.radical_emb(radical_ids),
                        self.phonetic_emb(phonetic_ids),
                        self.struct_emb(struct_ids)], dim=-1)
        x = x + self.struct_proj(st)
        return self.dropout(self.norm(x))


class EncoderLayer(nn.Module):
    def __init__(self, cfg: BabyBERTConfig):
        super().__init__()
        H, nh = cfg.hidden_size, cfg.num_heads
        self.q = nn.Linear(H, H); self.k = nn.Linear(H, H); self.v = nn.Linear(H, H)
        self.out = nn.Linear(H, H)
        self.ff1 = nn.Linear(H, cfg.ffn_size)
        self.ff2 = nn.Linear(cfg.ffn_size, H)
        self.norm1 = nn.LayerNorm(H, eps=1e-12)
        self.norm2 = nn.LayerNorm(H, eps=1e-12)
        self.drop  = nn.Dropout(cfg.dropout)
        self.nh = nh; self.hd = H // nh
        self.scale = math.sqrt(self.hd)

    def forward(self, x, mask=None):
        B, L, H = x.shape
        def split(t):
            return t.view(B, L, self.nh, self.hd).transpose(1, 2)
        Q, K, V = split(self.q(x)), split(self.k(x)), split(self.v(x))
        scores = torch.matmul(Q, K.transpose(-2,-1)) / self.scale
        if mask is not None:
            scores = scores + mask[:, None, None, :]
        attn = self.drop(F.softmax(scores, dim=-1))
        out = (attn @ V).transpose(1,2).contiguous().view(B, L, H)
        x = self.norm1(x + self.drop(self.out(out)))
        x = self.norm2(x + self.drop(self.ff2(self.drop(F.gelu(self.ff1(x))))))
        return x


class BabyBERT(nn.Module):
    def __init__(self, cfg: BabyBERTConfig):
        super().__init__()
        self.cfg = cfg
        self.embeddings = AugmentedEmbedding(cfg)
        self.layers = nn.ModuleList([EncoderLayer(cfg) for _ in range(cfg.num_layers)])

        self.mlm_dense = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.mlm_norm  = nn.LayerNorm(cfg.hidden_size, eps=1e-12)
        self.mlm_out   = nn.Linear(cfg.hidden_size, cfg.vocab_size)

        self.tlm_initial = nn.Linear(cfg.hidden_size, cfg.n_initial)
        self.tlm_final   = nn.Linear(cfg.hidden_size, cfg.n_final)
        self.tlm_tone    = nn.Linear(cfg.hidden_size, cfg.n_tone)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def get_mask(self, input_ids):
        return (input_ids == self.cfg.pad_id).float() * -10000.0

    def forward(self, input_ids, initial_ids, final_ids, tone_ids,
                radical_ids, phonetic_ids, struct_ids,
                mlm_labels=None,
                tlm_initial_labels=None, tlm_final_labels=None,
                tlm_tone_labels=None, lambda_tlm=0.3):

        x = self.embeddings(input_ids, initial_ids, final_ids, tone_ids,
                            radical_ids, phonetic_ids, struct_ids)
        mask = self.get_mask(input_ids)
        for layer in self.layers:
            x = layer(x, mask)

        h = self.mlm_norm(F.gelu(self.mlm_dense(x)))
        mlm_logits = self.mlm_out(h)

        mlm_loss = tlm_loss = torch.tensor(0.0, device=input_ids.device)

        if mlm_labels is not None:
            mlm_loss = F.cross_entropy(
                mlm_logits.view(-1, self.cfg.vocab_size),
                mlm_labels.view(-1), ignore_index=-100)

        if tlm_initial_labels is not None:
            l1 = F.cross_entropy(self.tlm_initial(x).view(-1, self.cfg.n_initial),
                                 tlm_initial_labels.view(-1), ignore_index=-100)
            l2 = F.cross_entropy(self.tlm_final(x).view(-1, self.cfg.n_final),
                                 tlm_final_labels.view(-1), ignore_index=-100)
            l3 = F.cross_entropy(self.tlm_tone(x).view(-1, self.cfg.n_tone),
                                 tlm_tone_labels.view(-1), ignore_index=-100)
            tlm_loss = (l1 + l2 + l3) / 3

        loss = mlm_loss + lambda_tlm * tlm_loss
        return {'loss': loss, 'mlm_loss': mlm_loss, 'tlm_loss': tlm_loss,
                'logits': mlm_logits}

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

# ══════════════════════════════════════════════
# 训练
# ══════════════════════════════════════════════

def train(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n_gpu = torch.cuda.device_count()
    log.info(f"设备: {device}，GPU 数量: {n_gpu}")

    tokenizer = CharTokenizer(args.char_info)

    dataset = MLMDataset(args.corpus, tokenizer,
                         max_len=args.max_len, mlm_prob=args.mlm_prob)

    val_size = min(2000, len(dataset) // 10)
    train_size = len(dataset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42))
    log.info(f"训练: {len(train_ds)}  验证: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=2, pin_memory=True)

    cfg = BabyBERTConfig(
        vocab_size=tokenizer.vocab_size, n_initial=tokenizer.n_initial,
        n_final=tokenizer.n_final, n_tone=tokenizer.n_tone,
        n_comp=tokenizer.n_comp, n_struct=tokenizer.n_struct,
        hidden_size=args.hidden_size, num_layers=args.num_layers,
        num_heads=args.num_heads, ffn_size=args.ffn_size,
        max_len=args.max_len, dropout=args.dropout, pad_id=tokenizer.pad_id,
    )
    model = BabyBERT(cfg)
    log.info(f"参数量: {model.num_parameters():,}")

    if n_gpu > 1:
        model = nn.DataParallel(model)
    model = model.to(device)

    no_decay = {'bias', 'LayerNorm.weight', 'norm.weight'}
    params = [
        {'params': [p for n,p in model.named_parameters()
                    if not any(nd in n for nd in no_decay)], 'weight_decay': args.weight_decay},
        {'params': [p for n,p in model.named_parameters()
                    if any(nd in n for nd in no_decay)], 'weight_decay': 0.0},
    ]
    optimizer = AdamW(params, lr=args.lr, betas=(0.9, 0.999), eps=1e-8)

    total_steps = args.max_steps if args.max_steps else len(train_loader) * args.epochs
    scheduler = OneCycleLR(optimizer, max_lr=args.lr, total_steps=total_steps,
                           pct_start=0.1, anneal_strategy='cos')

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(str(out / 'config.json'))
    tokenizer.save(str(out / 'tokenizer.json'))

    log.info("开始训练...")
    global_step = 0
    best_val_loss = float('inf')

    for epoch in range(args.epochs):
        model.train()
        total_loss = total_mlm = total_tlm = 0.0
        n_batches = 0

        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out_dict = model(
                input_ids=batch['input_ids'],
                initial_ids=batch['initial_ids'], final_ids=batch['final_ids'],
                tone_ids=batch['tone_ids'], radical_ids=batch['radical_ids'],
                phonetic_ids=batch['phonetic_ids'], struct_ids=batch['struct_ids'],
                mlm_labels=batch['mlm_labels'],
                tlm_initial_labels=batch['tlm_initial_labels'],
                tlm_final_labels=batch['tlm_final_labels'],
                tlm_tone_labels=batch['tlm_tone_labels'],
                lambda_tlm=args.lambda_tlm,
            )
            loss = out_dict['loss']
            if n_gpu > 1: loss = loss.mean()

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()

            total_loss += loss.item()
            total_mlm  += out_dict['mlm_loss'].mean().item()
            total_tlm  += out_dict['tlm_loss'].mean().item()
            n_batches += 1; global_step += 1

            if global_step % args.log_every == 0:
                log.info(f"step {global_step:>5} | ep {epoch+1} | "
                         f"loss={total_loss/n_batches:.4f} "
                         f"mlm={total_mlm/n_batches:.4f} "
                         f"tlm={total_tlm/n_batches:.4f} | "
                         f"lr={scheduler.get_last_lr()[0]:.2e}")

            if args.max_steps and global_step >= args.max_steps:
                break

        # 验证
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                out_dict = model(
                    input_ids=batch['input_ids'],
                    initial_ids=batch['initial_ids'], final_ids=batch['final_ids'],
                    tone_ids=batch['tone_ids'], radical_ids=batch['radical_ids'],
                    phonetic_ids=batch['phonetic_ids'], struct_ids=batch['struct_ids'],
                    mlm_labels=batch['mlm_labels'], lambda_tlm=0.0,
                )
                val_loss += out_dict['mlm_loss'].mean().item()
        val_loss /= len(val_loader)
        log.info(f"★ epoch {epoch+1} | val_loss={val_loss:.4f} | ppl={math.exp(val_loss):.2f}")

        m = model.module if hasattr(model, 'module') else model
        ckpt = {'model': m.state_dict(), 'step': global_step,
                'val_loss': val_loss, 'config': cfg.__dict__}
        torch.save(ckpt, out / f'epoch{epoch+1:02d}.pt')
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(ckpt, out / 'best.pt')
            log.info(f"  → best checkpoint saved")

        if args.max_steps and global_step >= args.max_steps:
            break

    log.info(f"完成。best val_loss={best_val_loss:.4f}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--char_info', required=True)
    p.add_argument('--corpus',    required=True, help='train_all.txt')
    # 模型
    p.add_argument('--hidden_size', type=int,   default=256)
    p.add_argument('--num_layers',  type=int,   default=4)
    p.add_argument('--num_heads',   type=int,   default=4)
    p.add_argument('--ffn_size',    type=int,   default=1024)
    p.add_argument('--max_len',     type=int,   default=64)
    p.add_argument('--dropout',     type=float, default=0.1)
    # 训练
    p.add_argument('--batch_size',   type=int,   default=256)
    p.add_argument('--epochs',       type=int,   default=30)
    p.add_argument('--max_steps',    type=int,   default=None)
    p.add_argument('--lr',           type=float, default=5e-4)
    p.add_argument('--weight_decay', type=float, default=0.01)
    p.add_argument('--mlm_prob',     type=float, default=0.15)
    p.add_argument('--lambda_tlm',   type=float, default=0.3)
    p.add_argument('--log_every',    type=int,   default=50)
    # 系统
    p.add_argument('--gpus',       default='0,1')
    p.add_argument('--output_dir', default='./checkpoints')
    return p.parse_args()


if __name__ == '__main__':
    train(parse_args())
