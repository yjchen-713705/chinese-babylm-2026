from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR


def create_optimizer_and_scheduler(model, lr, weight_decay, total_steps, pct_start=0.1):
    no_decay = {'bias', 'LayerNorm.weight', 'norm.weight'}
    params = [
        {'params': [p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay)], 'weight_decay': weight_decay},
        {'params': [p for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay)], 'weight_decay': 0.0},
    ]
    optimizer = AdamW(params, lr=lr, betas=(0.9, 0.999), eps=1e-8)
    scheduler = OneCycleLR(optimizer, max_lr=lr, total_steps=total_steps,
                           pct_start=pct_start, anneal_strategy='cos')
    return optimizer, scheduler
