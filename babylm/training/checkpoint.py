import torch
from pathlib import Path


def save_checkpoint(model, optimizer, scheduler, global_step, val_loss, config, output_dir, tag):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    m = model.module if hasattr(model, 'module') else model
    ckpt = {
        'model': m.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'step': global_step,
        'val_loss': val_loss,
        'config': config.__dict__,
    }
    path = out / f'{tag}.pt'
    torch.save(ckpt, path)
    return path


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None, map_location='cpu'):
    ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    model.load_state_dict(ckpt['model'])
    if optimizer and 'optimizer' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer'])
    if scheduler and 'scheduler' in ckpt:
        scheduler.load_state_dict(ckpt['scheduler'])
    return ckpt
