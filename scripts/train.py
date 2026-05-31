#!/usr/bin/env python3
import os
import argparse
from babylm.training import Trainer
from babylm.utils.logging import setup_logging

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Train BabyBERT model')
    p.add_argument('--char_info', required=True)
    p.add_argument('--corpus', required=True)
    p.add_argument('--config', default=None, help='YAML config file')
    p.add_argument('--hidden_size', type=int, default=256)
    p.add_argument('--num_layers', type=int, default=4)
    p.add_argument('--num_heads', type=int, default=4)
    p.add_argument('--ffn_size', type=int, default=1024)
    p.add_argument('--max_len', type=int, default=64)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--max_steps', type=int, default=None)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--weight_decay', type=float, default=0.01)
    p.add_argument('--mlm_prob', type=float, default=0.15)
    p.add_argument('--lambda_tlm', type=float, default=0.3)
    p.add_argument('--log_every', type=int, default=50)
    p.add_argument('--gpus', default='0,1')
    p.add_argument('--output_dir', default='./outputs/checkpoints')
    args = p.parse_args()

    setup_logging()

    if args.gpus:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus

    config = vars(args)

    if args.config:
        import yaml
        with open(args.config) as f:
            yaml_cfg = yaml.safe_load(f)
        config = {**yaml_cfg.get('training', {}), **config}

    trainer = Trainer(config)
    trainer.setup()
    trainer.train()
