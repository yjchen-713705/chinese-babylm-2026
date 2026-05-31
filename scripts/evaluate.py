#!/usr/bin/env python3
import subprocess
import sys
import argparse
from pathlib import Path


def run_eval(hf_model_path: str, eval_pipeline_dir: str,
             backend: str = "mlm",
             eval_dir: str = "full_eval",
             tasks: list = None):
    if tasks is None:
        tasks = ["hanzi_structure", "hanzi_pinyin"]

    pipeline_root = Path(eval_pipeline_dir)
    runner = pipeline_root / "evaluation_pipeline" / "sentence_zero_shot" / "run.py"

    for task_name in tasks:
        task_dir = pipeline_root / "evaluation_data" / eval_dir / task_name / task_name
        cmd = [
            sys.executable, str(runner),
            "--model_path", str(hf_model_path),
            "--backend", backend,
            "--eval_dir", str(task_dir),
        ]
        print(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True,
                                cwd=str(pipeline_root))
        print(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        if result.returncode != 0:
            print(f"Warning: {task_name} returned code {result.returncode}")

    print("Evaluation complete.")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True)
    p.add_argument('--pipeline_dir', default='chinese-babylm-eval-pipeline')
    p.add_argument('--backend', default='mlm')
    p.add_argument('--eval_dir', default='full_eval')
    p.add_argument('--tasks', nargs='+', default=['hanzi_structure', 'hanzi_pinyin'])
    args = p.parse_args()
    run_eval(args.model_path, args.pipeline_dir, args.backend, args.eval_dir, args.tasks)