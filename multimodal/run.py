"""Explicit single-GPU launcher for the archived gated multimodal recipe."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('task', choices=['prepare', 'train', 'infer'])
    parser.add_argument('args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.gpu < 0:
        raise ValueError('GPU ID must be nonnegative')
    script = {'prepare': 'prepare.py', 'train': 'train_gated.py', 'infer': 'infer_release.py'}[args.task]
    lock_dir = ROOT / 'output/locks'
    lock_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    env['CODINO_SHARED_LOCK_HELD'] = '1'
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
    env['PYTHONPATH'] = str(ROOT / 'src/codino') + os.pathsep + str(ROOT.parent)
    # Local cooperative lock only: other users/projects must reserve GPUs separately.
    with (lock_dir / f'gpu{args.gpu}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        subprocess.run([sys.executable, str(ROOT / 'src/codino' / script), *args.args],
                       cwd=ROOT, env=env, check=True)


if __name__ == '__main__':
    main()
