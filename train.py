"""Wrapper entrypoint for training to ensure mmrotate modules register correctly.

Usage:
    python train.py <CONFIG> [--work-dir ...] [--cfg-options ...]
"""
from tools.train import main


if __name__ == '__main__':
    main()
