# Import order: on macOS, PyTorch ships its own OpenMP runtime, and importing scikit-learn before
# torch can crash the process. Entry points that use the backbone therefore import torch first
# (run.py, utility.py); data.py imports torch lazily so that count-baseline processes need not load it.
