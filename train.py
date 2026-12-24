"""Train the components required by a config (see ``src/training.py``).

Usage::

    python train.py --config configs/baseline.yaml
    python train.py --config configs/config.yaml --tune
"""

import os

# Cap the Apple-silicon (MPS) allocator at a fraction of the recommended working
# set so fine-tuning cannot push a 16 GB unified-memory machine into swap.
# Both values can be overridden from the environment; they are ignored on CPU/CUDA.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.4")

from src.training import main  # noqa: E402

if __name__ == "__main__":
    main()
