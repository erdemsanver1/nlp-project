"""Train the components required by a config (see ``src/training.py``).

Usage::

    python train.py --config configs/baseline.yaml
    python train.py --config configs/config.yaml --tune
"""

from src.training import main

if __name__ == "__main__":
    main()
