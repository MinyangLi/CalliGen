#!/usr/bin/env python3
"""Train on one GPU or use torchrun --standalone --nproc_per_node=2.

See README.md for the A800 profile, data preparation and best-only persistence.
"""
from calligen.models import ResnetGenerator, ResnetBlock, PatchDiscriminator
from calligen.data import PairedFontDataset
from calligen.training import main, parse_args, train


if __name__ == "__main__":
    main()
