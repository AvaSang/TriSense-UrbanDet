"""Narrow compatibility shim for the local Co-DETR runtime.

The vendored Co-DETR snapshot hard-codes MMCV's accepted maximum as 1.7.0,
while the available CUDA-built package is 1.7.2. The APIs used by this snapshot
are unchanged. This module is placed on PYTHONPATH only for Co-DETR commands so
the upstream checkout can remain unmodified.
"""

import mmcv


if mmcv.__version__ == "1.7.2":
    mmcv.__version__ = "1.7.0"
