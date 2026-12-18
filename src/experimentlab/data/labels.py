"""Label normalisation shared by validation and splitting."""

from __future__ import annotations

import numpy as np


def label_str(value) -> str:
    """Normalise a label so 1, 1.0 and '1' compare equal."""
    if isinstance(value, float | np.floating) and float(value).is_integer():
        return str(int(value))
    return str(value)
