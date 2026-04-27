"""Helper functions."""

import pandas as pd
from typing import Tuple


def validate_csv(content: bytes) -> Tuple[bool, str]:
    """Validate CSV content."""
    try:
        df = pd.read_csv(pd.io.common.BytesIO(content))
        if df.empty:
            return False, "CSV file is empty"
        if df.shape[1] < 2:
            return False, "CSV must have at least 2 columns"
        return True, ""
    except Exception as e:
        return False, f"Invalid CSV: {str(e)}"
