"""Small helpers shared across the reporting scripts in this package."""

import pandas as pd


def sorted_terminals(location_values: pd.Series) -> list:
    """Sort terminal identifiers numerically when possible, else alphabetically."""

    def terminal_sort_key(value):
        value_as_string = str(value)
        return (
            (0, int(value_as_string))
            if value_as_string.isdigit()
            else (1, value_as_string)
        )

    return sorted(location_values.unique(), key=terminal_sort_key)
