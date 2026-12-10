"""Read, validate, write and type-convert the FraudShield CSV dataset."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .schemas import DATETIME_FORMAT, TABLE_SPECS, DatasetValidationError, validate_raw


def save_dataset(tables: dict[str, pd.DataFrame], data_dir: str | Path) -> None:
    out = Path(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, cols in TABLE_SPECS.items():
        tables[name][[c.name for c in cols]].to_csv(out / f"{name}.csv", index=False)


def read_raw(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Read every CSV as text so validation sees exactly what is on disk."""
    base = Path(data_dir)
    return {
        name: pd.read_csv(base / f"{name}.csv", dtype=str, keep_default_na=False)
        for name in TABLE_SPECS
    }


def coerce(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    for name, cols in TABLE_SPECS.items():
        df = raw[name].copy()
        for col in cols:
            if col.kind == "datetime":
                text = df[col.name].where(df[col.name] != "")
                df[col.name] = pd.to_datetime(text, format=DATETIME_FORMAT)
            elif col.kind == "amount":
                df[col.name] = df[col.name].astype(float)
            elif col.kind == "bool":
                df[col.name] = df[col.name] == "true"
        tables[name] = df
    return tables


def load_dataset(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    raw = read_raw(data_dir)
    errors = validate_raw(raw)
    if errors:
        raise DatasetValidationError(errors)
    return coerce(raw)
