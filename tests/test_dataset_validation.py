"""Schema validation tests: the dataset must reject malformed or non-synthetic input."""
import pandas as pd
import pytest

from fraudshield.dataset import load_dataset, save_dataset
from fraudshield.schemas import DatasetValidationError
from fraudshield.synthetic import generate_dataset


@pytest.fixture
def data_dir(tmp_path):
    out = tmp_path / "data"
    save_dataset(generate_dataset(), out)
    return out


def _edit(data_dir, table, mutate):
    path = data_dir / f"{table}.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    mutate(df)
    df.to_csv(path, index=False)


def test_generated_dataset_is_valid(data_dir):
    tables = load_dataset(data_dir)
    assert set(tables) == {"customers", "devices", "transactions", "device_events", "beneficiaries", "alerts"}
    assert len(tables["alerts"]) == 8


def test_committed_dataset_is_valid():
    from pathlib import Path
    committed = Path(__file__).resolve().parent.parent / "data"
    load_dataset(committed)


def test_rejects_customer_id_that_is_not_synthetic(data_dir):
    _edit(data_dir, "customers", lambda df: df.__setitem__("customer_id", df.customer_id.replace("CUST-SYN-7821", "CUST-7821")))
    with pytest.raises(DatasetValidationError, match="customer_id"):
        load_dataset(data_dir)


def test_rejects_unmasked_account_reference(data_dir):
    _edit(data_dir, "beneficiaries",
          lambda df: df.__setitem__("account_ref_masked", df.account_ref_masked.where(df.beneficiary_id != "BEN-0001", "123456789")))
    with pytest.raises(DatasetValidationError, match="account_ref_masked"):
        load_dataset(data_dir)


def test_rejects_transfer_without_beneficiary(data_dir):
    _edit(data_dir, "transactions",
          lambda df: df.__setitem__("beneficiary_id", df.beneficiary_id.where(df.txn_id != "TX-004", "")))
    with pytest.raises(DatasetValidationError, match="TX-004"):
        load_dataset(data_dir)


def test_rejects_non_positive_amount(data_dir):
    _edit(data_dir, "transactions",
          lambda df: df.__setitem__("amount_aud", df.amount_aud.where(df.txn_id != "TX-001", "0")))
    with pytest.raises(DatasetValidationError, match="amount"):
        load_dataset(data_dir)


def test_rejects_duplicate_primary_key(data_dir):
    _edit(data_dir, "alerts",
          lambda df: df.__setitem__("alert_id", df.alert_id.where(df.alert_id != "FRD-2026-00129", "FRD-2026-00128")))
    with pytest.raises(DatasetValidationError, match="duplicate"):
        load_dataset(data_dir)


def test_rejects_missing_column(data_dir):
    _edit(data_dir, "devices", lambda df: df.drop(columns=["is_trusted"], inplace=True))
    with pytest.raises(DatasetValidationError, match="do not match"):
        load_dataset(data_dir)
