"""Pure feature-engineering helpers for the House Prices dataset."""

from __future__ import annotations

from os import PathLike
from typing import Sequence

import numpy as np
import pandas as pd


SEMANTIC_NONE_COLUMNS = (
    "PoolQC",
    "MiscFeature",
    "Alley",
    "Fence",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "MasVnrType",
)

ZERO_FILL_COLUMNS = (
    "GarageYrBlt",
    "GarageArea",
    "GarageCars",
    "BsmtFullBath",
    "BsmtHalfBath",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
)

ORDINAL_COLUMNS = (
    "ExterQual",
    "ExterCond",
    "BsmtQual",
    "BsmtCond",
    "HeatingQC",
    "KitchenQual",
    "FireplaceQu",
    "GarageQual",
    "GarageCond",
    "PoolQC",
)

ORDINAL_MAPPING = {
    "None": 0,
    "Po": 1,
    "Fa": 2,
    "TA": 3,
    "Gd": 4,
    "Ex": 5,
}


def load_and_combine(
    train_path: str | PathLike[str],
    test_path: str | PathLike[str],
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load train/test data and combine their feature rows.

    ``Id`` is retained in ``all_df``. ``SalePrice`` is removed from the feature
    rows and returned as ``y = log1p(SalePrice)``. No feature columns are
    discarded during concatenation.
    """
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    required_train_columns = {"Id", "SalePrice"}
    if not required_train_columns.issubset(train.columns):
        missing = sorted(required_train_columns.difference(train.columns))
        raise ValueError(f"Training data is missing required columns: {missing}")
    if "Id" not in test.columns:
        raise ValueError("Test data is missing the required 'Id' column")

    y = np.log1p(train["SalePrice"]).reset_index(drop=True)
    test_ids = test["Id"].reset_index(drop=True)

    train_features = train.drop(columns="SalePrice")
    all_df = pd.concat(
        [train_features, test],
        axis=0,
        ignore_index=True,
        sort=False,
    )
    return all_df, y, test_ids


def fill_missing_semantic(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values without mutating the input DataFrame."""
    result = df.copy()

    for column in SEMANTIC_NONE_COLUMNS:
        if column in result.columns:
            result[column] = result[column].fillna("None")

    for column in ZERO_FILL_COLUMNS:
        if column in result.columns:
            result[column] = result[column].fillna(0)

    numeric_columns = result.select_dtypes(include=np.number).columns
    for column in numeric_columns:
        if result[column].isna().any():
            median = result[column].median()
            if pd.notna(median):
                result[column] = result[column].fillna(median)

    categorical_columns = result.select_dtypes(
        include=["object", "category", "string"]
    ).columns
    for column in categorical_columns:
        if result[column].isna().any():
            mode = result[column].mode(dropna=True)
            if not mode.empty:
                result[column] = result[column].fillna(mode.iloc[0])

    return result


def add_composite_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add aggregate area, bathroom, porch, and age features."""
    result = df.copy()

    result["TotalSF"] = (
        result["TotalBsmtSF"] + result["1stFlrSF"] + result["2ndFlrSF"]
    )
    result["TotalBath"] = (
        result["FullBath"]
        + 0.5 * result["HalfBath"]
        + result["BsmtFullBath"]
        + 0.5 * result["BsmtHalfBath"]
    )
    result["TotalPorchSF"] = (
        result["OpenPorchSF"]
        + result["EnclosedPorch"]
        + result["3SsnPorch"]
        + result["ScreenPorch"]
    )
    result["HouseAge"] = (result["YrSold"] - result["YearBuilt"]).clip(lower=0)
    result["RemodAge"] = (result["YrSold"] - result["YearRemodAdd"]).clip(lower=0)

    return result


def encode_ordinal(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Encode quality columns and report columns left with unexpected NaNs.

    A literal ``"None"`` is a known category and is encoded as 0. Any NaNs or
    unrecognised labels remain NaN; their column names are returned alongside
    the new DataFrame.
    """
    result = df.copy()
    encoded_columns = [column for column in ORDINAL_COLUMNS if column in result]

    for column in encoded_columns:
        result[column] = result[column].map(ORDINAL_MAPPING)

    columns_with_unexpected_missing = [
        column for column in encoded_columns if result[column].isna().any()
    ]
    return result, columns_with_unexpected_missing


def skew_correct(
    df: pd.DataFrame,
    threshold: float = 0.75,
) -> tuple[pd.DataFrame, list[str]]:
    """Apply ``log1p`` to eligible numeric columns without mutating the input."""
    result = df.copy()
    transformed_columns: list[str] = []

    numeric_columns = result.select_dtypes(include=np.number).columns
    for column in numeric_columns:
        series = result[column]
        skewness = series.skew()
        minimum = series.min()

        if (
            pd.notna(skewness)
            and abs(skewness) > threshold
            and pd.notna(minimum)
            and minimum >= 0
        ):
            result[column] = np.log1p(series)
            transformed_columns.append(column)

    return result, transformed_columns


def encode_nominal(
    df: pd.DataFrame,
    ordinal_cols: Sequence[str],
) -> tuple[pd.DataFrame, list[str]]:
    """One-hot encode remaining object columns without mutating the input."""
    result = df.copy()
    excluded = set(ordinal_cols)
    nominal_columns = [
        column
        for column in result.select_dtypes(include="object").columns
        if column not in excluded
    ]

    original_columns = set(result.columns)
    if nominal_columns:
        result = pd.get_dummies(
            result,
            columns=nominal_columns,
            dtype=int,
        )

    dummy_columns = [
        column for column in result.columns if column not in original_columns
    ]
    return result, dummy_columns


def build_features(
    train_path: str | PathLike[str],
    test_path: str | PathLike[str],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    list[str],
]:
    """Build aligned training and test matrices in a fixed transformation order.

    ``Id`` is retained while combining rows so test IDs can be returned, then
    excluded from the final model feature matrices. No train/validation split
    is performed here.
    """
    all_df, y, test_ids = load_and_combine(train_path, test_path)
    all_df = fill_missing_semantic(all_df)
    all_df = add_composite_features(all_df)
    all_df, _ordinal_columns_with_unexpected_missing = encode_ordinal(all_df)
    all_df, _transformed_skewed_columns = skew_correct(all_df)
    all_df, _dummy_columns = encode_nominal(all_df, ORDINAL_COLUMNS)

    feature_df = all_df.drop(columns="Id")
    train_rows = len(y)

    X_train = feature_df.iloc[:train_rows].copy().reset_index(drop=True)
    X_test = feature_df.iloc[train_rows:].copy().reset_index(drop=True)

    if len(test_ids) != len(X_test):
        raise ValueError(
            "Combined feature rows do not match the number of test IDs: "
            f"{len(X_test)} != {len(test_ids)}"
        )

    feature_names = X_train.columns.tolist()
    X_test = X_test.reindex(columns=feature_names, fill_value=0)

    return X_train, X_test, y, test_ids, feature_names


__all__ = [
    "add_composite_features",
    "build_features",
    "encode_nominal",
    "encode_ordinal",
    "fill_missing_semantic",
    "load_and_combine",
    "skew_correct",
]
