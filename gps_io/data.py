# Role: Input and schema layer for BEA technology tables
# Author: Saisha Doma
# Description: Loads the compact BEA Use and Supply Tables, builds the 13 sector
# industry by industry technology table under the industry technology assumption
# so that gross output closes against intermediate use and final demand, and reads
# or writes canonical model inputs with validation. The earlier construction that
# read the commodity by industry Use Table directly is kept as "use_direct".

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from gps_io.constants import FINAL_DEMAND_COLUMNS
from gps_io.constants import SECTOR_GROUPS
from gps_io.constants import SECTOR_IDS
from gps_io.constants import SUPPLY_COMMODITY_ROWS_EXTRA
from gps_io.constants import SUPPLY_MARGIN_COLUMNS
from gps_io.constants import TABLE_CONSTRUCTIONS
from gps_io.constants import TOTAL_COMMODITY_OUTPUT_COLUMN
from gps_io.constants import TOTAL_INDUSTRY_OUTPUT_ROW
from gps_io.constants import VALUE_ADDED_ROWS

UNIT_SCALE_TO_BILLION = {
    "million_usd": 1 / 1000,
    "billion_usd": 1.0,
}

CLOSURE_TOLERANCE = 1e-6
MARGIN_NETTING_TOLERANCE = 1e-4
SUPPLY_NAME_COLUMN = "Commodities/Industries"
TABLE_METADATA_FILE = "tables.json"


@dataclass(frozen=True)
class TechnologyTables:
    direct_requirements: pd.DataFrame
    gross_output: pd.Series
    value_added: pd.DataFrame
    final_demand: pd.DataFrame
    intermediate_transactions: pd.DataFrame | None = None
    monetary_unit: str = "billion_usd"
    price_year: int | None = None
    table_vintage: int | None = None
    construction: str = "use_direct"
    construction_details: dict[str, object] | None = None

    @property
    def sectors(self) -> tuple[str, ...]:
        return tuple(self.direct_requirements.index)

    @property
    def total_value_added(self) -> pd.Series:
        return self.value_added.sum(axis=0).rename("value_added")

    @property
    def total_final_demand(self) -> pd.Series:
        return self.final_demand.sum(axis=1).rename("final_demand")

    def closure_residual(self) -> pd.Series:
        matrix = self.direct_requirements.to_numpy(float)
        output = self.gross_output.to_numpy(float)
        demand = self.total_final_demand.to_numpy(float)
        residual = output - (matrix @ output + demand)
        return pd.Series(residual, index=self.sectors, name="closure_residual")

    def primary_inputs(self) -> pd.Series:
        matrix = self.direct_requirements.to_numpy(float)
        output = self.gross_output.to_numpy(float)
        purchases = (matrix * output).sum(axis=0)
        return pd.Series(output - purchases, index=self.sectors, name="primary_inputs")

    def validate(self) -> None:
        sectors = list(self.direct_requirements.index)
        if not sectors:
            raise ValueError("Direct requirements matrix has no sectors")
        if not self.direct_requirements.index.is_unique:
            raise ValueError("Direct requirements matrix has duplicate row sector IDs")
        if not self.direct_requirements.columns.is_unique:
            raise ValueError("Direct requirements matrix has duplicate column sector IDs")
        if list(self.direct_requirements.columns) != sectors:
            raise ValueError(
                "Direct requirements rows and columns must have identical sector IDs and order"
            )
        if list(self.gross_output.index) != sectors:
            raise ValueError("Gross output sector IDs or order do not match the matrix")
        if list(self.value_added.columns) != sectors:
            raise ValueError("Value added sector IDs or order do not match the matrix")
        if list(self.final_demand.index) != sectors:
            raise ValueError("Final demand sector IDs or order do not match the matrix")
        if self.intermediate_transactions is not None:
            if list(self.intermediate_transactions.index) != sectors:
                raise ValueError("Intermediate transaction row IDs do not match the matrix")
            if list(self.intermediate_transactions.columns) != sectors:
                raise ValueError("Intermediate transaction column IDs do not match the matrix")
        _require_finite("direct requirements", self.direct_requirements.to_numpy(float))
        _require_finite("gross output", self.gross_output.to_numpy(float))
        _require_finite("value added", self.value_added.to_numpy(float))
        _require_finite("final demand", self.final_demand.to_numpy(float))
        if (self.gross_output <= 0).any():
            invalid = self.gross_output[self.gross_output <= 0].index.tolist()
            raise ValueError(f"Gross output must be positive for sectors {invalid}")
        if (self.direct_requirements < 0).any().any():
            raise ValueError("Direct requirements matrix contains negative coefficients")
        if self.construction not in TABLE_CONSTRUCTIONS:
            raise ValueError(
                f"Unknown table construction {self.construction!r}. "
                f"Expected one of {list(TABLE_CONSTRUCTIONS)}"
            )
        if self.construction == "industry_technology":
            residual = self.closure_residual()
            tolerance = CLOSURE_TOLERANCE * float(self.gross_output.sum())
            worst = residual.abs().idxmax()
            if abs(float(residual.loc[worst])) > tolerance:
                raise ValueError(
                    "Technology table does not close: x - (Ax + f) is "
                    f"{float(residual.loc[worst]):.6g} for {worst}, tolerance {tolerance:.6g}"
                )


def _require_finite(name: str, values: np.ndarray) -> None:
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains missing or nonfinite values")


def _industry_codes() -> tuple[str, ...]:
    return tuple(
        code
        for sector_codes in SECTOR_GROUPS.values()
        for code in sector_codes
    )


def _code_to_sector() -> dict[str, str]:
    return {
        code: sector
        for sector, sector_codes in SECTOR_GROUPS.items()
        for code in sector_codes
    }


def _aggregate_rows(frame: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    return (
        frame.rename(index=_code_to_sector())
        .groupby(level=0, sort=False)
        .sum()
        .reindex(index=SECTOR_IDS)
    )


def _aggregate_columns(frame: pd.DataFrame) -> pd.DataFrame:
    return _aggregate_rows(frame.T).T


def _source_path_and_scale(
    path: str | Path,
    source_unit: str,
    label: str,
) -> tuple[Path, float]:
    source_path = Path(path)
    if source_unit not in UNIT_SCALE_TO_BILLION:
        raise ValueError(
            f"Unsupported monetary unit {source_unit!r}. "
            f"Expected one of {sorted(UNIT_SCALE_TO_BILLION)}"
        )
    if not source_path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {source_path}")
    return source_path, UNIT_SCALE_TO_BILLION[source_unit]


def _parse_bea_values(raw: pd.DataFrame, source_path: Path, label: str) -> pd.DataFrame:
    if not raw.index.is_unique:
        duplicates = raw.index[raw.index.duplicated()].unique().tolist()
        raise ValueError(f"{label} has duplicate row codes: {duplicates}")
    if not raw.columns.is_unique:
        duplicates = raw.columns[raw.columns.duplicated()].unique().tolist()
        raise ValueError(f"{label} has duplicate column codes: {duplicates}")

    stripped = raw.apply(lambda column: column.str.strip())
    explicit_zero = stripped.eq("---")
    numeric = stripped.mask(explicit_zero, "0").apply(pd.to_numeric, errors="coerce")
    invalid = numeric.isna() & stripped.notna() & stripped.ne("")
    if invalid.any().any():
        row_code, column_code = invalid.stack().loc[lambda values: values].index[0]
        value = raw.loc[row_code, column_code]
        raise ValueError(
            f"{label} {source_path} has nonnumeric value {value!r} "
            f"at row {row_code!r}, column {column_code!r}"
        )
    if numeric.isna().any().any():
        row_code, column_code = numeric.isna().stack().loc[lambda values: values].index[0]
        raise ValueError(
            f"{label} {source_path} has a missing value "
            f"at row {row_code!r}, column {column_code!r}"
        )
    return numeric


def load_bea_use_table(
    path: str | Path,
    *,
    source_unit: str = "million_usd",
) -> pd.DataFrame:
    source_path, scale = _source_path_and_scale(path, source_unit, "BEA Use Table")
    raw = pd.read_csv(source_path, index_col=0, dtype=str)
    raw.index = raw.index.map(str)
    raw.columns = raw.columns.map(str)
    return _parse_bea_values(raw, source_path, "BEA Use Table") * scale


def load_bea_supply_table(
    path: str | Path,
    *,
    source_unit: str = "million_usd",
) -> pd.DataFrame:
    source_path, scale = _source_path_and_scale(path, source_unit, "BEA Supply Table")
    raw = pd.read_csv(source_path, index_col=0, dtype=str)
    # The BEA layout carries a name row and a name column that have no code.
    raw = raw[raw.index.notna()]
    raw.index = raw.index.map(lambda code: str(code).strip())
    raw = raw[raw.index != ""]
    raw.columns = raw.columns.map(str)
    if SUPPLY_NAME_COLUMN in raw.columns:
        raw = raw.drop(columns=SUPPLY_NAME_COLUMN)
    return _parse_bea_values(raw, source_path, "BEA Supply Table") * scale


def build_market_shares(
    supply_table: pd.DataFrame,
    *,
    commodities: list[str],
    industries: list[str],
    industry_output: pd.Series,
    commodity_output: pd.Series,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Industry by commodity market shares at purchaser prices.

    Each column gives the share of a commodity's purchaser price output that is
    produced by each domestic industry. Trade and transport margins are moved
    from their commodity rows onto the commodities they are charged on, using
    the Supply Table's producer shares, including secondary producers.
    Imports and product taxes are not attributed to any industry. Rows are
    scaled so that attributed output matches the Use Table industry output.
    """
    required_columns = set(industries) | set(SUPPLY_MARGIN_COLUMNS)
    missing_columns = sorted(required_columns - set(supply_table.columns))
    if missing_columns:
        raise ValueError(f"BEA Supply Table is missing required columns: {missing_columns}")
    missing_rows = sorted(set(commodities) - set(supply_table.index))
    if missing_rows:
        raise ValueError(f"BEA Supply Table is missing required rows: {missing_rows}")

    make = supply_table.loc[commodities, industries].astype(float)
    _require_finite("Supply Table make block", make.to_numpy())
    if (make < 0).any().any():
        raise ValueError("BEA Supply Table make block contains negative entries")
    attributed = make.T.copy()

    margin_weights: dict[str, dict[str, float]] = {}
    margin_producer_weights: dict[str, dict[str, float]] = {}
    margin_destination_rescale: dict[str, float] = {}
    for column, margin_commodities in SUPPLY_MARGIN_COLUMNS.items():
        unknown = sorted(set(margin_commodities) - set(commodities))
        if unknown:
            raise ValueError(f"{column} margin commodities are missing: {unknown}")
        margin = supply_table.loc[commodities, column].astype(float)
        _require_finite(f"{column} margins", margin.to_numpy())
        if float(margin.abs().sum()) == 0.0:
            margin_weights[column] = {}
            margin_producer_weights[column] = {}
            margin_destination_rescale[column] = 1.0
            continue
        own_output = {
            commodity: -float(margin.loc[commodity])
            for commodity in margin_commodities
        }
        if any(value < 0 for value in own_output.values()):
            raise ValueError(f"{column} margin on its own commodity must be nonpositive")
        unexpected = margin[(margin < 0) & ~margin.index.isin(margin_commodities)]
        if not unexpected.empty:
            raise ValueError(f"Unexpected negative {column} margins: {unexpected.index.tolist()}")
        total_own = sum(own_output.values())
        if total_own <= 0:
            raise ValueError(f"{column} margin commodities have no margin output")
        if abs(float(margin.sum())) > MARGIN_NETTING_TOLERANCE * total_own:
            raise ValueError(
                f"{column} margins do not net to zero across commodities: {float(margin.sum()):.6g}"
            )
        margin_weights[column] = {
            commodity: amount / total_own for commodity, amount in own_output.items()
        }
        producer_output = pd.Series(0.0, index=industries)
        for commodity, amount in own_output.items():
            if amount == 0:
                continue
            production = make.loc[commodity]
            total_production = float(production.sum())
            if amount > total_production:
                raise ValueError(
                    f"{column} margin for {commodity} exceeds its domestic production"
                )
            # Secondary producers retain their share of margin services when
            # those services move to the purchaser-price commodity rows.
            fraction = amount / total_production
            attributed.loc[:, commodity] -= production
            attributed.loc[:, commodity] += production * (1.0 - fraction)
            producer_output += production * fraction

        positive_margin = margin.clip(lower=0.0)
        total_positive = float(positive_margin.sum())
        if total_positive <= 0:
            raise ValueError(f"{column} margins have no positive destinations")
        destination_weights = positive_margin / total_positive
        attributed += pd.DataFrame(
            np.outer(producer_output, destination_weights),
            index=industries,
            columns=commodities,
        )
        margin_producer_weights[column] = {
            industry: float(value / total_own)
            for industry, value in producer_output.items()
            if value > 0
        }
        # BEA entries are rounded. Redistribute exactly the removed amount.
        margin_destination_rescale[column] = total_own / total_positive

    _require_finite("Margin-adjusted domestic supply", attributed.to_numpy())
    if (attributed < 0).any().any():
        raise ValueError("Margin adjustment produced negative domestic supply")

    basic_output = attributed.sum(axis=1)
    if (basic_output <= 0).any():
        invalid = basic_output[basic_output <= 0].index.tolist()
        raise ValueError(f"Supply Table attributes no output to industries {invalid}")
    rescale = industry_output.reindex(industries).astype(float) / basic_output
    scaled = attributed.mul(rescale, axis=0)

    output = commodity_output.reindex(commodities).astype(float)
    zero_output = output <= 0
    if zero_output.any():
        unattributable = scaled.loc[:, zero_output].abs().sum(axis=0) > 0
        if unattributable.any():
            invalid = unattributable[unattributable].index.tolist()
            raise ValueError(
                f"Commodities {invalid} have domestic supply but no Use Table output"
            )
    shares = scaled.div(output.where(~zero_output, 1.0), axis=1)
    shares.loc[:, zero_output] = 0.0

    details: dict[str, object] = {
        "margin_allocation": "commodity_producer_shares",
        "margin_weights": margin_weights,
        "margin_producer_weights": margin_producer_weights,
        "margin_destination_rescale": margin_destination_rescale,
        "industry_output_rescale": {
            industry: float(value) for industry, value in rescale.items()
        },
        "allocation_minimum": float(shares.to_numpy().min()),
        "allocation_columns_above_one": {
            commodity: float(value)
            for commodity, value in shares.sum(axis=0).items()
            if value > 1.0 + 1e-10
        },
    }
    if "T016" in supply_table.columns:
        supply_output = supply_table.loc[commodities, "T016"].astype(float)
        difference = output - supply_output
        nonzero = supply_output != 0
        details["commodity_supply_minus_use"] = {
            commodity: -float(value) for commodity, value in difference.items()
        }
        details["commodity_output_max_relative_difference_vs_supply_T016"] = (
            float((difference[nonzero].abs() / supply_output[nonzero].abs()).max())
            if nonzero.any()
            else None
        )
    return shares, details


def build_technology_tables(
    use_table: pd.DataFrame,
    *,
    supply_table: pd.DataFrame | None = None,
    price_year: int | None = None,
    table_vintage: int | None = None,
) -> TechnologyTables:
    codes = list(_industry_codes())
    required_rows = set(codes) | set(VALUE_ADDED_ROWS) | {TOTAL_INDUSTRY_OUTPUT_ROW}
    required_columns = set(codes) | set(FINAL_DEMAND_COLUMNS)
    missing_rows = sorted(required_rows - set(use_table.index))
    missing_columns = sorted(required_columns - set(use_table.columns))
    if missing_rows:
        raise ValueError(f"BEA Use Table is missing required rows: {missing_rows}")
    if missing_columns:
        raise ValueError(f"BEA Use Table is missing required columns: {missing_columns}")

    gross_output = (
        _aggregate_rows(use_table.loc[TOTAL_INDUSTRY_OUTPUT_ROW, codes].copy())
        .rename("gross_output")
    )
    value_added = _aggregate_columns(use_table.loc[list(VALUE_ADDED_ROWS), codes])

    if supply_table is None:
        # Reads the commodity by industry Use Table as if it were industry by
        # industry. Kept only to reproduce earlier results. It does not close.
        transactions = _aggregate_columns(_aggregate_rows(use_table.loc[codes, codes]))
        direct_requirements = transactions.div(gross_output, axis="columns").round(6)
        final_demand = _aggregate_rows(use_table.loc[codes, list(FINAL_DEMAND_COLUMNS)])
        construction = "use_direct"
        details: dict[str, object] | None = None
    else:
        commodities = codes + [
            row for row in SUPPLY_COMMODITY_ROWS_EXTRA if row in use_table.index
        ]
        use_block = use_table.loc[commodities, codes].astype(float)
        demand_block = use_table.loc[commodities, list(FINAL_DEMAND_COLUMNS)].astype(float)
        industry_output = use_table.loc[TOTAL_INDUSTRY_OUTPUT_ROW, codes].astype(float)
        # Commodity output implied by the Use Table's own balance, so that
        # D (U 1 + e) = g holds exactly after the industry rescale.
        commodity_output = use_block.sum(axis=1) + demand_block.sum(axis=1)
        shares, details = build_market_shares(
            supply_table,
            commodities=commodities,
            industries=codes,
            industry_output=industry_output,
            commodity_output=commodity_output,
        )
        industry_transactions = shares @ use_block
        industry_demand = shares @ demand_block
        transactions = _aggregate_columns(_aggregate_rows(industry_transactions))
        direct_requirements = transactions.div(gross_output, axis="columns")
        final_demand = _aggregate_rows(industry_demand)
        construction = "industry_technology"
        if TOTAL_COMMODITY_OUTPUT_COLUMN in use_table.columns:
            reported = use_table.loc[commodities, TOTAL_COMMODITY_OUTPUT_COLUMN].astype(float)
            nonzero = reported != 0
            relative = ((commodity_output - reported).abs() / reported.abs())[nonzero]
            details["commodity_output_max_relative_difference_vs_T019"] = float(relative.max())

    tables = TechnologyTables(
        direct_requirements=direct_requirements,
        gross_output=gross_output,
        value_added=value_added,
        final_demand=final_demand,
        intermediate_transactions=transactions,
        monetary_unit="billion_usd",
        price_year=price_year,
        table_vintage=table_vintage,
        construction=construction,
        construction_details=details,
    )
    tables.validate()
    return tables


def build_technology_tables_from_csv(
    path: str | Path,
    *,
    supply_table_path: str | Path | None = None,
    source_unit: str = "million_usd",
    price_year: int | None = None,
    table_vintage: int | None = None,
) -> TechnologyTables:
    use_table = load_bea_use_table(path, source_unit=source_unit)
    supply_table = (
        None
        if supply_table_path is None
        else load_bea_supply_table(supply_table_path, source_unit=source_unit)
    )
    return build_technology_tables(
        use_table,
        supply_table=supply_table,
        price_year=price_year,
        table_vintage=table_vintage,
    )


def _atomic_write(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        writer(temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _atomic_to_csv(
    data: pd.DataFrame | pd.Series,
    path: Path,
    **kwargs: object,
) -> None:
    _atomic_write(path, lambda target: data.to_csv(target, **kwargs))


def _atomic_json(data: dict[str, object], path: Path) -> None:
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    _atomic_write(path, lambda target: target.write_text(text, encoding="utf-8"))


def write_technology_tables(
    tables: TechnologyTables,
    output_dir: str | Path,
    *,
    year_label: str,
) -> None:
    tables.validate()
    target = Path(output_dir)
    _atomic_to_csv(
        tables.direct_requirements,
        target / "direct_requirements.csv",
    )
    _atomic_to_csv(
        tables.gross_output.rename(year_label),
        target / "gross_output.csv",
        header=True,
    )
    _atomic_to_csv(
        tables.value_added,
        target / "value_added.csv",
    )
    _atomic_to_csv(
        tables.final_demand,
        target / "final_demand.csv",
    )
    _atomic_to_csv(
        tables.total_value_added.rename(year_label),
        target / "total_value_added.csv",
        header=True,
    )
    if tables.intermediate_transactions is not None:
        _atomic_to_csv(
            tables.intermediate_transactions.sum(axis=0).rename(year_label),
            target / "total_intermediate_use.csv",
            header=True,
        )
    _atomic_json(
        {
            "schema_version": 1,
            "construction": tables.construction,
            "construction_details": tables.construction_details,
            "monetary_unit": tables.monetary_unit,
            "price_year": tables.price_year,
            "table_vintage": tables.table_vintage,
        },
        target / TABLE_METADATA_FILE,
    )


def load_technology_tables(
    input_dir: str | Path,
    *,
    monetary_unit: str = "billion_usd",
    price_year: int | None = None,
    table_vintage: int | None = None,
) -> TechnologyTables:
    source = Path(input_dir)
    required = {
        "direct requirements": source / "direct_requirements.csv",
        "gross output": source / "gross_output.csv",
        "value added": source / "value_added.csv",
        "final demand": source / "final_demand.csv",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Technology table files do not exist: {missing}")

    direct_requirements = pd.read_csv(required["direct requirements"], index_col=0)
    gross_frame = pd.read_csv(required["gross output"], index_col=0)
    if gross_frame.shape[1] != 1:
        raise ValueError(
            f"Gross output file {required['gross output']} must have one value column"
        )
    gross_output = gross_frame.iloc[:, 0].rename("gross_output")
    value_added = pd.read_csv(required["value added"], index_col=0)
    final_demand = pd.read_csv(required["final demand"], index_col=0)

    construction = "use_direct"
    details: dict[str, object] | None = None
    metadata_path = source / TABLE_METADATA_FILE
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        construction = str(metadata["construction"])
        details = metadata.get("construction_details")
        if price_year is None and metadata.get("price_year") is not None:
            price_year = int(metadata["price_year"])
        if table_vintage is None and metadata.get("table_vintage") is not None:
            table_vintage = int(metadata["table_vintage"])

    tables = TechnologyTables(
        direct_requirements=direct_requirements,
        gross_output=gross_output,
        value_added=value_added,
        final_demand=final_demand,
        monetary_unit=monetary_unit,
        price_year=price_year,
        table_vintage=table_vintage,
        construction=construction,
        construction_details=details,
    )
    tables.validate()
    return tables
