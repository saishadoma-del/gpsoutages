# Role: Scientific tests for accounting closure of the technology tables
# Author: Saisha Doma
# Description: Asserts that the industry technology construction closes on the
# distributed BEA snapshots and documents that reading the Use Table directly
# does not.

from pathlib import Path

import numpy as np
import pandas as pd

from gps_io.constants import FINAL_DEMAND_COLUMNS
from gps_io.constants import SECTOR_GROUPS
from gps_io.data import build_market_shares
from gps_io.data import build_technology_tables_from_csv
from gps_io.data import load_bea_supply_table
from gps_io.data import load_bea_use_table
from gps_io.data import load_technology_tables

ROOT = Path(__file__).resolve().parents[2]
USE_TABLE = ROOT / "data" / "source" / "use_tables.csv"
SUPPLY_TABLE = ROOT / "data" / "source" / "supply_tables.csv"
PROCESSED = ROOT / "data" / "processed" / "13sector"


def test_source_supply_and_use_published_commodity_totals_match() -> None:
    use = load_bea_use_table(USE_TABLE)
    supply = load_bea_supply_table(SUPPLY_TABLE)

    np.testing.assert_allclose(
        supply["T016"], use.loc[supply.index, "T019"], rtol=0, atol=1e-9,
    )


def test_source_industry_output_matches_within_cell_rounding() -> None:
    use = load_bea_use_table(USE_TABLE)
    supply = load_bea_supply_table(SUPPLY_TABLE)
    industries = [code for group in SECTOR_GROUPS.values() for code in group]
    # Each source cell and the reported total is rounded to one million USD.
    tolerance = 0.0005 * (len(supply.index) + 1)

    np.testing.assert_allclose(
        supply[industries].sum(axis=0), use.loc["T018", industries],
        rtol=0, atol=tolerance,
    )


def test_source_margin_allocation_is_nonnegative_and_preserves_producers() -> None:
    use = load_bea_use_table(USE_TABLE)
    supply = load_bea_supply_table(SUPPLY_TABLE)
    industries = [code for group in SECTOR_GROUPS.values() for code in group]
    commodities = industries + ["Used", "Other"]
    commodity_output = (
        use.loc[commodities, industries].sum(axis=1)
        + use.loc[commodities, list(FINAL_DEMAND_COLUMNS)].sum(axis=1)
    )
    shares, details = build_market_shares(
        supply,
        commodities=commodities,
        industries=industries,
        industry_output=use.loc["T018", industries],
        commodity_output=commodity_output,
    )

    assert (shares.to_numpy() >= 0).all()
    rescale = pd.Series(details["industry_output_rescale"]).reindex(industries)
    attributed_output = shares.mul(commodity_output, axis=1).sum(axis=1) / rescale
    np.testing.assert_allclose(
        attributed_output, supply.loc[commodities, industries].sum(axis=0),
        rtol=1e-12, atol=1e-10,
    )


def test_industry_technology_construction_closes_on_source_tables() -> None:
    tables = build_technology_tables_from_csv(USE_TABLE, supply_table_path=SUPPLY_TABLE)

    relative = tables.closure_residual().abs().max() / tables.gross_output.sum()

    assert tables.construction == "industry_technology"
    assert relative < 1e-9
    assert (tables.primary_inputs() >= tables.total_value_added).all()


def test_use_direct_construction_does_not_close_on_source_table() -> None:
    tables = build_technology_tables_from_csv(USE_TABLE)

    relative = tables.closure_residual().abs().max() / tables.gross_output.sum()

    assert tables.construction == "use_direct"
    assert relative > 0.10


def test_processed_13_sector_tables_are_closed() -> None:
    tables = load_technology_tables(PROCESSED)

    assert tables.construction == "industry_technology"
    assert tables.closure_residual().abs().max() < 1e-6 * tables.gross_output.sum()
