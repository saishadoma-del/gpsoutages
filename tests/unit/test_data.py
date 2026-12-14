# Role: Unit tests for BEA data aggregation and schema checks
# Author: Saisha Doma
# Description: Verifies the 13 sector concordance, units, and invalid value handling.

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gps_io.constants import FINAL_DEMAND_COLUMNS
from gps_io.constants import SECTOR_GROUPS
from gps_io.constants import SECTOR_IDS
from gps_io.constants import SUPPLY_MARGIN_COLUMNS
from gps_io.constants import TOTAL_INDUSTRY_OUTPUT_ROW
from gps_io.constants import VALUE_ADDED_ROWS
from gps_io.data import TechnologyTables
from gps_io.data import build_market_shares
from gps_io.data import build_technology_tables
from gps_io.data import load_bea_supply_table
from gps_io.data import load_bea_use_table


def _compact_use_table() -> pd.DataFrame:
    codes = [
        code
        for sector_codes in SECTOR_GROUPS.values()
        for code in sector_codes
    ]
    rows = codes + list(VALUE_ADDED_ROWS) + [TOTAL_INDUSTRY_OUTPUT_ROW]
    columns = codes + list(FINAL_DEMAND_COLUMNS)
    table = pd.DataFrame(0.0, index=rows, columns=columns)
    for code in codes:
        table.loc[code, code] = 10.0
        table.loc[TOTAL_INDUSTRY_OUTPUT_ROW, code] = 100.0
        table.loc[VALUE_ADDED_ROWS[0], code] = 40.0
        table.loc[code, FINAL_DEMAND_COLUMNS[0]] = 50.0
    return table


def test_aggregation_uses_canonical_13_sector_order() -> None:
    tables = build_technology_tables(_compact_use_table())

    assert tables.sectors == SECTOR_IDS
    assert tables.direct_requirements.shape == (13, 13)
    assert tables.direct_requirements.loc["TRADE", "TRADE"] == pytest.approx(0.1)
    assert tables.gross_output.loc["TRADE"] == pytest.approx(200.0)
    assert tables.total_final_demand.loc["TRADE"] == pytest.approx(100.0)


def test_loader_converts_million_to_billion(tmp_path: Path) -> None:
    path = tmp_path / "use_table.csv"
    pd.DataFrame({"11": ["1000"]}, index=["11"]).to_csv(path)

    loaded = load_bea_use_table(path, source_unit="million_usd")

    assert loaded.loc["11", "11"] == pytest.approx(1.0)


def test_loader_rejects_unexpected_nonnumeric_value(tmp_path: Path) -> None:
    path = tmp_path / "use_table.csv"
    pd.DataFrame({"11": ["unknown"]}, index=["11"]).to_csv(path)

    with pytest.raises(ValueError, match="nonnumeric value"):
        load_bea_use_table(path)


def test_aggregation_rejects_missing_required_code() -> None:
    table = _compact_use_table().drop(index="11")

    with pytest.raises(ValueError, match="missing required rows"):
        build_technology_tables(table)


def test_aggregated_values_are_finite() -> None:
    tables = build_technology_tables(_compact_use_table())

    assert np.isfinite(tables.direct_requirements.to_numpy()).all()


def _codes() -> list[str]:
    return [code for sector_codes in SECTOR_GROUPS.values() for code in sector_codes]


def _compact_supply_table() -> pd.DataFrame:
    codes = _codes()
    table = pd.DataFrame(0.0, index=codes, columns=codes + list(SUPPLY_MARGIN_COLUMNS))
    for code in codes:
        table.loc[code, code] = 100.0
    return table


def test_industry_technology_tables_close_and_use_direct_does_not() -> None:
    use_table = _compact_use_table()

    closed = build_technology_tables(use_table, supply_table=_compact_supply_table())
    direct = build_technology_tables(use_table)

    assert closed.construction == "industry_technology"
    assert closed.closure_residual().abs().max() < 1e-9
    assert direct.construction == "use_direct"
    assert direct.closure_residual().abs().max() > 1.0


def test_secondary_production_moves_demand_to_producing_industry() -> None:
    use_table = _compact_use_table()
    use_table.loc["21", FINAL_DEMAND_COLUMNS[0]] = 200.0
    diagonal = _compact_supply_table()
    secondary = diagonal.copy()
    secondary.loc["11", "11"] = 80.0
    secondary.loc["21", "11"] = 20.0

    baseline = build_technology_tables(use_table, supply_table=diagonal)
    shifted = build_technology_tables(use_table, supply_table=secondary)

    assert shifted.closure_residual().abs().max() < 1e-9
    assert shifted.total_final_demand["AGR"] > baseline.total_final_demand["AGR"]


def test_trade_margin_moves_demand_to_trade_sector() -> None:
    use_table = _compact_use_table()
    use_table.loc["31G", FINAL_DEMAND_COLUMNS[0]] = 200.0
    without = _compact_supply_table()
    with_margin = without.copy()
    with_margin.loc["31G", "Trade"] = 20.0
    with_margin.loc["42", "Trade"] = -12.0
    with_margin.loc["44RT", "Trade"] = -8.0

    baseline = build_technology_tables(use_table, supply_table=without)
    shifted = build_technology_tables(use_table, supply_table=with_margin)

    assert shifted.closure_residual().abs().max() < 1e-9
    assert shifted.total_final_demand["TRADE"] > baseline.total_final_demand["TRADE"]
    assert shifted.construction_details["margin_weights"]["Trade"] == pytest.approx(
        {"42": 0.6, "44RT": 0.4}
    )


def test_margins_that_do_not_net_to_zero_are_rejected() -> None:
    supply = _compact_supply_table()
    supply.loc["31G", "Trans"] = 20.0
    supply.loc["48TW", "Trans"] = -5.0

    with pytest.raises(ValueError, match="do not net to zero"):
        build_technology_tables(_compact_use_table(), supply_table=supply)


def test_retail_margins_follow_secondary_producers_without_negative_shares() -> None:
    supply = _compact_supply_table()
    supply.loc["44RT", "44RT"] = 80.0
    supply.loc["44RT", "31G"] = 20.0
    supply.loc["44RT", "Trade"] = -90.0
    supply.loc["11", "Trade"] = 90.0
    codes = _codes()
    output = supply[codes].sum(axis=1) + supply[list(SUPPLY_MARGIN_COLUMNS)].sum(axis=1)

    shares, _ = build_market_shares(
        supply,
        commodities=codes,
        industries=codes,
        industry_output=supply[codes].sum(axis=0),
        commodity_output=output,
    )

    assert (shares.to_numpy() >= 0).all()
    assert shares.loc["44RT", "44RT"] == pytest.approx(0.8)
    assert shares.loc["31G", "44RT"] == pytest.approx(0.2)
    assert shares.loc["44RT", "11"] == pytest.approx(72.0 / 190.0)
    assert shares.loc["31G", "11"] == pytest.approx(18.0 / 190.0)
    np.testing.assert_allclose(shares @ output, supply[codes].sum(axis=0))


def test_margin_larger_than_commodity_production_is_rejected() -> None:
    supply = _compact_supply_table()
    supply.loc["44RT", "Trade"] = -101.0
    supply.loc["11", "Trade"] = 101.0

    with pytest.raises(ValueError, match="exceeds.*production"):
        build_technology_tables(_compact_use_table(), supply_table=supply)


def test_validate_rejects_table_labelled_closed_that_does_not_close() -> None:
    sectors = ["A", "B"]
    tables = TechnologyTables(
        direct_requirements=pd.DataFrame(
            [[0.10, 0.20], [0.05, 0.10]], index=sectors, columns=sectors
        ),
        gross_output=pd.Series([100.0, 200.0], index=sectors),
        value_added=pd.DataFrame([[40.0, 80.0]], columns=sectors),
        final_demand=pd.DataFrame([[50.0], [100.0]], index=sectors),
        construction="industry_technology",
    )

    with pytest.raises(ValueError, match="does not close"):
        tables.validate()


def test_supply_loader_parses_bea_layout(tmp_path: Path) -> None:
    path = tmp_path / "supply_tables.csv"
    path.write_text(
        ",Commodities/Industries,11,21,Trade\n"
        ",Name,Agriculture,Mining,Trade margins\n"
        "11,Agriculture,1000,---,5\n"
        "21,Mining,---,2000,-5\n"
        ",,,,\n"
    )

    loaded = load_bea_supply_table(path, source_unit="million_usd")

    assert list(loaded.index) == ["11", "21"]
    assert list(loaded.columns) == ["11", "21", "Trade"]
    assert loaded.loc["11", "11"] == pytest.approx(1.0)
    assert loaded.loc["11", "21"] == 0.0
    assert loaded.loc["21", "Trade"] == pytest.approx(-0.005)


def test_build_rejects_supply_table_missing_commodity_row() -> None:
    supply = _compact_supply_table().drop(index="11")

    with pytest.raises(ValueError, match="missing required rows"):
        build_technology_tables(_compact_use_table(), supply_table=supply)
