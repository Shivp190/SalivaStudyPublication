"""Check the partial Spearman code against a second, independent method."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import pearsonr, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import PartialSpearman as ps
from make_sample_data import make_sample


def residual_method(df):
    """Regress the control ranks out of both variables, then correlate what is left."""
    ranks = {c: rankdata(df[c]) for c in ps.ANALYSIS_COLS}
    controls = np.column_stack([np.ones(len(df)), *(ranks[c] for c in ps.CONTROL_COLS)])

    def residual(col):
        beta, *_ = np.linalg.lstsq(controls, ranks[col], rcond=None)
        return ranks[col] - controls @ beta

    return pearsonr(residual(ps.PH_COL), residual(ps.SWLS_COL))[0]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_matches_residual_method(seed):
    df = ps.prepare_df(make_sample(seed=seed))
    ranked = ps.rank_columns(df, ps.ANALYSIS_COLS)
    result = ps.compute_partial_spearman(ranked, ps.PH_COL, ps.SWLS_COL, ps.CONTROL_COLS)
    assert result["partial_rho"] == pytest.approx(residual_method(df), abs=1e-10)


def test_incomplete_rows_are_dropped():
    df = make_sample()
    df["pH"] = df["pH"].astype(object)
    df.loc[0, "pH"] = "not recorded"
    df.loc[1, "SWLS Score"] = None
    assert len(ps.prepare_df(df)) == len(df) - 2


def test_sample_scores_stay_in_scale_range():
    df = make_sample()
    assert df["SWLS Score"].between(5, 35).all()
    assert df["PSQI Score"].between(0, 21).all()
    assert df["PSS-10 Score"].between(0, 40).all()
