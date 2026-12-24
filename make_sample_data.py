"""Write a made-up dataset with the same columns the analysis scripts expect.

The values are random draws. They are not study data, they are not derived from
study data, and nothing should be concluded from them. They exist so that anyone
can run the scripts without access to participant records.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

N_ROWS = 111
SEED = 20260101


def make_sample(n: int = N_ROWS, seed: int = SEED) -> pd.DataFrame:
    """Draw plausible-looking scores within each scale's valid range."""
    rng = np.random.default_rng(seed)
    stress = rng.normal(0, 1, n)
    sleep = 0.4 * stress + rng.normal(0, 1, n)
    satisfaction = -0.4 * stress + rng.normal(0, 1, n)
    return pd.DataFrame(
        {
            "pH": np.clip(rng.normal(7.0, 0.3, n), 6.0, 8.0).round(2),
            "SWLS Score": np.clip(np.round(22 + 6 * satisfaction), 5, 35).astype(int),
            "PSQI Score": np.clip(np.round(7 + 3 * sleep), 0, 21).astype(int),
            "PSS-10 Score": np.clip(np.round(18 + 6 * stress), 0, 40).astype(int),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="sample_data/synthetic.csv")
    args = parser.parse_args()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    make_sample().to_csv(out, index=False)
    print(f"Wrote {N_ROWS} made-up rows to {out}")


if __name__ == "__main__":
    main()
