"""Check that every {CUR}_USDC and {CUR}-PERPETUAL candle file has 1440 one-minute rows, in every split.

Reads parquet metadata only. Exits nonzero if any file has a different row count.
"""

import argparse
import sys
from pathlib import Path

import pyarrow.parquet as pq

from volsurface.store import data_root

SPLITS = ("design", "gap", "holdout", "forward")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="data root (default: $VOLSURFACE_DATA)")
    ap.add_argument("--currencies", nargs="+", default=["BTC", "ETH"])
    args = ap.parse_args(argv)
    root = Path(args.root) if args.root else data_root()
    n_files, bad = 0, []
    for split in SPLITS:
        for cur in args.currencies:
            for inst in (f"{cur}_USDC", f"{cur}-PERPETUAL"):
                d = root / split / "candles" / inst
                for f in sorted(d.glob("*.parquet")):
                    n_files += 1
                    rows = pq.ParquetFile(f).metadata.num_rows
                    if rows != 1440:
                        bad.append((str(f.relative_to(root)), rows))
    for name, rows in bad:
        print(f"BAD {name}: {rows} rows")
    print(f"checked {n_files} files, {len(bad)} with != 1440 rows")
    if n_files == 0:
        print(f"no candle files found under {root}")
        return 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
