"""Fill the metal and logKd columns of a learn_table CSV from one or more reference tables .
  python add_reference.py --table learn_trainval.csv --reference ../gpdock/reference_table.csv reference_table.csv
"""
import argparse

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", required=True)
    parser.add_argument("--reference", nargs="+", required=True)
    parser.add_argument("--out", help="default: overwrite --table")
    args = parser.parse_args()
    table = pd.read_csv(args.table, dtype={"id": str})
    ref = pd.concat([pd.read_csv(p, dtype={"id": str}) for p in args.reference], ignore_index=True)
    ref["id"] = ref["id"].astype(str).str.strip().str.lower()
    ref = ref.drop_duplicates("id", keep="last").set_index("id")
    key = table["id"].astype(str).str.lower()
    table["metal"] = key.map(ref["metal"]).fillna("")
    table["logKd"] = pd.to_numeric(key.map(ref["logKd"]), errors="coerce")
    per = table.drop_duplicates("id")
    print("complexes: %d, with metal: %d, with logKd: %d" % (len(per), (per.metal != "").sum(), per.logKd.notna().sum()))
    print(per.metal.value_counts().to_string())
    table.to_csv(args.out or args.table, index=False)


if __name__ == "__main__":
    main()
