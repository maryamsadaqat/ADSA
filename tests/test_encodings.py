"""Tests that CSV/Excel files load in any common encoding or delimiter.
Run:  python tests/test_encodings.py
"""
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from adsa.ingestion import DatasetError, load_dataset, read_table

TMP = Path(tempfile.mkdtemp())
results = []


def check(name, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"   {detail}" if (detail and not cond) else ""))


rows = ["name,city,price,churn"] + [f"José {i},München,{i * 1.5},{i % 2}" for i in range(60)]
TEXT = "\n".join(rows) + "\n"


def write(name, data: bytes):
    p = TMP / name
    p.write_bytes(data)
    return p


cases = {
    "utf8.csv": TEXT.encode("utf-8"),
    "utf8_bom.csv": TEXT.encode("utf-8-sig"),
    "cp1252.csv": TEXT.encode("cp1252"),                    # the original bug: byte 0xe9 for 'é'
    "latin1.csv": TEXT.encode("latin-1"),
    "utf16.csv": TEXT.encode("utf-16"),
    "semicolon.csv": TEXT.replace(",", ";").encode("cp1252"),
    "tab.tsv": TEXT.replace(",", "\t").encode("utf-8"),
    "crlf.csv": TEXT.replace("\n", "\r\n").encode("cp1252"),
}
for name, data in cases.items():
    try:
        df = read_table(write(name, data))
        ok = df.shape == (60, 4) and df["name"].iloc[1] == "José 1" and df["city"].iloc[0] == "München"
        check(f"{name} -> 60x4, accents intact", ok, str(df.shape))
    except Exception as e:
        check(name, False, repr(e))

# Excel
xl = pd.read_csv(write("tmp.csv", TEXT.encode("utf-8")))
xl.to_excel(TMP / "book.xlsx", index=False)
check("xlsx reads", read_table(TMP / "book.xlsx").shape == (60, 4))
(TMP / "fake.csv").write_bytes((TMP / "book.xlsx").read_bytes())     # Excel file renamed to .csv
check("xlsx renamed to .csv still reads", read_table(TMP / "fake.csv").shape == (60, 4))

# bad inputs give clear errors, not crashes
for name, data in {"empty.csv": b"", "bad.pdf": b"%PDF-1.4"}.items():
    try:
        read_table(write(name, data)); check(f"{name} rejected", False)
    except DatasetError as e:
        check(f"{name} rejected with clear message", True)

# full loader path
st = load_dataset(TMP / "cp1252.csv", goal="predict churn", target="churn")
check("load_dataset on cp1252 file", st.df.shape == (60, 4))

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
