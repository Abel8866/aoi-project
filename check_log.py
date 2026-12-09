import csv
from pathlib import Path

log = Path(__file__).resolve().parent / "results_demo" / "demo_log.csv"
for r in csv.DictReader(open(log, encoding="utf-8")):
    if r["verdict"] != r["expected"]:
        print("WRONG VERDICT:", r["board_id"], r["image"])
        print("  verdict:", r["verdict"], "| expected:", r["expected"])
        print("  predicted boxes:", r["predicted_defects"])
        print("  classes:", r["classes"], "| max confidence:", r["max_confidence"])