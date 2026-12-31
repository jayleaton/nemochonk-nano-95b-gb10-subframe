#!/usr/bin/env python3
"""Summarize a raw BetterBench results JSON into a verified SubFrame receipt."""
import argparse
import json
from pathlib import Path

from recipe_testkit import betterbench, receipt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--target", default="candidate")
    ap.add_argument("--receipt", required=True)
    args = ap.parse_args()

    raw = json.loads(Path(args.raw).read_text())
    summary = betterbench.summarize(raw)
    ver = summary.get("betterbench_version")
    if isinstance(ver, str) and ver and not ver.startswith("v"):
        # Receipt hygiene treats bare dotted numeric versions as IPv4 addresses.
        summary["betterbench_version"] = "v" + ver
    head = betterbench._default_head(args.model, False, None)
    receipt.write(
        Path(args.receipt),
        "betterbench",
        head,
        {"target": args.target, "summary": summary},
    )
    print(f"wrote {args.receipt}")


if __name__ == "__main__":
    main()
