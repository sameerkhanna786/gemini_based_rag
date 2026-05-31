#!/usr/bin/env python3
"""Extract the fetal MRI paper manifest from ../FetalBrainMRI/SPEC.md."""

from __future__ import annotations

import argparse

from fetal_rag.references import write_manifest_from_spec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="../FetalBrainMRI/SPEC.md")
    parser.add_argument("--out", default="data/reference_manifest.json")
    args = parser.parse_args()
    write_manifest_from_spec(args.spec, args.out)
    print(f"Wrote reference manifest to {args.out}")


if __name__ == "__main__":
    main()
