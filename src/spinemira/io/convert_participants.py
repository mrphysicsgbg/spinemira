#!/usr/bin/python3

import argparse
from pathlib import Path

import pandas as pd


def convert(
    input_file: Path = Path("participants.xlsx"),
    output_file: Path = Path("participants.tsv"),
    force: bool = False,
    seperator: str = "\t",
):
    """
    Convert participants file from Excel to TSV.
    """

    if not input_file.is_file() or not input_file.exists():
        print(f"Couldn't find input file: {input_file}")
        exit(1)

    if output_file.exists() and not force:
        print("Output file exists. Use `--force/-f` to overwrite")
        exit(1)

    df = pd.read_excel(input_file)

    # Drop the first row which contains descriptions
    df = df.drop(0)

    df.to_csv(output_file, sep=seperator, encoding="utf-8", index=False)


def cli():

    parser = argparse.ArgumentParser(
        description="Convert participant file from Excel to TSV."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        help="Path to the input file.",
        default=Path("participants.xlsx"),
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        help="Path to the output file.",
        default=Path("participants.tsv"),
    )
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Set to overwrite existing output files.",
        default=False,
    )
    parser.add_argument("--seperator", "-s", type=str, help="Seperator", default="\t")

    args = parser.parse_args()

    convert(
        input_file=args.input,
        output_file=args.output,
        force=args.force,
        seperator=args.seperator,
    )


if __name__ == "__main__":
    cli()
