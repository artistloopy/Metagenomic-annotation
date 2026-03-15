import argparse
import os
from metabin_annotator.annotate import annotate_binsets

def main():
    parser = argparse.ArgumentParser(description="Metagenome Bin Annotator CLI")
    parser.add_argument(
        "input",
        type=str,
        help=(
            "Path to a directory containing bin FASTA files (one bin per file). "
            "Each file should be a .fa/.fna/.fasta (optionally .gz)."
        ),
    )
    parser.add_argument(
        "output",
        type=str,
        help="Path to the output annotations TSV file",
    )

    args = parser.parse_args()

    # Expect a directory of per-bin FASTA files as input
    if not os.path.isdir(args.input):
        print(
            "Error: input must be a directory containing bin FASTA files (e.g. bin1.fa, bin2.fa, ...)."
        )
        return

    binsets = args.input

    # Annotate the binsets and write results to the output file
    try:
        annotate_binsets(binsets, args.output)
    except RuntimeError as e:
        # user-friendly message for common pre-run validation failures
        print("Error: ", e)
        print("Hints:")
        print(" - Ensure GTDB-Tk is installed and available in your PATH (conda install -c bioconda gtdbtk)")
        print(" - If you need GTDB reference data, run: python scripts/download_gtdb.py --release latest --out gtdb_data")
        print(" - Check available disk space and CPU cores, or reduce requested cpus.")
        return
    except Exception as e:
        print("Unexpected error during annotation:", e)
        return

if __name__ == '__main__':
    main()