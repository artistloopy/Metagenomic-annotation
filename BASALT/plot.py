"""BASALT.plot - unified plotting CLI for BASALT utilities.

Provides a `plot` subcommand that dispatches to the appropriate
database-specific plotting routine (GTDB, VFDB, CARD, bakta, eggnog,
dbcan). The command dynamically imports the corresponding analysis
module and calls its entrypoint (or a specific function for GTDB
tree rendering).

Usage example:
  python -m BASALT.plot plot -d vfdb --mode bar --input samples/ --db /data/vfdb --out results/vfdb
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys
from pathlib import Path
from typing import List


DB_MODE_MAP = {
    "gtdb": ["tree"],
    "vfdb": ["bar", "heatmap", "cluster", "key"],
    "card": ["type_stack", "abun_stack", "richness", "mechanism", "sankey"],
    "dbcan": ["stack", "pcoa", "nmds", "cazy"],
    "eggnog": ["kegg_pathway", "kegg_ko", "kegg_module", "cog", "pca", "pcoa", "reconstruct"],
    "bakta": ["circular"],
}


def _ensure_src_in_path():
    """Ensure project `src` directory is on sys.path for imports that
    rely on package layout under `src/`.
    """
    here = Path(__file__).resolve()
    # src is two levels up from this file: src/BASALT/ -> src
    src_dir = here.parent.parent
    s = str(src_dir)
    if s not in sys.path:
        sys.path.insert(0, s)


def _call_module_main(module_name: str, argv: List[str]) -> int:
    """Import module by name and call its `main(argv)` if present.

    Returns the module's exit code or 0 on success.
    """
    try:
        mod = importlib.import_module(module_name)
    except Exception as e:
        print(f"Failed to import module {module_name}: {e}", file=sys.stderr)
        return 2
    main_fn = getattr(mod, "main", None)
    if not callable(main_fn):
        print(f"Module {module_name} has no callable main(argv).", file=sys.stderr)
        return 3
    try:
        return_code = main_fn(argv)
        return int(return_code) if return_code is not None else 0
    except SystemExit as se:
        return int(getattr(se, 'code', 0) or 0)
    except Exception as e:
        print(f"Error while running {module_name}.main: {e}", file=sys.stderr)
        return 4


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="BASALT.plot", description="Unified BASALT plotting CLI")
    sp = p.add_subparsers(dest="cmd", required=True)

    plotp = sp.add_parser("plot", help="Run a plotting routine for a database")
    plotp.add_argument("-d", "--database", required=True, choices=list(DB_MODE_MAP.keys()), help="Which database/analysis to plot")
    # allow any supported mode; we'll validate later against the chosen database
    all_modes = sorted({m for mods in DB_MODE_MAP.values() for m in mods})
    plotp.add_argument("--mode", required=True, choices=all_modes, help="Plot mode (varies by database)")
    plotp.add_argument("--input", help="Input path (files or directory) for the analysis")
    plotp.add_argument("--out", help="Output path (file or directory) for plot(s)")
    plotp.add_argument("--db", help="Database path (e.g. VFDB dir, GTDB data dir)")
    plotp.add_argument("--tree", help="For GTDB: backbone Newick tree file")
    plotp.add_argument("--gtdb-out", help="For GTDB: GTDB-Tk output directory")
    plotp.add_argument("--metadata", help="Optional metadata TSV for GTDB tree annotation")
    plotp.add_argument("--width", type=int, default=1000, help="Output image width (pixels) for raster tree)")
    plotp.add_argument("--height", type=int, default=800, help="Output image height (pixels) for raster tree)")
    plotp.add_argument("--threads", type=int, default=1, help="Threads for search tools where applicable")

    args = p.parse_args(argv)

    if args.cmd != "plot":
        p.print_help()
        return 1

    db = args.database
    mode = args.mode
    if mode not in DB_MODE_MAP.get(db, []):
        print(f"Mode '{mode}' is not valid for database '{db}'", file=sys.stderr)
        return 2

    # Ensure package imports find modules under `src/` (metabin_annotator, etc.)
    _ensure_src_in_path()

    # Special-case GTDB: call tree drawing helpers in src/BASALT/tree_module.py
    if db == "gtdb":
        if mode != "tree":
            print("Unsupported GTDB mode", file=sys.stderr)
            return 2
        # require tree and gtdb_out
        if not args.tree or not args.gtdb_out or not args.out:
            print("For GTDB tree mode, --tree, --gtdb-out and --out are required", file=sys.stderr)
            return 2
        # import tree_module by path so relative BASALT imports work
        tree_path = Path(__file__).resolve().parent / "tree_module.py"
        if not tree_path.exists():
            print(f"tree_module.py not found at expected location: {tree_path}", file=sys.stderr)
            return 3
        spec = importlib.util.spec_from_file_location("BASALT.tree_module", str(tree_path))
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)  # type: ignore
        except Exception as e:
            print(f"Failed to load tree_module: {e}", file=sys.stderr)
            return 4
        # call draw_gtdb_tree_with_ani
        fn = getattr(mod, "draw_gtdb_tree_with_ani", None)
        if not callable(fn):
            print("tree_module missing draw_gtdb_tree_with_ani", file=sys.stderr)
            return 5
        try:
            fn(args.tree, args.gtdb_out, args.out, ani_reference=None, width=args.width, height=args.height, circular=True, metadata_tsv=args.metadata)
            print(f"GTDB tree rendered to {args.out}")
            return 0
        except Exception as e:
            print(f"Failed rendering GTDB tree: {e}", file=sys.stderr)
            return 6

    # For other databases, attempt to call the module's main() using CLI-style argv.
    module_name = f"metabin_annotator.{db}"
    argv_list: List[str] = []
    # construct reasonable default argv per database
    if db == "vfdb":
        if not args.input or not args.out:
            print("vfdb mode requires --input and --out", file=sys.stderr)
            return 2
        argv_list = ["--input-dir", args.input, "--vfdb-dir", args.db or "", "--out-dir", args.out, "--threads", str(args.threads)]
    elif db == "card":
        if not args.input or not args.out:
            print("card mode requires --input and --out", file=sys.stderr)
            return 2
        argv_list = ["-i", args.input, "-o", args.out]
    elif db == "dbcan":
        if not args.input or not args.out:
            print("dbcan mode requires --input and --out", file=sys.stderr)
            return 2
        argv_list = ["-i", args.input, "-o", args.out]
    elif db == "eggnog":
        if not args.input:
            print("eggnog mode requires --input", file=sys.stderr)
            return 2
        # many eggnog modes map to different output args; pass input and out when provided
        argv_list = ["--input", args.input]
        if args.out:
            argv_list += ["--out", args.out]
    elif db == "bakta":
        if not args.input:
            print("bakta mode requires --input", file=sys.stderr)
            return 2
        argv_list = ["--bin_folder", args.input, "--out_dir", args.out or "results/bakta"]
    else:
        # fallback: try calling module main with minimal argv
        if args.input:
            argv_list = [args.input]

    return _call_module_main(module_name, argv_list)


if __name__ == "__main__":
    raise SystemExit(main())
