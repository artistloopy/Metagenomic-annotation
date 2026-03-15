# filepath: /metagenome-bin-annotator/metagenome-bin-annotator/src/metabin_annotator/annotate.py

import pandas as pd
import os
import shutil
from . import io as io_mod
from .taxonomy import export_binsets_to_fasta, run_gtdbtk_classify, parse_gtdbtk_outputs, validate_gtdbtk_installation


def _format_memory_usage() -> str | None:
    """Return a human-readable summary of current process / system memory.

    Uses psutil if available; otherwise returns None.
    """
    try:
        import psutil  # type: ignore
    except Exception:
        return None

    try:
        proc = psutil.Process(os.getpid())
        mem = proc.memory_info().rss / (1024 ** 2)
        vm = psutil.virtual_memory()
        total_gb = vm.total / (1024 ** 3)
        return f"RSS={mem:.1f} MB, system memory used={vm.percent:.1f}% of {total_gb:.1f} GB"
    except Exception:
        return None


def annotate_binsets(binsets, output_path: str, work_dir: str = "gtdb_work", gtdb_data_dir: str | None = None, cpus: int = 4, retries: int = 1, backoff: float = 2.0, extract: bool = False, min_disk_gb: float = 10.0):
    """High-level helper: export binsets to FASTA, run GTDB-Tk and write annotation results.

    - `binsets` can be a pandas.DataFrame or list-of-dicts with `id` and `sequence` fields.
    - `output_path` will receive a TSV mapping genome_id -> taxonomy
    """
    genomes_dir = os.path.join(work_dir, "genomes")
    out_dir = os.path.join(work_dir, "gtdb_out")
    os.makedirs(work_dir, exist_ok=True)

    print("[metabin-annotator] Step 1/3: preparing bin FASTA files...")

    # If `binsets` is a path to a directory containing per-bin FASTA files, use it directly.
    if isinstance(binsets, str):
        if os.path.isdir(binsets):
            genomes_dir = binsets
        elif os.path.isfile(binsets):
            # single FASTA file -> copy into genomes_dir
            os.makedirs(genomes_dir, exist_ok=True)
            try:
                shutil.copy2(binsets, os.path.join(genomes_dir, os.path.basename(binsets)))
            except Exception:
                raise
        else:
            raise ValueError(f"Input path does not exist: {binsets}")
    else:
        # export FASTA files from DataFrame or list-of-dicts
        export_binsets_to_fasta(binsets, genomes_dir, id_col="id", seq_col="sequence")

    # Simple progress info: how many genome files are we about to process?
    try:
        from glob import glob

        genome_files: list[str] = []
        for ext in ("*.fa", "*.fna", "*.fasta", "*.fa.gz", "*.fna.gz", "*.fasta.gz"):
            genome_files.extend(glob(os.path.join(genomes_dir, ext)))
        count = len(set(genome_files))
        print(f"[metabin-annotator] Found {count} genome FASTA files in {genomes_dir}.")
    except Exception:
        pass

    # validate system resources and GTDB-Tk installation/data
    try:
        from .taxonomy import validate_system_resources

        validate_system_resources(work_dir, required_disk_gb=min_disk_gb, required_cpus=cpus)
        validate_gtdbtk_installation(gtdb_data_dir, require_data=(gtdb_data_dir is not None))
    except Exception as e:
        raise RuntimeError(f"Pre-run validation failed: {e}") from e

    mem = _format_memory_usage()
    if mem:
        print(f"[metabin-annotator] Before GTDB-Tk: {mem}")

    print("[metabin-annotator] Step 2/3: running GTDB-Tk classify_wf (this may take a while)...")
    # run gtdbtk
    run_gtdbtk_classify(genomes_dir, out_dir, data_dir=gtdb_data_dir, cpus=cpus, retries=retries, backoff=backoff)
    mem = _format_memory_usage()
    if mem:
        print(f"[metabin-annotator] After GTDB-Tk: {mem}")

    print("[metabin-annotator] Step 3/3: parsing GTDB-Tk outputs and writing annotations...")
    # parse outputs
    mapping = parse_gtdbtk_outputs(out_dir)

    # try to map GTDB-Tk genome ids back to original bin ids
    try:
        mapped = parse_gtdbtk_outputs and None
        from .taxonomy import map_gtdb_ids_to_bins, build_filename_to_binid_map

        # build filename map from genomes_dir
        filename_map = build_filename_to_binid_map(genomes_dir)
        mapped = map_gtdb_ids_to_bins(mapping, genomes_dir=genomes_dir, filename_map=filename_map)
    except Exception:
        mapped = {k: dict(v, genome_id=k) for k, v in mapping.items()}

    # write results
    rows = []
    for binid, info in mapped.items():
        rows.append({"bin_id": binid, "genome_id": info.get("genome_id"), "taxonomy": info.get("taxonomy", ""), "source": info.get("source_file", "")})
    df = pd.DataFrame(rows)
    df.to_csv(output_path, sep="\t", index=False)
    return mapped