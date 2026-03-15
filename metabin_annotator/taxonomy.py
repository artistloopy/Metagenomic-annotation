"""GTDB-Tk integration helpers.

Functions:
- export_binsets_to_fasta: export binset records to per-genome FASTA files
- run_gtdbtk_classify: run `gtdbtk classify_wf` on a directory of genome FASTA files
- parse_gtdbtk_outputs: parse summary TSV(s) produced by GTDB-Tk and return a mapping
"""
from __future__ import annotations
import os
import subprocess
import time
import glob
from pathlib import Path
import pandas as pd
import logging
import metagenome_tool.core.io as io

logger = logging.getLogger(__name__)


def _ensure_dir(path: str) -> str:
    Path(path).mkdir(parents=True, exist_ok=True)
    return path


def _write_fasta(path: str, seq_id: str, seq: str) -> None:
    # simple FASTA writer (wrap at 80 chars)
    with io.open_write(path, "w") as fh:
        fh.write(f">{seq_id}\n")
        for i in range(0, len(seq), 80):
            fh.write(seq[i : i + 80] + "\n")


def _write_multi_fasta(path: str, records: list[tuple[str, str]]) -> None:
    """Write multiple (id, seq) records to a FASTA file."""
    with io.open_write(path, "w") as fh:
        for rid, seq in records:
            fh.write(f">{rid}\n")
            for i in range(0, len(seq), 80):
                fh.write(seq[i : i + 80] + "\n")


def _read_fasta_file(path: str) -> list[tuple[str, str]]:
    """Read sequences from a FASTA file into list of (id, seq)."""
    records: list[tuple[str, str]] = []
    if not os.path.exists(path):
        return records
    with io.open_read(path, "r") as fh:
        cur_id = None
        cur_seq_lines: list[str] = []
        for line in fh:
            line = line.rstrip('\n')
            if not line:
                continue
            if line.startswith('>'):
                if cur_id is not None:
                    records.append((cur_id, ''.join(cur_seq_lines)))
                cur_id = line[1:].strip()
                cur_seq_lines = []
            else:
                cur_seq_lines.append(line.strip())
        if cur_id is not None:
            records.append((cur_id, ''.join(cur_seq_lines)))
    return records


def _parse_contigs_field(value) -> list[tuple[str, str]]:
    """Given a contigs field (list, or string of sequences/paths), return list of (id, seq).

    - If value is a list, treat each item as sequence string or path to fasta.
    - If value is a string and points to an existing file, read that FASTA.
    - If value is a string containing separators (";" or "," or "|"), split and treat as sequences.
    - Otherwise treat value as a single sequence string.
    """
    records: list[tuple[str, str]] = []
    if value is None:
        return records
    # list-like
    if isinstance(value, (list, tuple)):
        for i, item in enumerate(value, start=1):
            if isinstance(item, str) and os.path.exists(item):
                records.extend(_read_fasta_file(item))
            else:
                rid = f"contig_{i}"
                records.append((rid, str(item)))
        return records

    if isinstance(value, str):
        s = value.strip()
        if os.path.exists(s):
            return _read_fasta_file(s)
        # split common separators
        for sep in (';', ',', '|'):
            if sep in s:
                parts = [p.strip() for p in s.split(sep) if p.strip()]
                for i, p in enumerate(parts, start=1):
                    records.append((f"contig_{i}", p))
                return records
        # single sequence string
        return [("contig_1", s)]

    # unknown type
    return records


def export_binsets_to_fasta(binsets, out_dir: str, id_col: str = "id", seq_col: str = "sequence") -> str:
    """Export binsets to FASTA files.

    binsets can be:
    - a pandas.DataFrame with columns containing bin id and sequence
    - a list of dicts with keys matching `id_col` and `seq_col`

    Returns the directory with FASTA files.
    """
    _ensure_dir(out_dir)
    # DataFrame
    if hasattr(binsets, "columns"):
        df = binsets
        for _, row in df.iterrows():
            bid = str(row[id_col])
            outf = os.path.join(out_dir, f"{bid}.fna")
            # prefer explicit contigs/contig_paths columns if present
            contigs_val = None
            for key in ("contigs", "contig_paths", "contig_seqs"):
                if key in row.index and row[key] not in (None, ""):
                    contigs_val = row[key]
                    break
            # if sequence column points to a file, copy it
            seq_val = row.get(seq_col) if seq_col in row.index else None
            if contigs_val is not None:
                records = _parse_contigs_field(contigs_val)
                if records:
                    _write_multi_fasta(outf, [(f"{bid}_{r[0]}", r[1]) for r in records])
                    continue
            if isinstance(seq_val, str) and os.path.exists(str(seq_val)):
                # copy existing fasta file as-is
                try:
                    from shutil import copy2

                    copy2(str(seq_val), outf)
                    continue
                except Exception:
                    pass
            # fallback: treat seq_val as single sequence
            seq = str(seq_val) if seq_val is not None else ""
            _write_fasta(outf, bid, seq)
    else:
        for rec in binsets:
            bid = str(rec.get(id_col, "unknown"))
            outf = os.path.join(out_dir, f"{bid}.fna")
            # check for contigs list or paths in record
            if isinstance(rec, dict):
                contigs_val = None
                for key in ("contigs", "contig_paths", "contig_seqs"):
                    if key in rec and rec[key] not in (None, ""):
                        contigs_val = rec[key]
                        break
                seq_val = rec.get(seq_col)
                if contigs_val is not None:
                    records = _parse_contigs_field(contigs_val)
                    if records:
                        _write_multi_fasta(outf, [(f"{bid}_{r[0]}", r[1]) for r in records])
                        continue
                if isinstance(seq_val, str) and os.path.exists(str(seq_val)):
                    try:
                        from shutil import copy2

                        copy2(str(seq_val), outf)
                        continue
                    except Exception:
                        pass
                seq = str(seq_val) if seq_val is not None else ""
                _write_fasta(outf, bid, seq)
            else:
                # rec is not dict-like; try to treat it as sequence string
                seq = str(rec)
                _write_fasta(outf, bid, seq)
    return out_dir


def run_gtdbtk_classify(genome_dir: str, out_dir: str, data_dir: str | None = None, cpus: int = 4, retries: int = 1, backoff: float = 2.0) -> None:
    """Run `gtdbtk classify_wf` on `genome_dir`, placing outputs into `out_dir`.

    This captures stdout/stderr into log files and retries on failure with exponential backoff.
    Raises subprocess.CalledProcessError on final failure, or RuntimeError if `gtdbtk` is not found.
    """
    _ensure_dir(out_dir)
    logs_dir = _ensure_dir(os.path.join(out_dir, "logs"))

    # Try to auto-detect the appropriate genome file extension so that
    # directories containing *.fa, *.fna or *.fasta all work out-of-the-box.
    detected_ext: str | None = None
    try:
        if glob.glob(os.path.join(genome_dir, "*.fna")):
            detected_ext = "fna"
        elif glob.glob(os.path.join(genome_dir, "*.fa")):
            detected_ext = "fa"
        elif glob.glob(os.path.join(genome_dir, "*.fasta")):
            detected_ext = "fasta"
    except Exception:
        detected_ext = None

    # Base GTDB-Tk classify_wf command; we will optionally add
    # low-memory pplacer settings on top of this.
    base_cmd = [
        "gtdbtk",
        "classify_wf",
        "--genome_dir",
        str(genome_dir),
        "--out_dir",
        str(out_dir),
        "--cpus",
        str(cpus),
    ]

    if detected_ext is not None:
        base_cmd.extend(["--extension", detected_ext])

    # Strings indicating skani / ANI-specific failures where we want to
    # gracefully fall back to running GTDB-Tk without the ANI screen.
    ani_error_markers = (
        "markers.bin not found",
        "skani returned a non-zero exit code",
    )

    # Note: different GTDB-Tk versions use different flags (or only env vars)
    # for the data directory. To stay compatible, we *do not* pass a
    # data-path argument here and instead rely on GTDBTK_DATA_PATH or the
    # configuration set via `gtdbtk --update-data-path`.

    last_exc: Exception | None = None
    for attempt in range(1, max(1, retries) + 1):
        try:
            # Start each outer attempt with the full workflow (with ANI)
            # and low-memory pplacer settings.
            scratch_dir = _ensure_dir(os.path.join(out_dir, "pplacer_scratch"))
            cmd = list(base_cmd)
            # Use a small number of pplacer CPUs and a scratch dir to
            # reduce peak memory usage during placement.
            cmd.extend([
                "--pplacer_cpus",
                "2",
                "--scratch_dir",
                str(scratch_dir),
            ])
            use_skip_ani = False

            while True:
                logger.info(
                    "Running GTDB-Tk (attempt %d/%d, skip_ani_screen=%s): %s",
                    attempt,
                    retries,
                    use_skip_ani,
                    " ".join(cmd),
                )
                try:
                    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
                except FileNotFoundError as fnf:
                    logger.error("GTDB-Tk executable not found: %s", fnf)
                    raise RuntimeError("gtdbtk not found in PATH") from fnf

                # write attempt logs (may be overwritten if we retry within
                # the same attempt using --skip_ani_screen)
                stdout_log = os.path.join(logs_dir, f"gtdbtk_attempt_{attempt}.stdout.log")
                stderr_log = os.path.join(logs_dir, f"gtdbtk_attempt_{attempt}.stderr.log")
                with io.open_write(stdout_log, "w", encoding="utf-8") as fo:
                    fo.write(proc.stdout or "")
                with io.open_write(stderr_log, "w", encoding="utf-8") as fe:
                    fe.write(proc.stderr or "")

                if proc.returncode == 0:
                    logger.info("GTDB-Tk finished successfully on attempt %d", attempt)
                    return

                # If we reach here, GTDB-Tk failed for this command.
                # Check if it's an ANI/skani-specific problem and, if we
                # haven't already, fall back to running without ANI screen.
                combined_out = (proc.stdout or "") + "\n" + (proc.stderr or "")
                if (not use_skip_ani) and any(m in combined_out for m in ani_error_markers):
                    logger.warning(
                        "GTDB-Tk ANI screen failed with skani; falling back to --skip_ani_screen. Logs: %s, %s",
                        stdout_log,
                        stderr_log,
                    )
                    # Keep pplacer low-memory settings when falling back
                    # to --skip_ani_screen so we don't lose those options.
                    cmd = list(base_cmd) + [
                        "--pplacer_cpus",
                        "2",
                        "--scratch_dir",
                        str(scratch_dir),
                        "--skip_ani_screen",
                    ]
                    use_skip_ani = True
                    # Retry immediately within the same outer attempt
                    # using the skip-ANI configuration.
                    continue

                # Non-ANI-related failure or fallback also failed: honour
                # the normal retry/backoff behaviour.
                last_exc = subprocess.CalledProcessError(
                    proc.returncode,
                    cmd,
                    output=proc.stdout,
                    stderr=proc.stderr,
                )
                logger.warning(
                    "GTDB-Tk failed (returncode=%d) on attempt %d/%d; logs: %s, %s",
                    proc.returncode,
                    attempt,
                    retries,
                    stdout_log,
                    stderr_log,
                )
                break

            if attempt < retries and last_exc is not None:
                backoff_time = backoff * (2 ** (attempt - 1))
                logger.info("Retrying GTDB-Tk in %.1f seconds...", backoff_time)
                time.sleep(backoff_time)
            elif last_exc is not None:
                logger.error("GTDB-Tk failed after %d attempts", attempt)
                raise last_exc
        except Exception:
            # re-raise after logging
            raise


def validate_gtdbtk_installation(data_dir: str | None = None, require_data: bool = True, check_version: bool = True) -> bool:
    """Validate that `gtdbtk` is available and (optionally) that a GTDB data directory exists.

    Raises RuntimeError or ValueError on failure. Returns True on success.
    """
    import shutil
    # check executable
    gtdbtk_path = shutil.which("gtdbtk")
    if gtdbtk_path is None:
        raise RuntimeError("gtdbtk executable not found in PATH. Please install GTDB-Tk and ensure it's on PATH.")

    if check_version:
        try:
            proc = subprocess.run([gtdbtk_path, "--version"], capture_output=True, text=True, check=False)
            logger.info("gtdbtk version output: %s", (proc.stdout or proc.stderr or "(no output)"))
        except Exception:
            logger.warning("Unable to run 'gtdbtk --version' to check version.")

    if require_data:
        if not data_dir:
            raise ValueError("data_dir is required but not provided")
        if not os.path.exists(data_dir) or not os.path.isdir(data_dir):
            raise RuntimeError(f"GTDB data directory not found: {data_dir}")
        # quick heuristic: look for known GTDB-Tk subdirs/files such as 'bac120' or 'ar122' or taxonomy files
        entries = os.listdir(data_dir)
        hints = [e.lower() for e in entries]
        ok = any(("bac120" in h or "ar122" in h or h.endswith(".hmm") or "taxonomy" in h or "reps" in h) for h in hints)
        if not ok:
            raise RuntimeError(f"GTDB data directory '{data_dir}' does not appear to contain expected GTDB-Tk files/directories.")

    return True


def validate_system_resources(work_dir: str | None = None, required_disk_gb: float = 10.0, required_cpus: int = 1) -> bool:
    """Validate system resources: available disk space at work_dir and CPU count.

    Raises RuntimeError if requirements are not met. Returns True if ok.
    """
    import shutil

    # check CPU
    avail_cpus = os.cpu_count() or 1
    if avail_cpus < required_cpus:
        raise RuntimeError(f"Insufficient CPU cores: requested {required_cpus}, available {avail_cpus}")

    # check disk
    # if work_dir not provided, use current working directory
    check_path = work_dir or os.getcwd()
    # resolve to existing directory
    check_path = os.path.abspath(check_path)
    if not os.path.exists(check_path):
        os.makedirs(check_path, exist_ok=True)
    usage = shutil.disk_usage(check_path)
    free_gb = usage.free / (1024 ** 3)
    if free_gb < required_disk_gb:
        raise RuntimeError(f"Insufficient disk space at {check_path}: required {required_disk_gb:.1f} GB, available {free_gb:.1f} GB")

    return True


def _find_summary_files(out_dir: str) -> list[str]:
    # search for files ending with summary.tsv anywhere under out_dir
    pattern = os.path.join(out_dir, "**", "*summary.tsv")
    files = glob.glob(pattern, recursive=True)
    return files


def _strip_extensions(name: str) -> str:
    """Strip common FASTA/archive extensions from a filename or id."""
    for ext in (".fna.gz", ".fa.gz", ".fasta.gz", ".fna", ".fa", ".fasta", ".gz", ".zip", ".tar.gz", ".tgz"):
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return name


def build_filename_to_binid_map(genomes_dir: str) -> dict[str, str]:
    """Build a mapping from genome filename base (no ext) -> candidate bin id.

    Heuristics:
    - filename without extension -> bin id
    - if fasta headers contain patterns like '<binid>_contig', map binid
    """
    mapping: dict[str, str] = {}
    if not os.path.isdir(genomes_dir):
        return mapping
    for fn in os.listdir(genomes_dir):
        path = os.path.join(genomes_dir, fn)
        if not os.path.isfile(path):
            continue
        base = os.path.basename(fn)
        key = _strip_extensions(base)
        # default map key -> key
        bid = key
        # try read first header to detect binid_contig pattern
        try:
            records = _read_fasta_file(path)
            if records:
                # check first header id for prefix like binid_contig
                first_id = records[0][0]
                if "_" in first_id:
                    prefix = first_id.split("_")[0]
                    if prefix:
                        bid = prefix
        except Exception:
            pass
        mapping[key] = bid
    return mapping


def map_gtdb_ids_to_bins(results: dict[str, dict], genomes_dir: str | None = None, filename_map: dict[str, str] | None = None) -> dict[str, dict]:
    """Map GTDB-Tk genome IDs (keys of `results`) to original bin IDs.

    Returns a new dict keyed by resolved bin id. Each value includes the original genome id under 'genome_id'.
    """
    if filename_map is None and genomes_dir:
        filename_map = build_filename_to_binid_map(genomes_dir)
    filename_map = filename_map or {}

    mapped: dict[str, dict] = {}
    for gid, info in results.items():
        orig_gid = gid
        # normalize gid by stripping path and extensions
        if "/" in gid or "\\" in gid:
            gid = os.path.basename(gid)
        gid_noext = _strip_extensions(gid)

        resolved_bin = None
        # direct filename match
        if gid_noext in filename_map:
            resolved_bin = filename_map[gid_noext]
        else:
            # try splitting by underscore to capture binid_contig patterns
            if "_" in gid_noext:
                prefix = gid_noext.split("_")[0]
                # if prefix matches a filename_map key or equals a bin id, use it
                if prefix in filename_map:
                    resolved_bin = filename_map[prefix]
                else:
                    resolved_bin = prefix
            else:
                # fallback: use gid_noext itself
                resolved_bin = gid_noext

        # ensure we aggregate if multiple genome ids map to same bin
        entry = dict(info)
        entry["genome_id"] = orig_gid
        if resolved_bin in mapped:
            # if already present, append details under a list
            existing = mapped[resolved_bin]
            if not isinstance(existing.get("genome_ids"), list):
                existing["genome_ids"] = [existing.get("genome_id")]
            existing["genome_ids"].append(orig_gid)
            # prefer existing taxonomy if present, otherwise set
            if not existing.get("taxonomy") and entry.get("taxonomy"):
                existing["taxonomy"] = entry.get("taxonomy")
        else:
            mapped[resolved_bin] = entry

    return mapped


def parse_gtdbtk_outputs(out_dir: str) -> dict[str, dict]:
    """Parse GTDB-Tk summary TSV files and return mapping bin_id -> taxonomy info.

    Returns a dict where keys are genome IDs (filenames used when running GTDB-Tk)
    and values are dicts with parsed taxonomy/classification fields.
    """
    summary_files = _find_summary_files(out_dir)
    results: dict[str, dict] = {}
    if not summary_files:
        logger.warning("No GTDB-Tk summary files found under %s", out_dir)
        return results

    for sf in summary_files:
        try:
            df = io.read_csv(sf, sep="\t", header=0, dtype=str)
        except Exception as e:
            logger.warning("Failed to read summary file %s: %s", sf, e)
            continue
        # identify genome id column and taxonomy column
        id_col = None
        tax_col = None
        # optional ANI-related columns we may use as a fallback when the
        # dedicated ANI outputs are missing (e.g. when GTDB-Tk was run
        # with --skip_ani_screen).
        closest_ref_col = None
        closest_ani_col = None
        for c in df.columns:
            cl = c.lower()
            if "user_genome" in cl or ("genome" in cl and id_col is None):
                id_col = c
            # Prefer the *first* reasonable taxonomy column we see (e.g.
            # "classification" in GTDB summary files), instead of the last
            # one. This avoids accidentally picking helper columns such as
            # "classification_method" or free-text notes.
            if tax_col is None and "classification" in cl:
                tax_col = c
            if closest_ref_col is None and "closest_genome_reference" in cl:
                closest_ref_col = c
            if closest_ani_col is None and "closest_genome_ani" in cl:
                closest_ani_col = c
        # We only treat files that look like GTDB classify summary tables.
        if id_col is None or tax_col is None:
            logger.debug("Skipping non-classify summary file %s (id_col=%s, tax_col=%s)", sf, id_col, tax_col)
            continue

        for _, row in df.iterrows():
            gid = str(row[id_col])
            tax = str(row[tax_col]) if tax_col in row.index else ""
            entry: dict[str, object] = {"taxonomy": tax, "source_file": os.path.basename(sf)}
            # Attach a single representative ANI value based on the summary
            # table (typically closest_genome_ani), so that plotting can
            # still show an ANI heatmap even if the dedicated ANI screen was
            # skipped.
            if closest_ref_col is not None and closest_ani_col is not None:
                ref_id = row.get(closest_ref_col)
                ani_raw = row.get(closest_ani_col)
                if ref_id not in (None, "") and ani_raw not in (None, "", "N/A"):
                    try:
                        ani_val = float(str(ani_raw).rstrip("%"))
                    except Exception:
                        ani_val = None
                    if ani_val is not None:
                        entry["ani_summary"] = [{"other": ref_id, "ani": ani_val}]
            results[gid] = entry

    # try to parse ANI and placement outputs and attach to results
    try:
        ani_map = parse_ani_outputs(out_dir)
        plc_map = parse_placement_outputs(out_dir)
        # attach
        for gid in list(results.keys()):
            key = gid
            if key in ani_map:
                results[gid]["ani"] = ani_map[key]
            if key in plc_map:
                results[gid]["placement"] = plc_map[key]
    except Exception as e:
        logger.debug("Failed to parse ANI/placement outputs: %s", e)

    return results


def _find_files(out_dir: str, patterns: list[str]) -> list[str]:
    found: list[str] = []
    for pat in patterns:
        full = os.path.join(out_dir, "**", pat)
        found.extend(glob.glob(full, recursive=True))
    # deduplicate
    return sorted(set(found))


def parse_ani_outputs(out_dir: str) -> dict[str, list[dict]]:
    """Parse ANI-related TSV outputs and return mapping genome_id -> list of ANI hits.

    The parser is heuristic: it looks for TSV files containing 'ani' in the name
    or files named like '*ani*.tsv', then tries to find columns that represent
    query/reference and ANI values.
    """
    out: dict[str, list[dict]] = {}
    patterns = ["*ani*.tsv", "*ANI*.tsv", "*ani.tsv"]
    files = _find_files(out_dir, patterns)
    for f in files:
        try:
            df = io.read_csv(f, sep="\t", header=0, dtype=str)
        except Exception:
            continue
        cols = [c.lower() for c in df.columns]
        # heuristics for columns
        ani_cols = [c for c in df.columns if "ani" in c.lower() or "identity" in c.lower() or "pct" in c.lower()]
        id_cols = [c for c in df.columns if any(x in c.lower() for x in ("query", "reference", "genome", "seq", "contig"))]
        if not ani_cols or len(id_cols) < 2:
            # try assume columns[0], columns[1], columns with numeric
            if df.shape[1] >= 3:
                id_a = df.columns[0]
                id_b = df.columns[1]
                ani_col = df.columns[2]
            else:
                continue
        else:
            ani_col = ani_cols[0]
            # pick two id-like columns
            id_a = id_cols[0]
            id_b = id_cols[1] if len(id_cols) > 1 else id_cols[0]

        for _, row in df.iterrows():
            a = str(row.get(id_a, ""))
            b = str(row.get(id_b, ""))
            try:
                ani_val = float(row.get(ani_col, ""))
            except Exception:
                # try strip percent
                v = str(row.get(ani_col, "")).strip().rstrip('%')
                try:
                    ani_val = float(v)
                except Exception:
                    ani_val = None
            # normalize keys
            a_key = _strip_extensions(os.path.basename(a))
            b_key = _strip_extensions(os.path.basename(b))
            if ani_val is not None:
                out.setdefault(a_key, []).append({"other": b_key, "ani": ani_val})
                out.setdefault(b_key, []).append({"other": a_key, "ani": ani_val})

    return out


def parse_placement_outputs(out_dir: str) -> dict[str, list[dict]]:
    """Parse placement outputs (jplace or TSV) and return mapping genome_id -> placements.

    For jplace files, parse JSON and extract 'placements' entries mapping sequence names to placement info.
    For TSV, try to find columns with 'query'/'name' and 'edge'/'placement'/'likelihood'.
    """
    out: dict[str, list[dict]] = {}
    jplace_files = _find_files(out_dir, ["*.jplace"]) + _find_files(out_dir, ["*placement*.tsv", "*placements*.tsv"])
    for f in jplace_files:
        if f.lower().endswith('.jplace'):
            try:
                import json

                with io.open_read(f, 'r', encoding='utf-8') as fh:
                    j = json.load(fh)
                placements = j.get('placements', [])
                for p in placements:
                    names = p.get('n') or p.get('nm') or []
                    ps = p.get('p') or []
                    # p is list of placement tuples; take the first as best
                    best = None
                    if ps and isinstance(ps, list) and len(ps) > 0:
                        # p entries often like [edge_num, distal_length, length, like]
                        best = ps[0]
                    for name in names:
                        key = _strip_extensions(os.path.basename(str(name)))
                        out.setdefault(key, []).append({"jplace": os.path.basename(f), "placement": best})
            except Exception:
                continue
        else:
            # TSV placement-like
            try:
                df = io.read_csv(f, sep="\t", header=0, dtype=str)
            except Exception:
                continue
            cols = [c.lower() for c in df.columns]
            name_col = None
            place_col = None
            for c in df.columns:
                lc = c.lower()
                if any(x in lc for x in ("query", "name", "seq", "sequence")) and name_col is None:
                    name_col = c
                if any(x in lc for x in ("placement", "edge", "edge_num", "likelihood", "like")) and place_col is None:
                    place_col = c
            if name_col is None:
                continue
            for _, row in df.iterrows():
                name = str(row.get(name_col, ""))
                place = row.get(place_col) if place_col in row.index else None
                key = _strip_extensions(os.path.basename(name))
                out.setdefault(key, []).append({"file": os.path.basename(f), "placement": place})

    return out


__all__ = [
    "export_binsets_to_fasta",
    "run_gtdbtk_classify",
    "parse_gtdbtk_outputs",
]
