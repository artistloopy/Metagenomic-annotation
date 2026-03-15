"""VFDB analysis utilities: build DB, search samples, aggregate categories,
and plot stacked bar charts of virulence factor categories per sample.

Usage (example):
  python -m metabin_annotator.vfdb --input-dir samples_faa --vfdb-dir /data/vfdb \
      --out-dir results/vfdb --db-set AB --threads 4

The script will try to use `diamond` if available, otherwise fall back to
BLAST+ (`makeblastdb`/`blastp`).
"""
from __future__ import annotations

import argparse
import collections
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import metagenome_tool.core.io as io
try:
    import seaborn as sns
except Exception:
    sns = None


def parse_vfdb_header(header: str) -> Tuple[str, str, str]:
    """Parse a VFDB protein header line and return (seqid, gene, category).

    Example header:
    >VFG037176(gb|WP_001081735) (plc1) phospholipase C [Phospholipase C (VF0470) - Exotoxin (VFC0235)] [Acinetobacter baumannii ACICU]
    We extract seqid='VFG037176', gene='plc1', category='Exotoxin'
    """
    h = header.lstrip("> ").strip()
    # seq id is the first token up to '(' or whitespace
    m = re.match(r"(\S+)", h)
    seqid = m.group(1) if m else h

    # gene name: appears in parentheses e.g. (plc1)
    gene = ""
    gm = re.search(r"\(([^)]+)\)\s+([^\[]+)", h)
    if gm:
        gene = gm.group(1).strip()
    else:
        # fallback: look for second token
        parts = h.split()
        gene = parts[1] if len(parts) > 1 else ""

    # find first bracket group and take the part after '-' as category if present
    cat = "Unknown"
    brackets = re.findall(r"\[(.*?)\]", h)
    if brackets:
        first = brackets[0]
        # often in format 'Phospholipase C (VF0470) - Exotoxin (VFC0235)'
        if " - " in first:
            right = first.split(" - ", 1)[1]
        else:
            right = first
        # category name before any parenthesis
        cat = re.sub(r"\s*\(.*\)", "", right).strip()

    return seqid, gene, cat


def find_executable(names: Iterable[str]) -> Optional[str]:
    for n in names:
        p = shutil.which(n)
        if p:
            return p
    return None


def run(cmd: List[str], check=True) -> subprocess.CompletedProcess:
    print("Running:", " ".join(cmd))
    return subprocess.run(cmd, check=check)


def build_db(vfdb_fasta: str, db_prefix: str, use_diamond: bool = True) -> str:
    """Build sequence search database. Returns db path usable by tool.
    If diamond is available and use_diamond, builds a .dmnd database and
    returns its prefix; otherwise builds a BLAST DB and returns the fasta path.
    """
    vfdb_fasta = str(vfdb_fasta)
    db_prefix = str(db_prefix)
    if use_diamond and find_executable(["diamond"]):
        dmnd = db_prefix + ".dmnd"
        if not Path(dmnd).exists():
            run(["diamond", "makedb", "--in", vfdb_fasta, "-d", db_prefix])
        return db_prefix
    # fallback to makeblastdb
    if find_executable(["makeblastdb"]):
        # makeblastdb will create files alongside the fasta
        run(["makeblastdb", "-in", vfdb_fasta, "-dbtype", "prot", "-out", db_prefix])
        return db_prefix
    raise RuntimeError("Neither diamond nor makeblastdb found in PATH")


def search_with_diamond(db_prefix: str, query_fasta: str, out_tsv: str, threads: int = 1, evalue: float = 1e-5) -> None:
    run(["diamond", "blastp", "-d", db_prefix, "-q", query_fasta, "-o", out_tsv,
         "-f", "6", "qseqid", "sseqid", "pident", "evalue", "bitscore", "stitle",
         "--threads", str(threads), "--evalue", str(evalue)])


def search_with_blast(db_prefix: str, query_fasta: str, out_tsv: str, threads: int = 1, evalue: float = 1e-5) -> None:
    run(["blastp", "-query", query_fasta, "-db", db_prefix, "-out", out_tsv,
         "-outfmt", "6 qseqid sseqid pident evalue bitscore stitle",
         "-num_threads", str(threads), "-evalue", str(evalue)])


def parse_hits_tsv(path: str, top: int = 1) -> Dict[str, str]:
    """Parse tabular hits and return mapping query->category using top N hits.
    We choose the best hit per query (first line assumed best from tool)."""
    mapping: Dict[str, str] = {}
    if not Path(path).exists():
        return mapping
    with io.open_read(path) as fh:
        for line in fh:
            parts = line.rstrip().split("\t")
            if len(parts) < 6:
                continue
            qid, sid, pident, evalue, bitscore, stitle = parts[:6]
            if qid in mapping:
                continue
            # parse stitle to get category
            _, _, cat = parse_vfdb_header(stitle)
            mapping[qid] = cat
    return mapping


def analyze_samples(input_dir: str, vfdb_fasta: str, db_prefix: str, out_dir: str,
                    threads: int = 1, evalue: float = 1e-5, use_diamond: bool = True) -> pd.DataFrame:
    input_dir = Path(input_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    db = build_db(vfdb_fasta, db_prefix, use_diamond=use_diamond)

    samples = sorted([p for p in input_dir.iterdir() if p.suffix in ('.faa', '.fa', '.fasta')])
    rows: List[Tuple[str, str, int]] = []  # sample, category, count

    for sample in samples:
        sample_name = sample.stem
        # skip empty files to avoid external tool errors
        try:
            if sample.stat().st_size == 0:
                print(f"Skipping empty input file: {sample}")
                continue
        except OSError:
            print(f"Cannot stat file, skipping: {sample}")
            continue
        out_tsv = out_dir / f"{sample_name}.vfdb.m8"
        if use_diamond and find_executable(["diamond"]):
            search_with_diamond(db, str(sample), str(out_tsv), threads=threads, evalue=evalue)
        else:
            search_with_blast(db, str(sample), str(out_tsv), threads=threads, evalue=evalue)

        mapping = parse_hits_tsv(str(out_tsv))
        counter = collections.Counter(mapping.values())
        for cat, cnt in counter.items():
            rows.append((sample_name, cat, cnt))

    df = pd.DataFrame(rows, columns=["sample", "category", "count"]) if rows else pd.DataFrame(columns=["sample", "category", "count"])
    if not df.empty:
        pivot = df.pivot_table(index='sample', columns='category', values='count', aggfunc='sum', fill_value=0)
        return pivot
    return pd.DataFrame()


def plot_stacked_bar(df: pd.DataFrame, out_png: str, figsize=(10, 6)) -> None:
    if df.empty:
        print("No results to plot")
        return
    # Ensure consistent ordering
    df_plot = df.copy()
    df_plot.sort_index(inplace=True)
    ax = df_plot.plot(kind='bar', stacked=True, figsize=figsize)
    ax.set_ylabel('VF counts')
    ax.set_xlabel('Sample')
    ax.legend(title='Category', bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    try:
        plt.savefig(out_png, format='svg', dpi=150)
    except Exception:
        plt.savefig(out_png, dpi=150)
    print(f"Saved stacked bar plot to {out_png}")


def plot_heatmap(df: pd.DataFrame, out_png: str, normalize: bool = True, figsize=(8, 6), cmap: str = 'viridis') -> None:
    """Plot a heatmap of categories (columns) x samples (rows).
    If normalize is True, convert rows to percentages of each sample.
    """
    if df.empty:
        print("No results to plot (heatmap)")
        return
    data = df.copy()
    if normalize:
        # convert to percent per-sample
        row_sums = data.sum(axis=1).replace(0, np.nan)
        data = data.div(row_sums, axis=0).fillna(0) * 100

    plt.figure(figsize=figsize)
    if sns is not None:
        sns.heatmap(data, cmap=cmap, robust=True)
    else:
        plt.imshow(data.values, aspect='auto', cmap=cmap)
        plt.yticks(range(len(data.index)), data.index)
        plt.xticks(range(len(data.columns)), data.columns, rotation=90)
        plt.colorbar()
    plt.xlabel('Category')
    plt.ylabel('Sample')
    title = 'VF category heatmap (percent per-sample)' if normalize else 'VF category heatmap (counts)'
    plt.title(title)
    plt.tight_layout()
    try:
        plt.savefig(out_png, format='svg', dpi=150)
    except Exception:
        plt.savefig(out_png, dpi=150)
    plt.close()
    print(f"Saved heatmap to {out_png}")


def plot_clustermap(df: pd.DataFrame, out_png: str, normalize: bool = True, cmap: str = 'viridis', method: str = 'average', metric: str = 'euclidean') -> None:
    """Plot a hierarchical clustered heatmap (seaborn clustermap if available).
    Falls back to a simple clustered rows/columns ordering using scipy if seaborn missing.
    """
    if df.empty:
        print("No results to plot (clustermap)")
        return
    data = df.copy()
    if normalize:
        row_sums = data.sum(axis=1).replace(0, np.nan)
        data = data.div(row_sums, axis=0).fillna(0) * 100

    if sns is not None:
        try:
            cg = sns.clustermap(data, cmap=cmap, method=method, metric=metric, figsize=(10, 10))
            cg.fig.suptitle('VF category clustermap (percent per-sample)')
            try:
                cg.fig.savefig(out_png, format='svg', dpi=150)
            except Exception:
                cg.fig.savefig(out_png, dpi=150)
            plt.close()
            print(f"Saved clustermap to {out_png}")
            return
        except Exception as e:
            print(f"seaborn clustermap failed: {e}, falling back to simple heatmap")

    # fallback: simple heatmap (no clustering)
    plot_heatmap(data, out_png, normalize=False, figsize=(8, 6), cmap=cmap)


def parse_vfdb_fasta_lengths(vfdb_fasta: str) -> Dict[str, Tuple[int, str]]:
    """Parse VFDB fasta and return mapping seqid -> (length, header).
    Returns a dict mapping the parsed seqid (from header) to tuple(length, header_line).
    """
    res: Dict[str, Tuple[int, str]] = {}
    p = Path(vfdb_fasta)
    if not p.exists():
        return res
    cur_id = None
    cur_header = None
    cur_len = 0
    with p.open() as fh:
        for line in fh:
            line = line.rstrip('\n')
            if not line:
                continue
            if line.startswith('>'):
                if cur_id is not None:
                    res[cur_id] = (cur_len, cur_header)
                cur_header = line
                seqid, _, _ = parse_vfdb_header(line)
                # normalize seqid token
                cur_id = seqid.split('|')[0]
                cur_len = 0
            else:
                cur_len += len(line.strip())
        if cur_id is not None:
            res[cur_id] = (cur_len, cur_header)
    return res


def collect_sseq_counts(out_dir: str) -> Dict[str, int]:
    """Scan all *.vfdb.m8 in out_dir and count hits per subject id (sseqid).
    Returns mapping sseqid->count.
    """
    counts = collections.Counter()
    od = Path(out_dir)
    if not od.exists():
        return {}
    for p in od.glob('*.vfdb.m8'):
        try:
            with p.open() as fh:
                for line in fh:
                    parts = line.rstrip('\n').split('\t')
                    if len(parts) < 2:
                        continue
                    qid, sid = parts[0], parts[1]
                    # normalize sid token
                    sid_norm = sid.split('|')[0].lstrip('>')
                    counts[sid_norm] += 1
        except Exception:
            continue
    return dict(counts)


def plot_vf_structures(vfdb_fasta: str, out_dir: str, out_svg: str, top_n: int = 10, figsize=(10, 6), cmap='plasma') -> None:
    """Plot schematic protein structures for top N VFDB sequences by hit count.
    - Parses VFDB fasta for sequence lengths
    - Scans out_dir for *.vfdb.m8 to count hits per subject
    - Selects top_n sequences and draws horizontal bars scaled to length
    - Colors bars by total hit count
    Saves output to `out_svg` (SVG format).
    """
    lengths = parse_vfdb_fasta_lengths(vfdb_fasta)
    counts = collect_sseq_counts(out_dir)
    if not counts:
        print('No VFDB m8 hit files found; skipping structure plot')
        return

    # pair up available sequences
    rows = []  # (seqid, length, count, header)
    for sid, cnt in counts.items():
        if sid in lengths:
            ln, hdr = lengths[sid]
        else:
            # unknown length: skip or set small placeholder
            ln, hdr = (0, sid)
        rows.append((sid, ln, cnt, hdr))

    if not rows:
        print('No matching VFDB sequences found; skipping structure plot')
        return

    rows.sort(key=lambda x: x[2], reverse=True)
    top = rows[:top_n]

    # prepare plotting
    seq_ids = [r[0] for r in top]
    lengths_list = [r[1] for r in top]
    counts_list = [r[2] for r in top]

    # scale lengths to reasonable plotting width
    max_len = max(lengths_list) if lengths_list else 1
    norm_lengths = [float(l) / max_len for l in lengths_list]

    # colormap by counts
    cmap_obj = plt.get_cmap(cmap)
    max_cnt = max(counts_list)
    colors = [cmap_obj(0.2 + 0.8 * (c / max_cnt)) for c in counts_list]

    fig, ax = plt.subplots(figsize=figsize)
    y_positions = list(range(len(seq_ids)))
    bar_heights = 0.6

    # Draw rectangle proportional to normalized length
    for i, (sid, ln, cnt, hdr) in enumerate(top):
        width = norm_lengths[i]
        ax.barh(y_positions[i], width, height=bar_heights, color=colors[i], align='center')
        # annotate with actual length and count
        txt = f"{sid} ({ln} aa)  hits={cnt}"
        ax.text(width + 0.02, y_positions[i], txt, va='center', fontsize=8)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(seq_ids)
    ax.set_xlabel('Relative sequence length')
    ax.set_ylabel('Sequence ID')
    ax.set_title(f'Top {len(top)} VF sequences by hit count')
    ax.invert_yaxis()
    plt.tight_layout()
    try:
        fig.savefig(out_svg, format='svg', dpi=150)
        print(f'Saved VF structure diagram to {out_svg}')
    except Exception as e:
        print(f'Failed to save VF structure SVG: {e}')
    plt.close(fig)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run VFDB searches and plot stacked category counts")
    parser.add_argument('--input-dir', required=True, help='Directory containing sample protein FASTA files (.faa/.fa)')
    parser.add_argument('--vfdb-dir', default='/data/vfdb', help='Directory with VFDB fasta files')
    parser.add_argument('--db-set', choices=['A', 'B', 'AB'], default='AB', help='Which VFDB set to use')
    parser.add_argument('--out-dir', default='results/vfdb', help='Output directory')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--evalue', type=float, default=1e-5)
    parser.add_argument('--use-diamond', action='store_true', help='Force using DIAMOND if available')
    args = parser.parse_args(argv)

    vfdb_dir = Path(args.vfdb_dir)
    if args.db_set == 'A':
        vfdb_fasta = vfdb_dir / 'VFDB_setA_pro.fas'
    elif args.db_set == 'B':
        vfdb_fasta = vfdb_dir / 'VFDB_setB_pro.fas'
    else:
        # prefer combined name if present, otherwise use setB
        combined = vfdb_dir / 'VFDB_setAB_pro.fas'
        vfdb_fasta = combined if combined.exists() else vfdb_dir / 'VFDB_setB_pro.fas'

    if not vfdb_fasta.exists():
        print(f"VFDB fasta not found: {vfdb_fasta}")
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_prefix = str(out_dir / 'vfdb_db')

    df = analyze_samples(args.input_dir, str(vfdb_fasta), db_prefix, str(out_dir), threads=args.threads, evalue=args.evalue, use_diamond=args.use_diamond)
    plot_file = out_dir / 'vfdb_stacked_bar.svg'
    plot_stacked_bar(df, str(plot_file))

    # save aggregated table
    agg_file = out_dir / 'vfdb_category_counts.tsv'
    if not df.empty:
        df.to_csv(agg_file, sep='\t')
        print(f"Saved counts to {agg_file}")
        # produce heatmap (normalized per-sample) and clustermap
        heatmap_file = out_dir / 'vfdb_heatmap_normalized.svg'
        clustermap_file = out_dir / 'vfdb_clustermap_normalized.svg'
        try:
            plot_heatmap(df, str(heatmap_file), normalize=True)
        except Exception as e:
            print(f"Failed to create heatmap: {e}")
        try:
            plot_clustermap(df, str(clustermap_file), normalize=True)
        except Exception as e:
            print(f"Failed to create clustermap: {e}")
        # produce VF structure SVG for top N sequences
        try:
            vf_struct_file = out_dir / 'vfdb_vf_structures.svg'
            plot_vf_structures(str(vfdb_fasta), str(out_dir), str(vf_struct_file), top_n=10)
        except Exception as e:
            print(f"Failed to create VF structure diagram: {e}")
    else:
        print("No hits found; no table written.")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
