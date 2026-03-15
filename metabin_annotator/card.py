("""Run RGI (CARD) on a directory of protein FASTA files and plot
a stacked bar chart of resistance categories per bin.

Usage example:
  python -m metabin_annotator.card -i /path/to/faa_dir -o results/card_resistance_stacked.svg

Requirements: `rgi` available on PATH (or in active conda env), pandas, matplotlib.
""")

from __future__ import annotations

import argparse
import os
import subprocess
from collections import Counter, defaultdict
from glob import glob
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import metagenome_tool.core.io as io
from matplotlib.colors import ListedColormap, Normalize


def run_rgi_on_faa(faa_path: Path, outdir: Path) -> Path:
	outdir.mkdir(parents=True, exist_ok=True)
	prefix = outdir / faa_path.stem
	cmd = [
		"rgi",
		"main",
		"-i",
		str(faa_path),
		"-o",
		str(prefix),
		"--input_type",
		"protein",
		"--clean",
		"--local",
		"--alignment_tool",
		"DIAMOND",
	]
	print("Running:", " ".join(cmd))
	try:
		subprocess.run(cmd, check=True)
	except subprocess.CalledProcessError as e:
		print(f"rgi failed for {faa_path}: {e}", file=sys.stderr)
	# try to find a tabular output produced by rgi
	candidates = list(outdir.glob(f"{faa_path.stem}*"))
	for c in candidates:
		if c.suffix.lower() in {".txt", ".csv", ".tsv"}:
			return c
	# fallback: return the prefix (some rgi versions append .txt)
	return prefix.with_suffix(".txt")


def parse_rgi_table(table_path: Path) -> pd.DataFrame:
	try:
		df = io.read_csv(str(table_path), sep="\t", dtype=str, low_memory=False)
		return df
	except Exception:
		# try comma
		df = io.read_csv(str(table_path), sep=",", dtype=str, low_memory=False)
		return df


def detect_drug_column(df: pd.DataFrame) -> str | None:
	for col in df.columns:
		if "drug" in col.lower():
			return col
	return None


def aggregate_drug_classes(rgi_df: pd.DataFrame, drug_col: str) -> Counter:
	c = Counter()
	if drug_col is None:
		return c
	for val in rgi_df[drug_col].fillna(""):
		if not val:
			continue
		# some entries are semicolon-separated lists
		parts = [p.strip() for p in str(val).split(";") if p.strip()]
		for p in parts:
			c[p] += 1
	return c


def detect_mechanism_column(df: pd.DataFrame) -> str | None:
	for col in df.columns:
		if "mechan" in col.lower() or "mechanism" in col.lower():
			return col
	return None


def aggregate_mechanisms(rgi_df: pd.DataFrame, mech_col: str) -> Counter:
	c = Counter()
	if mech_col is None:
		return c
	for val in rgi_df[mech_col].fillna(""):
		if not val:
			continue
		parts = [p.strip() for p in str(val).split(";") if p.strip()]
		for p in parts:
			c[p] += 1
	return c


def build_matrix(counts_per_bin: dict[str, Counter]) -> pd.DataFrame:
	all_keys = set()
	for c in counts_per_bin.values():
		all_keys.update(c.keys())
	columns = sorted(all_keys)
	rows = []
	index = []
	for bin_name, counter in counts_per_bin.items():
		row = [counter.get(k, 0) for k in columns]
		rows.append(row)
		index.append(bin_name)
	mat = pd.DataFrame(rows, index=index, columns=columns)
	return mat


def get_npg_palette(n: int) -> list[str]:
	"""Return a list of `n` hex colors from the ggsci 'npg' palette.
	Attempts to call Rscript and use ggsci::pal_npg; if that fails,
	returns a reasonable fallback palette.
	"""
	try:
		# Use Rscript to get palette colors if R and ggsci are available
		r_expr = (
			"options(width=200);"
			"suppressMessages(library(ggsci));"
			"cols <- ggsci::pal_npg('npg')(%d);"
			"cat(paste(cols, collapse='\\n'))"
		) % (n if n > 0 else 1)
		res = subprocess.run(["Rscript", "-e", r_expr], capture_output=True, text=True, check=True)
		out = [line.strip() for line in res.stdout.splitlines() if line.strip()]
		if len(out) >= n:
			return out[:n]
		elif out:
			# if R returned fewer colors, repeat as needed
			return [out[i % len(out)] for i in range(n)]
	except Exception:
		pass
	# Fallback approximate NPG palette (hex without alpha)
	fallback = [
		"#E64B35",
		"#4DBBD5",
		"#00A087",
		"#3C5488",
		"#F39B7F",
		"#8491B4",
		"#91D1C2",
		"#DC0000",
		"#7E6148",
		"#B09C85",
	]
	return [fallback[i % len(fallback)] for i in range(n)]


def plot_stacked(df: pd.DataFrame, out_svg: Path) -> None:
	if df.empty:
		print("No data to plot.")
		return
	# adjust figure size based on number of bins to avoid cramped x-axis
	n_bins = max(1, df.shape[0])
	fig_width = max(10, min(24, int(n_bins * 0.6)))
	fig_height = 6
	fig, ax = plt.subplots(figsize=(fig_width, fig_height))
	# use NPG palette (ggsci) for stacked bars
	colors = get_npg_palette(len(df.columns))
	df.plot(kind="bar", stacked=True, width=0.8, ax=ax, color=colors)
	ax.set_ylabel("Resistance hit counts")
	ax.set_xlabel("Bin")
	# place legend outside the plot on the right, use small font and multiple columns
	n_legend_cols = max(1, int(len(df.columns) / 10) + 1)
	ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), ncol=n_legend_cols, fontsize="small", frameon=False)
	# leave room on the right for the legend
	plt.subplots_adjust(right=0.72)
	out_svg.parent.mkdir(parents=True, exist_ok=True)
	plt.savefig(out_svg, format="svg", bbox_inches="tight")
	plt.close(fig)
	print(f"Saved stacked plot to {out_svg}")


def plot_mechanism_bubble(mech_counts: dict[str, Counter], out_svg: Path) -> None:
	# mech_counts: {bin_name: Counter({mechanism: count})}
	if not mech_counts:
		print("No mechanism data to plot.")
		return
	# collect mechanisms and bins
	all_mechs = set()
	for c in mech_counts.values():
		all_mechs.update(c.keys())
	if not all_mechs:
		print("No mechanisms found in data.")
		return
	bins = list(mech_counts.keys())
	mechs = sorted(all_mechs, key=lambda m: -sum(mech_counts[b].get(m, 0) for b in bins))
	# build matrix
	mat = pd.DataFrame(0, index=mechs, columns=bins)
	for b in bins:
		for m, v in mech_counts[b].items():
			mat.at[m, b] = v
	# prepare plot positions
	fig_w = max(8, min(24, int(len(bins) * 0.6)))
	fig_h = max(6, int(len(mechs) * 0.25) + 4)
	fig, ax = plt.subplots(figsize=(fig_w, fig_h))
	x_pos = range(len(bins))
	y_pos = range(len(mechs))
	# scatter points
	sizes = []
	xs = []
	ys = []
	vals = []
	for i, b in enumerate(bins):
		for j, m in enumerate(mechs):
			v = mat.at[m, b]
			if v <= 0:
				continue
			xs.append(i)
			ys.append(j)
			vals.append(v)
	# scale sizes for visibility
	maxv = max(vals) if vals else 1
	scales = [max(20, int(300 * (v / maxv))) for v in vals]
	# color by counts using a ListedColormap from the NPG palette
	if vals:
		cmap = ListedColormap(get_npg_palette(min(10, len(vals))))
		norm = Normalize(vmin=min(vals), vmax=max(vals))
		sc = ax.scatter(xs, ys, s=scales, c=vals, cmap=cmap, norm=norm, alpha=0.8, edgecolors='k')
	else:
		sc = ax.scatter(xs, ys, s=scales, c='grey', alpha=0.8, edgecolors='k')
	# labels and ticks
	ax.set_xticks(list(x_pos))
	ax.set_xticklabels(bins, rotation=45, ha='right')
	ax.set_yticks(list(y_pos))
	ax.set_yticklabels(mechs)
	ax.set_xlabel('Bin')
	ax.set_ylabel('Resistance mechanism')
	plt.colorbar(sc, ax=ax, label='Counts')
	out_svg.parent.mkdir(parents=True, exist_ok=True)
	plt.tight_layout()
	plt.savefig(out_svg, format='svg', bbox_inches='tight')
	plt.close(fig)
	print(f"Saved mechanism bubble plot to {out_svg}")


def detect_gene_column(df: pd.DataFrame) -> str | None:
	# heuristics to find gene/ARO column
	for col in df.columns:
		lc = col.lower()
		if "aro" in lc or "gene" in lc or "best_hit" in lc or "amr" in lc:
			return col
	return None


def aggregate_genes(rgi_df: pd.DataFrame, gene_col: str) -> Counter:
	c = Counter()
	if gene_col is None:
		return c
	for val in rgi_df[gene_col].fillna(""):
		if not val:
			continue
		# some fields may contain multiple entries separated by ';'
		parts = [p.strip() for p in str(val).split(";") if p.strip()]
		for p in parts:
			c[p] += 1
	return c


def plot_gene_stacked_and_richness(gene_counts: dict[str, Counter], out_svg: Path, top_n: int = 20) -> None:
	# gene_counts: {bin: Counter({gene: count})}
	if not gene_counts:
		print("No gene data to plot.")
		return
	# build dataframe
	all_genes = set()
	for c in gene_counts.values():
		all_genes.update(c.keys())
	if not all_genes:
		print("No genes found.")
		return
	# compute total per gene across bins and select top_n
	totals = Counter()
	for b, c in gene_counts.items():
		for g, v in c.items():
			totals[g] += v
	most_common = [g for g, _ in totals.most_common(top_n)]
	# build matrix with 'Other'
	bins = list(gene_counts.keys())
	cols = most_common + ["Other"]
	mat = pd.DataFrame(0, index=bins, columns=cols)
	for b in bins:
		for g, v in gene_counts[b].items():
			if g in most_common:
				mat.at[b, g] = v
			else:
				mat.at[b, "Other"] += v
	# richness per bin (unique genes)
	richness = {b: len([g for g in gene_counts[b].keys() if gene_counts[b][g] > 0]) for b in bins}
	# plotting: create two separate plots to avoid overlap
	out_svg.parent.mkdir(parents=True, exist_ok=True)

	# 1) stacked bar of gene abundance (top N + Other)
	fig_w = max(10, min(24, int(len(bins) * 0.6)))
	fig_h = 6
	fig_ab, ax_ab = plt.subplots(figsize=(fig_w, fig_h))
	# use NPG palette for gene abundance stacked bars
	ab_colors = get_npg_palette(len(mat.columns))
	mat.plot(kind="bar", stacked=True, ax=ax_ab, width=0.8, color=ab_colors)
	ax_ab.set_ylabel("Gene hit counts")
	ax_ab.set_xticklabels(bins, rotation=45, ha='right')
	ax_ab.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize="small", frameon=False)
	plt.subplots_adjust(right=0.72)
	abundance_out = out_svg.with_name(out_svg.stem + "_abundance.svg")
	plt.savefig(abundance_out, format='svg', bbox_inches='tight')
	plt.close(fig_ab)
	print(f"Saved gene abundance stacked plot to {abundance_out}")

	# 2) richness (unique genes) as a separate plot
	fig_h2 = 4
	fig_rich, ax_rich = plt.subplots(figsize=(fig_w, fig_h2))
	ax_rich.bar(range(len(bins)), [richness[b] for b in bins], color="grey")
	ax_rich.set_xticks(range(len(bins)))
	ax_rich.set_xticklabels(bins, rotation=45, ha='right')
	ax_rich.set_ylabel("Unique genes")
	plt.tight_layout()
	richness_out = out_svg.with_name(out_svg.stem + "_richness.svg")
	plt.savefig(richness_out, format='svg', bbox_inches='tight')
	plt.close(fig_rich)
	print(f"Saved gene richness plot to {richness_out}")


def plot_sankey(matrix: pd.DataFrame, out_html: Path, out_png: Path | None = None) -> None:
    """Plot a Sankey diagram from a counts matrix (rows=bins, cols=classes).

    Saves an interactive HTML file; if `out_png` provided and kaleido available,
    also attempts to save a static PNG.
    """
    if matrix.empty:
        print("No data for Sankey diagram.")
        return
    try:
        import plotly.graph_objects as go
    except Exception:
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'plotly'])
            import plotly.graph_objects as go
        except Exception as e:
            print("Failed to import or install plotly for Sankey:", e)
            return

    bins = list(matrix.index.astype(str))
    classes = list(matrix.columns.astype(str))
    labels = bins + classes
    source = []
    target = []
    value = []
    for i, b in enumerate(bins):
        for j, c in enumerate(classes):
            v = int(matrix.at[b, c]) if c in matrix.columns and b in matrix.index else 0
            if v > 0:
                source.append(i)
                target.append(len(bins) + j)
                value.append(v)

    if not value:
        print("No links to draw in Sankey (all zero matrix).")
        return

    sankey = go.Sankey(node=dict(label=labels, pad=15, thickness=15), link=dict(source=source, target=target, value=value))
    fig = go.Figure(sankey)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.write_html(str(out_html))
        print(f"Saved Sankey HTML to {out_html}")
    except Exception as e:
        print("Failed to write Sankey HTML:", e)

    if out_png:
        try:
            # try to write static image via kaleido
            fig.write_image(str(out_png))
            print(f"Saved Sankey PNG to {out_png}")
        except Exception:
            try:
                subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'kaleido'])
                fig.write_image(str(out_png))
                print(f"Saved Sankey PNG to {out_png}")
            except Exception as e:
                print("Failed to write Sankey PNG (kaleido missing or error):", e)


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description="Run CARD/RGI on bins and plot stacked resistance categories")
	p.add_argument("-i", "--input-dir", required=True, help="Directory containing .faa protein files (one per bin)")
	p.add_argument("-o", "--output-svg", required=True, help="Path to output stacked SVG plot")
	p.add_argument("--rgi-outdir", default="results/card_rgi", help="Directory to store rgi outputs")
	p.add_argument("--skip-rgi", action="store_true", help="Skip running rgi and parse existing outputs in --rgi-outdir")
	p.add_argument("--sankey-out", help="Write a Sankey diagram (HTML). If path ends with .png also attempts PNG export")
	args = p.parse_args(argv)

	inp = Path(args.input_dir)
	out_svg = Path(args.output_svg)
	rgi_outdir = Path(args.rgi_outdir)

	faa_files = sorted(inp.glob("*.faa")) + sorted(inp.glob("*.fa"))
	if not faa_files:
		print(f"No .faa/.fa files found in {inp}")
		return 1

	counts_per_bin: dict[str, Counter] = {}

	for faa in faa_files:
		bin_name = faa.stem
		print(f"Processing {bin_name}")
		if not args.skip_rgi:
			out_table = run_rgi_on_faa(faa, rgi_outdir)
		else:
			# try to find existing rgi table
			possible = list(rgi_outdir.glob(f"{faa.stem}*"))
			out_table = None
			for c in possible:
				if c.suffix.lower() in {".txt", ".csv", ".tsv"}:
					out_table = c
					break
			if out_table is None:
				print(f"No existing RGI output for {faa.stem} in {rgi_outdir}", file=sys.stderr)
				counts_per_bin[bin_name] = Counter()
				continue

		if not out_table.exists():
			print(f"RGI output not found: {out_table}", file=sys.stderr)
			counts_per_bin[bin_name] = Counter()
			continue

		try:
			df = parse_rgi_table(out_table)
		except Exception as e:
			print(f"Failed to parse {out_table}: {e}", file=sys.stderr)
			counts_per_bin[bin_name] = Counter()
			continue

		drug_col = detect_drug_column(df)
		if drug_col is None:
			print(f"No drug-class-like column detected in {out_table}; available columns: {df.columns.tolist()}")
			counts_per_bin[bin_name] = Counter()
			continue

		c = aggregate_drug_classes(df, drug_col)
		counts_per_bin[bin_name] = c

	matrix = build_matrix(counts_per_bin)
	# save counts table
	counts_tsv = out_svg.with_suffix(".tsv")
	matrix.to_csv(counts_tsv, sep="\t")
	print(f"Wrote counts matrix to {counts_tsv}")

	plot_stacked(matrix, out_svg)
	# optional Sankey diagram
	if getattr(args, 'sankey_out', None):
		sankey_path = Path(args.sankey_out)
		sankey_png = sankey_path.with_suffix('.png') if sankey_path.suffix.lower() == '.html' else (sankey_path if sankey_path.suffix.lower() == '.png' else None)
		try:
			plot_sankey(matrix, sankey_path if sankey_path.suffix.lower() in {'.html','.htm'} else sankey_path.with_suffix('.html'), out_png=(sankey_png))
		except Exception as e:
			print('Failed to generate Sankey diagram:', e)
	# also build and plot mechanisms bubble
	mech_counts_per_bin = {}
	for b in counts_per_bin:
		# attempt to reuse existing parsed RGI tables in rgi_outdir
		possible = list(rgi_outdir.glob(f"{b}*"))
		mech_counts_per_bin[b] = Counter()
		for c in possible:
			if c.suffix.lower() in {".txt", ".csv", ".tsv"}:
				try:
					df = parse_rgi_table(c)
					mech_col = detect_mechanism_column(df)
					if mech_col:
						mech_counts_per_bin[b].update(aggregate_mechanisms(df, mech_col))
				except Exception:
					continue
	# save and plot mechanism bubble
	mech_out = out_svg.with_name(out_svg.stem + "_mechanism_bubble.svg")
	plot_mechanism_bubble(mech_counts_per_bin, mech_out)

	# build and plot gene abundance / richness
	gene_counts_per_bin = {}
	for b in counts_per_bin:
		possible = list(rgi_outdir.glob(f"{b}*"))
		gene_counts_per_bin[b] = Counter()
		for c in possible:
			if c.suffix.lower() in {".txt", ".csv", ".tsv"}:
				try:
					df = parse_rgi_table(c)
					gene_col = detect_gene_column(df)
					if gene_col:
						gene_counts_per_bin[b].update(aggregate_genes(df, gene_col))
				except Exception:
					continue
	gene_out = out_svg.with_name(out_svg.stem + "_gene_abundance_richness.svg")
	plot_gene_stacked_and_richness(gene_counts_per_bin, gene_out)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())

