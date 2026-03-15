"""Utilities for summarizing run_dbcan results and plotting overall stacked bars.

This module provides a simple helper `plot_dbcan_stacked` that scans a
directory of run_dbcan output folders (one folder per sample) or a single
run_dbcan output folder, extracts CAZy family hits (from overview/diamond/hmmer
outputs) and draws a stacked bar plot of family composition per sample.

The parser is permissive: it prefers an `overview` file if present, falls
back to parsing `diamond` output (CAZy hits) or `hmmer` outputs.
"""
import os
import re
import subprocess
import shutil
import time
import logging
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import MDS
from scipy import stats
import math
import metagenome_tool.core.io as io


def _extract_family_from_cazy_id(cazy_id):
	"""Return family prefix from CAZy accession-like string (e.g. GH5 -> GH).
	If no obvious prefix found, return the original string.
	"""
	if not isinstance(cazy_id, str):
		return None
	m = re.match(r"^([A-Za-z]+)", cazy_id)
	if m:
		return m.group(1)
	return cazy_id


def _parse_overview(path):
	"""Parse an overview-like TSV. Try to find a column that contains CAZy fams.
	Returns a list of family codes found.
	"""
	try:
		df = io.read_csv(path, sep='\t', comment='#', dtype=str)
	except Exception:
		return []
	# heuristics: look for a column name containing 'family' or 'CAZy' or 'cazy'
	for col in df.columns:
		low = str(col).lower()
		if 'family' in low or 'cazy' in low or 'caz' in low:
			vals = df[col].dropna().astype(str).tolist()
			fams = []
			for v in vals:
				# allow multiple families delimited by ';' or ','
				parts = re.split('[;, ]+', v)
				for p in parts:
					f = _extract_family_from_cazy_id(p)
					if f:
						fams.append(f)
			return fams
	# fallback: try every column for family-like tokens
	for col in df.columns:
		vals = df[col].dropna().astype(str).tolist()
		fams = []
		for v in vals:
			parts = re.split('[;, ]+', v)
			for p in parts:
				f = _extract_family_from_cazy_id(p)
				if f and len(f) <= 4:
					fams.append(f)
		if fams:
			return fams
	return []


def _parse_diamond(path):
	"""Parse diamond tabular output (6-column blast6-like) and extract CAZy IDs.
	Returns list of family prefixes.
	"""
	fams = []
	try:
		with io.open_read(path, 'r') as fh:
			for line in fh:
				if not line.strip():
					continue
				parts = line.strip().split('\t')
				if len(parts) < 2:
					continue
				target = parts[1]
				# sometimes the CAZy id is like 'GH5|...' or 'GH5'
				tok = target.split('|')[0].split(';')[0]
				f = _extract_family_from_cazy_id(tok)
				if f:
					fams.append(f)
	except Exception:
		return []
	return fams


def _parse_hmmer(path):
	"""Parse a hmmer-style output (tabbed) and extract profile names, then families.
	Returns list of family prefixes.
	"""
	fams = []
	try:
		with io.open_read(path, 'r') as fh:
			for line in fh:
				if line.startswith('#') or not line.strip():
					continue
				parts = line.strip().split('\t')
				if not parts:
					continue
				prof = parts[0]
				prof = prof.split('.')[0]
				f = _extract_family_from_cazy_id(prof)
				if f:
					fams.append(f)
	except Exception:
		return []
	return fams


def plot_dbcan_stacked(results_root, output_file='results/dbcan_stacked.svg', top_n=12, normalize='count', palette='npg'):
	"""Scan `results_root` for per-sample run_dbcan outputs and plot stacked bar.

	results_root: directory containing either per-sample subdirs or run_dbcan files
	output_file: path to save SVG/PNG
	top_n: keep top N families, aggregate others as 'Other'
	normalize: 'count' or 'fraction'
	palette: named palette or seaborn palette name
	"""
	# find sample folders
	samples = []
	if os.path.isdir(results_root):
		# if directory contains files like diamond.out/hmmer.out, treat it as single sample
		entries = [os.path.join(results_root, p) for p in os.listdir(results_root)]
		has_direct_output = any(re.search(r'diamond|hmmer|overview', os.path.basename(p), re.I) for p in entries)
		if has_direct_output:
			samples = [(os.path.basename(results_root.rstrip('/')), results_root)]
		else:
			# scan subdirectories
			for name in sorted(os.listdir(results_root)):
				p = os.path.join(results_root, name)
				if os.path.isdir(p):
					samples.append((name, p))
	else:
		raise FileNotFoundError(results_root)

	counts = {}
	for name, folder in samples:
		fam_list = []
		# prefer overview files
		found = False
		for fname in os.listdir(folder):
			low = fname.lower()
			if 'overview' in low:
				fam_list = _parse_overview(os.path.join(folder, fname))
				found = True
				break
		if not found:
			# diamond
			for fname in os.listdir(folder):
				if 'diamond' in fname.lower():
					fam_list = _parse_diamond(os.path.join(folder, fname))
					found = True
					break
		if not found:
			for fname in os.listdir(folder):
				if 'hmmer' in fname.lower():
					fam_list = _parse_hmmer(os.path.join(folder, fname))
					found = True
					break
		# fallback empty
		if not fam_list:
			counts[name] = pd.Series(dtype=int)
		else:
			s = pd.Series(fam_list).value_counts()
			counts[name] = s

	if not counts:
		raise ValueError('No run_dbcan outputs found under: %s' % results_root)

	df = pd.DataFrame(counts).fillna(0).astype(int).T
	# reorder by sample name
	df.index.name = 'sample'

	# keep top_n families
	totals = df.sum(axis=0).sort_values(ascending=False)
	top = totals.iloc[:top_n].index.tolist()
	other = [c for c in df.columns if c not in top]
	if other:
		df['Other'] = df[other].sum(axis=1)
		df = df[[c for c in top if c in df.columns] + (['Other'] if 'Other' in df.columns else [])]

	plot_df = df.copy()
	if normalize == 'fraction':
		plot_df = plot_df.div(plot_df.sum(axis=1).replace(0, 1), axis=0)

	PALETTES = {
		'npg': ['#E64B35', '#4DBBD5', '#00A087', '#3C5488', '#F39B7F', '#8491B4', '#91D1C2', '#DC0000', '#7E6148', '#B09C85']
	}
	if isinstance(palette, str):
		if palette in PALETTES:
			pal = PALETTES[palette]
			if len(pal) < plot_df.shape[1]:
				reps = int(np.ceil(plot_df.shape[1] / len(pal)))
				pal = (pal * reps)[:plot_df.shape[1]]
			palette = pal
		else:
			try:
				palette = sns.color_palette(palette, n_colors=plot_df.shape[1])
			except Exception:
				palette = sns.color_palette('tab20', n_colors=plot_df.shape[1])

	ax = plot_df.plot(kind='bar', stacked=True, figsize=(10, 6), color=palette)
	ax.set_xlabel('sample')
	ax.set_ylabel('Fraction' if normalize == 'fraction' else 'Counts')
	ax.set_title('dbCAN CAZy family composition per sample')
	ax.legend(title='CAZy family', bbox_to_anchor=(1.05, 1), loc='upper left')
	plt.tight_layout()
	if output_file:
		ext = os.path.splitext(output_file)[1].lower()
		if ext == '.svg':
			plt.savefig(output_file, format='svg', bbox_inches='tight')
		else:
			plt.savefig(output_file, dpi=200, bbox_inches='tight')
		plt.close()
	return df


def _call_cmd(cmd, log_path=None, timeout=None):
	if log_path:
		with open(log_path, 'ab') as fh:
			fh.write(("\n# CMD: %s\n" % (" ".join(cmd))).encode())
			proc = subprocess.Popen(cmd, stdout=fh, stderr=fh)
			try:
				proc.wait(timeout=timeout)
			except subprocess.TimeoutExpired:
				proc.kill()
				fh.write(b"\n# TIMED OUT\n")
				return False
			return proc.returncode == 0
	else:
		try:
			subprocess.check_call(cmd, timeout=timeout)
			return True
		except Exception:
			return False


def run_dbcan_for_fasta(fasta, db_dir='dbcan_data', out_dir_root='results/dbcan', dbcan_file='dbCAN-HMMdb-V12.txt', dia_cpu=4, hmm_cpu=4, log_root='results/dbcan'):
	"""Run dbCAN analysis for a single fasta.

	Tries to call `run_dbcan` if available; otherwise falls back to DIAMOND+hmmscan.
	Writes outputs into `out_dir_root/<sample>/` and returns tuple(success, out_dir).
	"""
	os.makedirs(log_root, exist_ok=True)
	sample = os.path.splitext(os.path.basename(fasta))[0]
	out_dir = os.path.join(out_dir_root, sample)
	os.makedirs(out_dir, exist_ok=True)
	log_path = os.path.join(log_root, f"{sample}.run_dbcan.log")

	run_dbcan_exe = shutil.which('run_dbcan')
	if run_dbcan_exe:
		cmd = [run_dbcan_exe, fasta, 'protein', '--db_dir', db_dir, '--dbCANFile', dbcan_file, '--out_dir', out_dir, '--out_pre', sample, '--tools', 'diamond', 'hmmer', '--dia_cpu', str(dia_cpu), '--hmm_cpu', str(hmm_cpu)]
		logging.info('Running: %s', ' '.join(cmd))
		ok = _call_cmd(cmd, log_path=log_path)
		return ok, out_dir

	# fallback: invoke diamond then hmmscan directly
	diamond = shutil.which('diamond')
	hmmscan = shutil.which('hmmscan')
	if not diamond or not hmmscan:
		logging.error('Neither run_dbcan nor diamond/hmmscan found in PATH')
		return False, out_dir

	# run diamond
	dia_out = os.path.join(out_dir, 'diamond.out')
	cmd_dia = [diamond, 'blastp', '-d', os.path.join(db_dir, 'CAZy'), '-q', fasta, '-o', dia_out, '--outfmt', '6', '--threads', str(dia_cpu), '-k', '1']
	_call_cmd(cmd_dia, log_path=log_path)

	# run hmmscan
	hmmer_out = os.path.join(out_dir, 'hmmer.out')
	cmd_hmm = [hmmscan, '--tblout', hmmer_out, '--cpu', str(hmm_cpu), os.path.join(db_dir, dbcan_file), fasta]
	_call_cmd(cmd_hmm, log_path=log_path)

	return True, out_dir


def _bh_adjust(pvals):
	p = np.asarray(pvals)
	n = len(p)
	order = np.argsort(p)
	ranks = np.empty(n, int)
	ranks[order] = np.arange(1, n+1)
	q = p * n / ranks
	q = np.minimum.accumulate(q[::-1])[::-1]
	q[q>1] = 1.0
	return q


def differential_abundance(counts_df, group_map, method='mannwhitney'):
	"""Perform simple differential tests per family between groups.

	counts_df: samples x families (counts)
	group_map: dict sample->group
	method: 'mannwhitney' or 'kruskal'
	Returns DataFrame with test statistics and p/q values.
	"""
	samples = counts_df.index.astype(str).tolist()
	groups = pd.Series([group_map.get(s, None) for s in samples], index=samples)
	valid = groups.dropna()
	if valid.empty:
		raise ValueError('No group assignments found for samples')
	res = []
	for fam in counts_df.columns:
		vals = counts_df[fam]
		grp_vals = {}
		for s, g in groups.items():
			if pd.isna(g):
				continue
			grp_vals.setdefault(g, []).append(vals.loc[s])
		if len(grp_vals) < 2:
			stat = np.nan; p = np.nan
		else:
			try:
				if method == 'mannwhitney' and len(grp_vals)==2:
					a, b = list(grp_vals.values())
					stat, p = stats.mannwhitneyu(a, b, alternative='two-sided')
				else:
					stat, p = stats.kruskal(*list(grp_vals.values()))
			except Exception:
				stat = np.nan; p = np.nan
		res.append((fam, stat, p))
	df = pd.DataFrame(res, columns=['family','stat','p']).set_index('family')
	df['q'] = _bh_adjust(df['p'].fillna(1.0).values)
	return df


def run_ordinations(counts_df, distance='braycurtis', out_prefix='results/dbcan/dbcan', groups=None, random_state=42):
	"""Compute distance matrix then run PCoA (metric MDS) and NMDS (non-metric MDS).

	counts_df: samples x families
	groups: optional Series mapping sample->group
	Returns dict with coords and writes plots/TSV files with prefix.
	"""
	# compute relative abundances
	data = counts_df.copy().astype(float)
	row_sums = data.sum(axis=1).replace(0,1)
	data = data.div(row_sums, axis=0)

	dist_vec = pdist(data.values, metric=distance)
	dist_mat = squareform(dist_vec)

	# PCoA via metric MDS
	mds = MDS(n_components=2, dissimilarity='precomputed', metric=True, random_state=random_state)
	pcoa_coords = mds.fit_transform(dist_mat)
	pcoa_df = pd.DataFrame(pcoa_coords, index=data.index, columns=['PCoA1','PCoA2'])
	pcoa_fig = out_prefix + '_pcoa.svg'
	plt.figure(figsize=(6,5))
	if groups is not None:
		sns.scatterplot(x='PCoA1', y='PCoA2', hue=groups.reindex(pcoa_df.index), data=pcoa_df, s=80)
	else:
		sns.scatterplot(x='PCoA1', y='PCoA2', data=pcoa_df, s=80)
	plt.title('PCoA (%s)'%distance)
	plt.tight_layout()
	plt.savefig(pcoa_fig)
	plt.close()
	pcoa_coords_tsv = out_prefix + '_pcoa_coords.tsv'
	pcoa_df.to_csv(pcoa_coords_tsv, sep='\t')

	# NMDS via non-metric MDS
	nmds = MDS(n_components=2, dissimilarity='precomputed', metric=False, random_state=random_state, max_iter=300, n_init=4)
	nmds_coords = nmds.fit_transform(dist_mat)
	nmds_df = pd.DataFrame(nmds_coords, index=data.index, columns=['NMDS1','NMDS2'])
	nmds_fig = out_prefix + '_nmds.svg'
	plt.figure(figsize=(6,5))
	if groups is not None:
		sns.scatterplot(x='NMDS1', y='NMDS2', hue=groups.reindex(nmds_df.index), data=nmds_df, s=80)
	else:
		sns.scatterplot(x='NMDS1', y='NMDS2', data=nmds_df, s=80)
	plt.title('NMDS (%s)'%distance)
	plt.tight_layout()
	plt.savefig(nmds_fig)
	plt.close()
	nmds_coords_tsv = out_prefix + '_nmds_coords.tsv'
	nmds_df.to_csv(nmds_coords_tsv, sep='\t')

	return {
		'pcoa_df': pcoa_df, 'pcoa_fig': pcoa_fig, 'pcoa_coords': pcoa_coords_tsv,
		'nmds_df': nmds_df, 'nmds_fig': nmds_fig, 'nmds_coords': nmds_coords_tsv,
	}


def plot_cazy_bubble(counts_df, out_file='results/dbcan_bubble.svg', top_n=20, normalize='fraction', palette='npg'):
	"""Create a bubble plot of CAZy family abundance per sample.

	- counts_df: samples x families (counts)
	- top_n: show top N families by total abundance
	- normalize: 'count' or 'fraction'
	"""
	df = counts_df.copy().astype(float)
	if normalize == 'fraction':
		df = df.div(df.sum(axis=1).replace(0, 1), axis=0)

	totals = df.sum(axis=0).sort_values(ascending=False)
	top = totals.iloc[:top_n].index.tolist()
	plot_df = df[top].copy()

	# melt for plotting
	mf = plot_df.reset_index().melt(id_vars=plot_df.index.name or 'sample', var_name='family', value_name='abundance')
	# ensure sample column name
	if mf.columns[0] != 'sample':
		mf = mf.rename(columns={mf.columns[0]: 'sample'})

	# size scaling
	max_ab = mf['abundance'].max() if not mf['abundance'].empty else 1.0
	if max_ab <= 0:
		max_ab = 1.0
	mf['size'] = mf['abundance'] / max_ab * 300  # scale sizes

	# palette
	PALETTES = {
		'npg': ['#E64B35', '#4DBBD5', '#00A087', '#3C5488', '#F39B7F', '#8491B4', '#91D1C2', '#DC0000', '#7E6148', '#B09C85']
	}
	fams = mf['family'].unique().tolist()
	if isinstance(palette, str) and palette in PALETTES:
		pal = PALETTES[palette]
		if len(pal) < len(fams):
			reps = int(math.ceil(len(fams) / len(pal)))
			pal = (pal * reps)[:len(fams)]
		color_map = dict(zip(fams, pal))
	else:
		cmap = sns.color_palette(palette, n_colors=len(fams))
		color_map = dict(zip(fams, cmap))

	plt.figure(figsize=(max(6, len(df.index)*0.4), max(6, len(fams)*0.25)))
	sns.scatterplot(data=mf, x='sample', y='family', size='size', sizes=(10, 800), hue='family', palette=color_map, legend=False, alpha=0.7)
	plt.xticks(rotation=90)
	plt.xlabel('sample')
	plt.ylabel('CAZy family')
	plt.title('CAZy family bubble plot')
	plt.tight_layout()
	plt.savefig(out_file, bbox_inches='tight')
	plt.close()
	# also save underlying table
	tbl = mf.pivot_table(index='sample', columns='family', values='abundance', fill_value=0)
	counts_tsv = os.path.splitext(out_file)[0] + '_table.tsv'
	tbl.to_csv(counts_tsv, sep='\t')
	return out_file, counts_tsv


if __name__ == '__main__':
	import argparse
	p = argparse.ArgumentParser(description='Plot dbCAN stacked bar from run_dbcan outputs')
	p.add_argument('-i', '--input', required=True, help='Directory with run_dbcan outputs (per-sample subdirs or one output folder)')
	p.add_argument('--run-dbcan', action='store_true', help='Run dbCAN analysis on .faa files found under the input directory before plotting')
	p.add_argument('--db-dir', default='dbcan_data', help='Location of dbCAN DB (CAZy.dmnd and HMM file)')
	p.add_argument('-o', '--out', default='results/dbcan_stacked.svg')
	p.add_argument('--top-n', type=int, default=12)
	p.add_argument('--normalize', choices=['count', 'fraction'], default='count')
	p.add_argument('--group-tsv', help='TSV with sample->group mapping (first column = sample id)')
	p.add_argument('--group-col', help='Column name in group TSV to use for group labels')
	p.add_argument('--distance', default='braycurtis', help='Distance metric for ordination (passed to pdist)')
	p.add_argument('--diff-method', choices=['mannwhitney','kruskal'], default='mannwhitney', help='Differential test method')
	p.add_argument('--bubble', action='store_true', help='Create CAZy bubble plot after analyses')
	p.add_argument('--bubble-top-n', type=int, default=20, help='Top N families to show in bubble plot')
	args = p.parse_args()
	os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
	if args.run_dbcan:
		# find fasta files under input and run dbCAN for each
		fafiles = []
		for root, dirs, files in os.walk(args.input):
			for f in files:
				if f.endswith('.faa') or f.endswith('.fa') or f.endswith('.faa.gz'):
					fafiles.append(os.path.join(root, f))
		fafiles = sorted(fafiles)
		for f in fafiles:
			print('[dbcan] running dbCAN on:', f)
			ok, outdir = run_dbcan_for_fasta(f, db_dir=args.db_dir, out_dir_root='results/dbcan')
			print('[dbcan] result for', f, '->', outdir, 'ok=', ok)

	df = plot_dbcan_stacked(args.input, output_file=args.out, top_n=args.top_n, normalize=args.normalize)
	print('[dbcan] stacked bar saved to:', args.out)
	coords_tsv = os.path.splitext(args.out)[0] + '_counts.tsv'
	df.to_csv(coords_tsv, sep='\t')
	print('[dbcan] counts written to:', coords_tsv)
	# optional ordination and differential analysis
	if hasattr(args, 'group_tsv') and args.group_tsv:
		# load group mapping
		gm = io.read_csv(args.group_tsv, sep='\t', header=0)
		if args.group_col and args.group_col in gm.columns:
			grp = gm.set_index(gm.columns[0])[args.group_col].to_dict()
		elif gm.shape[1] >= 2:
			grp = gm.set_index(gm.columns[0])[gm.columns[1]].to_dict()
		else:
			grp = gm.set_index(gm.columns[0]).iloc[:,0].to_dict()
	else:
		grp = None
	# run ordinations
	ord_res = run_ordinations(df, distance=getattr(args,'distance','braycurtis'), out_prefix=os.path.splitext(args.out)[0], groups=(pd.Series(grp) if grp else None))
	print('[dbcan] PCoA saved to:', ord_res['pcoa_fig'])
	print('[dbcan] NMDS saved to:', ord_res['nmds_fig'])
	# differential
	if grp is not None:
		diff = differential_abundance(df, grp, method=getattr(args,'diff_method','mannwhitney'))
		diff_tsv = os.path.splitext(args.out)[0] + '_diff.tsv'
		diff.to_csv(diff_tsv, sep='\t')
		print('[dbcan] differential results saved to:', diff_tsv)
	# bubble plot
	if getattr(args, 'bubble', False):
		bubble_out, bubble_tsv = plot_cazy_bubble(df, out_file=os.path.splitext(args.out)[0] + '_bubble.svg', top_n=getattr(args,'bubble_top_n',20), normalize=args.normalize)
		print('[dbcan] bubble plot saved to:', bubble_out)
		print('[dbcan] bubble table saved to:', bubble_tsv)

