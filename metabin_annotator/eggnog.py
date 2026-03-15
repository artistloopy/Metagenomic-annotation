# -*- coding: utf-8 -*-
import os
import subprocess
import sys

def install(package):
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])


for pkg in ['pandas', 'seaborn', 'matplotlib', 'numpy']:
    try:
        __import__(pkg)
    except ImportError:
        install(pkg)

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import metagenome_tool.core.io as io
from matplotlib.patches import Ellipse
from math import sqrt
import shutil
import math


def read_emapper_annotations(path):
    """Read an eggNOG-mapper .emapper.annotations-like TSV into a DataFrame.
    Handles files with a '#'-prefixed header or plain TSV header.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    head = None
    rows = []
    with io.open_read(path, 'r') as fh:
        for line in fh:
            if line.startswith('##'):
                continue
            if line.startswith('#'):
                head = line.lstrip('#').strip().split('\t')
                continue
            rows.append(line.rstrip('\n').split('\t'))

    if head is None and not rows:
        raise ValueError('No header/data found in annotations file')

    if head is None and rows:
        head = rows[0]
        data_rows = rows[1:]
        df = pd.DataFrame(data_rows, columns=head)
    else:
        df = pd.DataFrame(rows, columns=head) if head is not None else pd.DataFrame(rows)

    return df


def annotate_with_emapper(fasta, output_dir, eggnog_db_path=None, cpus=2, emapper_exe=None):
    """Run eggNOG-mapper on a FASTA and return the annotations DataFrame.
    Writes results to output_dir and returns the DataFrame parsed from the .emapper.annotations file.
    """
    os.makedirs(output_dir, exist_ok=True)
    if emapper_exe is None:
        emapper_exe = shutil.which('emapper.py') if 'shutil' in globals() else 'emapper.py'
    base = os.path.splitext(os.path.basename(fasta))[0]
    cmd = [emapper_exe, '-i', fasta, '--output', base, '--output_dir', output_dir, '--cpu', str(cpus)]
    if eggnog_db_path:
        cmd += ['--data_dir', eggnog_db_path]
    print('[eggnog] Running:', ' '.join(cmd))
    subprocess.run(cmd, check=True)
    annot = os.path.join(output_dir, f"{base}.emapper.annotations")
    if not os.path.exists(annot):
        # some versions use .annotations (without .emapper)
        alt = os.path.join(output_dir, f"{base}.annotations")
        if os.path.exists(alt):
            annot = alt
        else:
            raise FileNotFoundError('emapper output not found')
    return read_emapper_annotations(annot)


def plot_cog_stacked_bar(emapper_input, output_file=None, top_n=None, normalize='count', figsize=(10,6), palette=None):
    """Plot COG functional category stacked bar per bin.

    emapper_input: path to .emapper.annotations or pandas.DataFrame
    normalize: 'count' (absolute counts) or 'fraction' (per-bin fractions)
    top_n: keep top N COG categories by total abundance, aggregate others as 'Other'
    Returns the aggregated counts DataFrame (bins x COG categories)
    """
    # load data
    if isinstance(emapper_input, str):
        df = read_emapper_annotations(emapper_input)
    elif isinstance(emapper_input, pd.DataFrame):
        df = emapper_input.copy()
    else:
        raise TypeError('emapper_input must be path or DataFrame')

    # ensure bin column
    if 'bin' not in df.columns:
        df['bin'] = df.get('query') if 'query' in df.columns else 'bin'

    # find COG column
    cog_col = None
    for c in df.columns:
        cl = str(c).lower()
        if 'cog' in cl and 'category' in cl:
            cog_col = c
            break
    if cog_col is None:
        # fallback common name
        for c in df.columns:
            if 'cog' in str(c).lower():
                cog_col = c
                break
    if cog_col is None:
        raise ValueError('Could not find a COG_category column in annotations')

    # normalize entries and explode into single-letter categories
    s = df[cog_col].astype(str).fillna('').str.strip()
    def split_cog(x):
        if x == '' or x == '-' or x.lower() == 'nan':
            return []
        if ';' in x or ',' in x:
            return [it.strip() for it in re.split('[;,]', x) if it.strip()]
        # if no delimiter but multiple chars, treat each char as separate category (common for COG letters)
        if len(x) > 1 and all(ch.isalpha() for ch in x):
            return list(x)
        return [x]

    import re
    exploded = df.assign(_cog=s.apply(split_cog)).explode('_cog')
    exploded['_cog'] = exploded['_cog'].astype(str).str.strip()
    exploded = exploded[exploded['_cog'] != '']

    if exploded.empty:
        raise ValueError('No COG category annotations found')

    counts = exploded.groupby(['bin', '_cog']).size().unstack(fill_value=0)

    # choose top_n categories if requested
    if top_n is not None and top_n > 0:
        top_cats = counts.sum(axis=0).sort_values(ascending=False).iloc[:top_n].index.tolist()
        other = [c for c in counts.columns if c not in top_cats]
        if other:
            counts['Other'] = counts[other].sum(axis=1)
        counts = counts.loc[:, [c for c in counts.columns if c in top_cats or c == 'Other']]

    plot_df = counts.copy()
    if normalize == 'fraction':
        plot_df = plot_df.div(plot_df.sum(axis=1).replace(0, 1), axis=0)

    # predefined palettes
    PALETTES = {
        'npg': ['#E64B35', '#4DBBD5', '#00A087', '#3C5488', '#F39B7F', '#8491B4', '#91D1C2', '#DC0000', '#7E6148', '#B09C85']
    }

    # plotting
    if palette is None:
        palette = sns.color_palette('tab20', n_colors=plot_df.shape[1])
    else:
        # allow named palettes (e.g., 'npg') or comma-separated hex list
        if isinstance(palette, str):
            if palette in PALETTES:
                pal = PALETTES[palette]
                # repeat or trim to match number of categories
                if len(pal) < plot_df.shape[1]:
                    # extend by repeating
                    reps = int(np.ceil(plot_df.shape[1] / len(pal)))
                    pal = (pal * reps)[:plot_df.shape[1]]
                else:
                    pal = pal[:plot_df.shape[1]]
                palette = pal
            elif ',' in palette:
                # parse comma-separated hex list
                palette = [p.strip() for p in palette.split(',') if p.strip()]
            else:
                # try seaborn palette name
                try:
                    palette = sns.color_palette(palette, n_colors=plot_df.shape[1])
                except Exception:
                    palette = sns.color_palette('tab20', n_colors=plot_df.shape[1])
    ax = plot_df.plot(kind='bar', stacked=True, figsize=figsize, color=palette)
    ax.set_xlabel('bin')
    ax.set_ylabel('Fraction' if normalize == 'fraction' else 'Counts')
    ax.set_title('COG functional category composition per bin')
    ax.legend(title='COG', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    if output_file:
        ext = os.path.splitext(output_file)[1].lower()
        if ext == '.svg':
            plt.savefig(output_file, format='svg', bbox_inches='tight')
        else:
            plt.savefig(output_file, dpi=200, bbox_inches='tight')
        plt.close()
        print(f'[eggnog] COG stacked bar saved to: {output_file}')

    return counts


def get_cog_counts(emapper_input, top_n=None):
    """Return COG counts DataFrame (bins x categories) without plotting.
    Reuses the same logic as plot_cog_stacked_bar.
    """
    if isinstance(emapper_input, str):
        df = read_emapper_annotations(emapper_input)
    elif isinstance(emapper_input, pd.DataFrame):
        df = emapper_input.copy()
    else:
        raise TypeError('emapper_input must be path or DataFrame')

    if 'bin' not in df.columns:
        df['bin'] = df.get('query') if 'query' in df.columns else 'bin'

    cog_col = None
    for c in df.columns:
        cl = str(c).lower()
        if 'cog' in cl and 'category' in cl:
            cog_col = c
            break
    if cog_col is None:
        for c in df.columns:
            if 'cog' in str(c).lower():
                cog_col = c
                break
    if cog_col is None:
        raise ValueError('Could not find a COG_category column in annotations')

    s = df[cog_col].astype(str).fillna('').str.strip()
    import re
    def split_cog(x):
        if x == '' or x == '-' or x.lower() == 'nan':
            return []
        if ';' in x or ',' in x:
            return [it.strip() for it in re.split('[;,]', x) if it.strip()]
        if len(x) > 1 and all(ch.isalpha() for ch in x):
            return list(x)
        return [x]

    exploded = df.assign(_cog=s.apply(split_cog)).explode('_cog')
    exploded['_cog'] = exploded['_cog'].astype(str).str.strip()
    exploded = exploded[exploded['_cog'] != '']
    if exploded.empty:
        return pd.DataFrame()
    counts = exploded.groupby(['bin', '_cog']).size().unstack(fill_value=0)

    if top_n is not None and top_n > 0:
        top_cats = counts.sum(axis=0).sort_values(ascending=False).iloc[:top_n].index.tolist()
        other = [c for c in counts.columns if c not in top_cats]
        if other:
            counts['Other'] = counts[other].sum(axis=1)
        counts = counts.loc[:, [c for c in counts.columns if c in top_cats or c == 'Other']]

    return counts


def plot_pca(counts_df, output_file=None, scale=True, figsize=(6,6), annotate=True, groups=None, label_mode='none', label_threshold=2.5, permanova_stats=None):
    """Plot PCA of counts_df (bins x features). Returns the projected DataFrame.
    If `scale` is True, center and scale features (z-score).
    """
    if counts_df.empty:
        raise ValueError('counts_df is empty')
    X = counts_df.fillna(0).astype(float)
    # center/scale
    if scale:
        means = X.mean(axis=0)
        stds = X.std(axis=0).replace(0, 1)
        Xs = (X - means) / stds
    else:
        Xs = X

    # PCA via SVD
    Xc = Xs.values - Xs.values.mean(axis=0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    coords = pd.DataFrame(U[:, :2] * S[:2], index=counts_df.index, columns=['PC1', 'PC2'])

    plt.figure(figsize=figsize)
    # use seaborn hue when groups provided so legend is automatic
    if groups is not None:
        gser = groups.reindex(coords.index).astype(str)
        unique = pd.Categorical(gser).categories.tolist()
        palette = sns.color_palette('tab10', n_colors=max(3, len(unique)))
        ax = sns.scatterplot(x='PC1', y='PC2', data=coords, hue=gser, palette=palette, legend='full')
        # draw ellipses per group
        for i, g in enumerate(unique):
            mask = (gser == g)
            if mask.sum() == 0:
                continue
            _draw_confidence_ellipse(ax, coords.loc[mask, 'PC1'].values, coords.loc[mask, 'PC2'].values, n_std=2.4477, edgecolor=palette[i], alpha=0.25)
        ax.legend(title='group', bbox_to_anchor=(1.05, 1), loc='upper left')
    else:
        ax = sns.scatterplot(x='PC1', y='PC2', data=coords, legend=False)
    if annotate and label_mode == 'all':
        for i, txt in enumerate(coords.index):
            ax.text(coords.iloc[i,0], coords.iloc[i,1], str(txt), fontsize=8)
    elif annotate and label_mode == 'outliers':
        if groups is None:
            cen = coords.mean()
            dists = np.sqrt(((coords - cen)**2).sum(axis=1))
            th = dists.mean() + label_threshold * dists.std()
            out_idx = dists > th
        else:
            gser = groups.reindex(coords.index).astype(str)
            out_idx = pd.Series(False, index=coords.index)
            for g in pd.Categorical(gser).categories:
                mask = (gser == g)
                if mask.sum() == 0:
                    continue
                sub = coords.loc[mask]
                cen = sub.mean()
                dists = np.sqrt(((sub - cen)**2).sum(axis=1))
                th = dists.mean() + label_threshold * dists.std()
                out_idx.loc[sub.index] = dists > th
        try:
            from adjustText import adjust_text
            texts = []
            for i, idx in enumerate(coords.index[out_idx]):
                x0 = coords.loc[idx, 'PC1']
                y0 = coords.loc[idx, 'PC2']
                texts.append(ax.text(x0, y0, str(idx), fontsize=8))
            adjust_text(texts, ax=ax)
        except Exception:
            for idx in coords.index[out_idx]:
                ax.text(coords.loc[idx,'PC1'], coords.loc[idx,'PC2'], str(idx), fontsize=8)
    ax.set_xlabel(f'PC1 ({(S[0]**2 / np.sum(S**2) * 100):.1f}% var)')
    ax.set_ylabel(f'PC2 ({(S[1]**2 / np.sum(S**2) * 100):.1f}% var)')
    ax.set_title('PCA of COG counts')
    plt.tight_layout()
    if output_file:
        ext = os.path.splitext(output_file)[1].lower()
        if ext == '.svg':
            plt.savefig(output_file, format='svg', bbox_inches='tight')
        else:
            plt.savefig(output_file, dpi=200, bbox_inches='tight')
        plt.close()
    # annotate permanova if provided
    if permanova_stats is not None:
        try:
            r2, pval = permanova_stats
            if pval is None:
                pstr = 'NA'
            elif pval < 0.001:
                pstr = '<0.001'
            else:
                pstr = f'{pval:.3f}'
            if r2 is None or (isinstance(r2, float) and np.isnan(r2)):
                rstr = 'NA'
            else:
                rstr = f'{r2:.3f}'
            txt = f'PERMANOVA R²={rstr}\n p={pstr}'
            # put text in axes coords lower-right
            ax.text(0.98, 0.02, txt, transform=ax.transAxes, ha='right', va='bottom', fontsize=9, bbox=dict(boxstyle='round', facecolor='white', alpha=0.7, edgecolor='none'))
        except Exception:
            pass
    return coords


def _draw_confidence_ellipse(ax, x, y, n_std=2.4477, facecolor='none', edgecolor='k', **kwargs):
    # n_std ~ sqrt(chi2.ppf(0.95, 2)) = 2.4477 for 95% confidence
    if len(x) < 2:
        return
    cov = np.cov(x, y)
    if not np.isfinite(cov).all():
        return
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:,0][::-1]))
    width, height = 2 * n_std * np.sqrt(vals)
    ell = Ellipse(xy=(np.mean(x), np.mean(y)), width=width, height=height, angle=theta, facecolor=facecolor, edgecolor=edgecolor, lw=1.5, **kwargs)
    ax.add_patch(ell)


def _bray_curtis(u, v):
    num = np.abs(u - v).sum()
    den = (u + v).sum()
    if den == 0:
        return 0.0
    return num / den


def plot_pcoa(counts_df, output_file=None, metric='braycurtis', figsize=(6,6), annotate=True, groups=None, label_mode='none', label_threshold=2.5, permanova_stats=None):
    """Compute classical PCoA (metric MDS) from counts_df using specified distance metric.
    Supported metrics: 'braycurtis', 'euclidean'.
    """
    if counts_df.empty:
        raise ValueError('counts_df is empty')
    X = counts_df.fillna(0).astype(float).values
    n = X.shape[0]
    # compute distance matrix
    D = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i+1, n):
            if metric == 'euclidean':
                d = np.linalg.norm(X[i] - X[j])
            elif metric == 'braycurtis' or metric == 'bray-curtis':
                d = _bray_curtis(X[i], X[j])
            else:
                raise ValueError('unsupported metric')
            D[i, j] = D[j, i] = d

    # classical MDS / PCoA
    D2 = D**2
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J.dot(D2).dot(J)
    eigvals, eigvecs = np.linalg.eigh(B)
    # sort descending
    idx = eigvals.argsort()[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    # keep positive eigenvalues
    pos = eigvals > 1e-8
    L = np.diag(np.sqrt(eigvals[pos]))
    Y = eigvecs[:, pos].dot(L)
    coords = pd.DataFrame(Y[:, :2], index=counts_df.index, columns=['PCo1', 'PCo2'])

    plt.figure(figsize=figsize)
    # use seaborn hue when groups provided so legend is automatic
    if groups is not None:
        gser = groups.reindex(coords.index).astype(str)
        unique = pd.Categorical(gser).categories.tolist()
        palette = sns.color_palette('tab10', n_colors=max(3, len(unique)))
        ax = sns.scatterplot(x='PCo1', y='PCo2', data=coords, hue=gser, palette=palette, legend='full')
        for i, g in enumerate(unique):
            mask = (gser == g)
            if mask.sum() == 0:
                continue
            _draw_confidence_ellipse(ax, coords.loc[mask, 'PCo1'].values, coords.loc[mask, 'PCo2'].values, n_std=2.4477, edgecolor=palette[i], alpha=0.25)
        ax.legend(title='group', bbox_to_anchor=(1.05, 1), loc='upper left')
    else:
        ax = sns.scatterplot(x='PCo1', y='PCo2', data=coords, legend=False)
    if annotate and label_mode == 'all':
        for i, txt in enumerate(coords.index):
            ax.text(coords.iloc[i,0], coords.iloc[i,1], str(txt), fontsize=8)
    elif annotate and label_mode == 'outliers':
        # label points further than label_threshold * std from group centroid
        if groups is None:
            # global centroid
            cen = coords.mean()
            dists = np.sqrt(((coords - cen)**2).sum(axis=1))
            th = dists.mean() + label_threshold * dists.std()
            out_idx = dists > th
        else:
            out_idx = pd.Series(False, index=coords.index)
            for g in pd.Categorical(groups).categories:
                mask = (groups == g)
                if mask.sum() == 0:
                    continue
                sub = coords.loc[mask]
                cen = sub.mean()
                dists = np.sqrt(((sub - cen)**2).sum(axis=1))
                th = dists.mean() + label_threshold * dists.std()
                out_idx.loc[sub.index] = dists > th
        # label selected
        try:
            from adjustText import adjust_text
            texts = []
            for i, idx in enumerate(coords.index[out_idx]):
                x0 = coords.loc[idx, 'PCo1']
                y0 = coords.loc[idx, 'PCo2']
                texts.append(ax.text(x0, y0, str(idx), fontsize=8))
            adjust_text(texts, ax=ax)
        except Exception:
            for idx in coords.index[out_idx]:
                ax.text(coords.loc[idx,'PCo1'], coords.loc[idx,'PCo2'], str(idx), fontsize=8)
    ax.set_xlabel('PCo1')
    ax.set_ylabel('PCo2')
    ax.set_title(f'PCoA ({metric}) of COG counts')
    # annotate PERMANOVA stats if provided
    if permanova_stats is not None:
        try:
            r2, pval = permanova_stats
            # format p-value
            if pval is None:
                pstr = 'NA'
            elif pval < 0.001:
                pstr = '<0.001'
            else:
                pstr = f'{pval:.3f}'
            if r2 is None or (isinstance(r2, float) and np.isnan(r2)):
                rstr = 'NA'
            else:
                rstr = f'{r2:.3f}'
            txt = f'PERMANOVA R²={rstr}\n p={pstr}'
            ax.text(0.98, 0.02, txt, transform=ax.transAxes, ha='right', va='bottom', fontsize=9, bbox=dict(boxstyle='round', facecolor='white', alpha=0.7, edgecolor='none'))
        except Exception:
            pass
    plt.tight_layout()
    if output_file:
        ext = os.path.splitext(output_file)[1].lower()
        if ext == '.svg':
            plt.savefig(output_file, format='svg', bbox_inches='tight')
        else:
            plt.savefig(output_file, dpi=200, bbox_inches='tight')
        plt.close()
    return coords


def extract_kegg_module_counts(df, out_path=None, top_n=None):
    """Summarize KEGG Module terms per bin from an emapper annotations DataFrame.

    Returns a DataFrame (bins x modules) and optionally writes TSV to out_path.
    """
    if df is None or df.empty:
        return pd.DataFrame()
    # find KEGG Module-like columns
    col = None
    for c in df.columns:
        cl = str(c).lower()
        if 'kegg' in cl and 'module' in cl:
            col = c
            break
    # fallback: any column containing 'module'
    if col is None:
        for c in df.columns:
            if 'module' in str(c).lower():
                col = c
                break
    if col is None:
        return pd.DataFrame()

    tmp = df.copy()
    tmp[col] = tmp[col].fillna('')
    tmp = tmp.assign(_module=tmp[col].astype(str).str.split(','))
    tmp = tmp.explode('_module')
    tmp['_module'] = tmp['_module'].astype(str).str.strip()
    tmp = tmp[tmp['_module'] != '']
    if tmp.empty:
        return pd.DataFrame()
    counts = tmp.groupby(['bin', '_module']).size().unstack(fill_value=0)
    if top_n:
        top = counts.sum(axis=0).sort_values(ascending=False).iloc[:top_n].index
        counts = counts.loc[:, top]
    if out_path:
        counts.to_csv(out_path, sep='\t')
    return counts


def plot_module_reconstruction_heatmap(counts_df, output_file=None, clustermap=True, cmap='RdBu_r', figsize=(10,8)):
    """Plot KEGG Module presence/abundance heatmap (bins x modules).

    If clustermap=True uses seaborn.clustermap, otherwise heatmap.
    """
    if counts_df is None or counts_df.empty:
        raise ValueError('counts_df is empty')
    plot_mat = counts_df.astype(float)
    # convert counts to presence/absence for reconstruction schematic optionally
    pres = (plot_mat > 0).astype(int)
    if clustermap:
        cg = sns.clustermap(plot_mat.replace(0, float('nan')).fillna(0), cmap=cmap, figsize=figsize, linewidths=0.5)
        if output_file:
            ext = os.path.splitext(output_file)[1].lower()
            if ext == '.svg':
                cg.fig.savefig(output_file, format='svg', bbox_inches='tight')
            else:
                cg.fig.savefig(output_file, dpi=200, bbox_inches='tight')
            plt.close(cg.fig)
    else:
        plt.figure(figsize=figsize)
        sns.heatmap(plot_mat.replace(0, float('nan')), cmap=cmap, linewidths=0.5)
        plt.ylabel('bin')
        plt.xlabel('KEGG_Module')
        plt.title('KEGG Module presence/abundance per bin')
        plt.tight_layout()
        if output_file:
            ext = os.path.splitext(output_file)[1].lower()
            if ext == '.svg':
                plt.savefig(output_file, format='svg', bbox_inches='tight')
            else:
                plt.savefig(output_file, dpi=200, bbox_inches='tight')
            plt.close()


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description='Run eggNOG-mapper (optional) and plot COG stacked bar per bin')
    p.add_argument('-i', '--input', required=True, help='Input .emapper.annotations file or FASTA (if --run-emapper)')
    p.add_argument('-o', '--out', help='Output plot path (SVG/PNG)')
    p.add_argument('--palette', help="Palette name ('npg') or comma-separated hex list")
    p.add_argument('--run-emapper', action='store_true', help='If set, run eggNOG-mapper on input FASTA and use its output')
    p.add_argument('--eggnog-db', help='Path to eggNOG data dir')
    p.add_argument('--cpus', type=int, default=2)
    p.add_argument('--top-n', type=int, default=20, help='Keep top-N COG categories, rest as Other')
    p.add_argument('--normalize', choices=['count','fraction'], default='count')
    p.add_argument('--pca-out', help='Write PCA plot to this path (SVG/PNG)')
    p.add_argument('--pcoa-out', help='Write PCoA plot to this path (SVG/PNG)')
    p.add_argument('--pcoa-metric', choices=['braycurtis','euclidean'], default='braycurtis')
    p.add_argument('--module-heat-out', help='Write KEGG Module heatmap (SVG/PNG)')
    p.add_argument('--module-top-n', type=int, default=None, help='Top N modules to include in module heatmap')
    p.add_argument('--transform', choices=['none','tss','clr'], default='tss', help='Pre-ordination transform: TSS or CLR (default: tss)')
    p.add_argument('--pseudocount', type=float, default=1e-6, help='Pseudocount to add before CLR transform')
    p.add_argument('--group-tsv', help='TSV mapping bin -> group (columns include bin and group)')
    p.add_argument('--group-col', default='group', help='Column name in group TSV for grouping')
    p.add_argument('--label-mode', choices=['none','all','outliers'], default='none', help='Labeling mode for ordination plots')
    p.add_argument('--label-threshold', type=float, default=2.5, help='Outlier labeling threshold (std multiplier)')
    p.add_argument('--permanova', action='store_true', help='Run PERMANOVA on grouping (requires scikit-bio) and annotate PCoA')
    args = p.parse_args(argv)

    inp = args.input
    if args.run_emapper:
        outdir = os.getcwd()
        df = annotate_with_emapper(inp, outdir, eggnog_db_path=args.eggnog_db, cpus=args.cpus)
    else:
        # assume .emapper.annotations-like TSV
        df = read_emapper_annotations(inp)

    outp = args.out if args.out else os.path.join(os.getcwd(), 'cog_stacked.svg')
    counts = plot_cog_stacked_bar(df, output_file=outp, top_n=args.top_n, normalize=args.normalize, palette=args.palette)

    # optional: KEGG Module reconstruction heatmap (extract from annotations and plot)
    if args.module_heat_out:
        try:
            mod_counts = extract_kegg_module_counts(df, out_path=None, top_n=args.module_top_n)
            if mod_counts is None or mod_counts.empty:
                print('[eggnog] No KEGG Module terms found in annotations; skipping module heatmap')
            else:
                plot_module_reconstruction_heatmap(mod_counts, output_file=args.module_heat_out, clustermap=True)
                print(f'[eggnog] KEGG Module heatmap saved to: {args.module_heat_out}')
        except Exception as e:
            print('[eggnog] Failed to generate KEGG Module heatmap:', e)

    # load grouping if provided
    groups = None
    if args.group_tsv:
            try:
                gdf = io.read_csv(args.group_tsv, sep='\t')
            if 'bin' not in gdf.columns or args.group_col not in gdf.columns:
                print('[eggnog] group TSV must contain columns: bin and', args.group_col)
            else:
                groups = pd.Series(gdf[args.group_col].astype(str).values, index=gdf['bin'].astype(str).values)
        except Exception as e:
            print('[eggnog] Failed to read group TSV:', e)

    # PCA
    if args.pca_out:
        try:
            raw_counts = get_cog_counts(df, top_n=args.top_n)
            if args.transform == 'tss':
                trans = raw_counts.div(raw_counts.sum(axis=1).replace(0, 1), axis=0)
            elif args.transform == 'clr':
                pc = float(args.pseudocount)
                added = raw_counts + pc
                loged = np.log(added)
                gm = np.exp(loged.mean(axis=1))
                trans = loged.sub(np.log(gm), axis=0)
            else:
                trans = raw_counts.fillna(0)
            coords_pca = plot_pca(trans, output_file=args.pca_out, groups=groups.reindex(trans.index) if groups is not None else None, label_mode=args.label_mode, label_threshold=args.label_threshold, permanova_stats=locals().get('permanova_stats', None))
            print(f'[eggnog] PCA saved to: {args.pca_out}')
            try:
                coords_path = os.path.splitext(args.pca_out)[0] + '_coords.tsv'
                coords_pca.to_csv(coords_path, sep='\t')
                print(f'[eggnog] PCA coords written to: {coords_path}')
            except Exception as e:
                print('[eggnog] Failed to write PCA coords TSV:', e)
            # write permanova stats for PCA if available
            if 'permanova_stats' in locals() and permanova_stats is not None:
                try:
                    permpath = os.path.splitext(args.pca_out)[0] + '_permanova.tsv'
                    with io.open_write(permpath, 'w') as ph:
                        ph.write('analysis\tr2\tp_value\n')
                        ph.write(f"PCA\t{permanova_stats[0]}\t{permanova_stats[1]}\n")
                    print(f'[eggnog] PERMANOVA stats written to: {permpath}')
                except Exception as e:
                    print('[eggnog] Failed to write PCA PERMANOVA TSV:', e)
        except Exception as e:
            print('[eggnog] Failed to plot PCA:', e)

    # PCoA (with optional PERMANOVA)
    if args.pcoa_out:
        try:
            raw_counts = get_cog_counts(df, top_n=args.top_n)
            metric = args.pcoa_metric
            if metric == 'braycurtis':
                if args.transform == 'clr':
                    print('[eggnog] Warning: CLR produces negative values; using TSS for Bray-Curtis distances instead')
                trans = raw_counts.div(raw_counts.sum(axis=1).replace(0, 1), axis=0)
            else:
                if args.transform == 'tss':
                    trans = raw_counts.div(raw_counts.sum(axis=1).replace(0, 1), axis=0)
                elif args.transform == 'clr':
                    pc = float(args.pseudocount)
                    added = raw_counts + pc
                    loged = np.log(added)
                    gm = np.exp(loged.mean(axis=1))
                    trans = loged.sub(np.log(gm), axis=0)
                else:
                    trans = raw_counts.fillna(0)

            permanova_res = None
            # if permanova requested but not computed earlier, attempt here
            if args.permanova and groups is not None and 'permanova_stats' not in locals():
                try:
                    try:
                        from skbio.stats.distance import DistanceMatrix
                        from skbio.stats.distance import permanova as sk_permanova
                    except Exception:
                        subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'scikit-bio'])
                        from skbio.stats.distance import DistanceMatrix
                        from skbio.stats.distance import permanova as sk_permanova
                    # compute distance matrix
                    mat = np.zeros((trans.shape[0], trans.shape[0]))
                    for i in range(trans.shape[0]):
                        for j in range(i+1, trans.shape[0]):
                            mat[i,j] = mat[j,i] = _bray_curtis(trans.values[i], trans.values[j]) if metric == 'braycurtis' else np.linalg.norm(trans.values[i]-trans.values[j])
                    dm = DistanceMatrix(mat, ids=list(trans.index))
                    grp = groups.reindex(trans.index).astype(str)
                    permanova_res = sk_permanova(dm, grp, permutations=999)
                except Exception as e:
                    print('[eggnog] PERMANOVA failed (skbio missing or error):', e)
            # compute R2 from distance matrix & group centroids if permanova succeeded
            permanova_stats = None
            if permanova_res is not None:
                try:
                    pval = getattr(permanova_res, 'p_value', None) or (permanova_res.get('p-value') if isinstance(permanova_res, dict) else None)
                except Exception:
                    pval = None
                try:
                    # compute R2: between-group SS / total SS using double-centered matrix B
                    D = mat
                    D2 = D**2
                    n = D.shape[0]
                    J = np.eye(n) - np.ones((n, n)) / n
                    B = -0.5 * J.dot(D2).dot(J)
                    eigvals, eigvecs = np.linalg.eigh(B)
                    idx = eigvals.argsort()[::-1]
                    eigvals = eigvals[idx]
                    eigvecs = eigvecs[:, idx]
                    pos = eigvals > 1e-8
                    if pos.sum() == 0:
                        r2 = float('nan')
                    else:
                        L = np.diag(np.sqrt(eigvals[pos]))
                        Y = eigvecs[:, pos].dot(L)
                        grp_series = groups.reindex(trans.index).astype(str)
                        between_ss = 0.0
                        for g in pd.Categorical(grp_series).categories:
                            mask = (grp_series == g).values
                            n_g = mask.sum()
                            if n_g == 0:
                                continue
                            centroid = Y[mask].mean(axis=0)
                            between_ss += n_g * np.sum(centroid**2)
                        total_ss = np.trace(B)
                        r2 = between_ss / total_ss if total_ss != 0 else float('nan')
                    permanova_stats = (r2, pval)
                except Exception:
                    permanova_stats = (None, pval if 'pval' in locals() else None)

            coords_pcoa = plot_pcoa(trans, output_file=args.pcoa_out, metric=metric, groups=groups.reindex(trans.index) if groups is not None else None, label_mode=args.label_mode, label_threshold=args.label_threshold, permanova_stats=permanova_stats)
            print(f'[eggnog] PCoA saved to: {args.pcoa_out}')
            try:
                coords_path = os.path.splitext(args.pcoa_out)[0] + '_coords.tsv'
                coords_pcoa.to_csv(coords_path, sep='\t')
                print(f'[eggnog] PCoA coords written to: {coords_path}')
            except Exception as e:
                print('[eggnog] Failed to write PCoA coords TSV:', e)
            if permanova_res is not None:
                try:
                    print(f'[eggnog] PERMANOVA printed on plot: p={permanova_stats[1]}, R2={permanova_stats[0]}')
                    # write permanova stats TSV
                        try:
                        permpath = os.path.splitext(args.pcoa_out)[0] + '_permanova.tsv'
                        with io.open_write(permpath, 'w') as ph:
                            ph.write('metric\tr2\tp_value\n')
                            ph.write(f"{metric}\t{permanova_stats[0]}\t{permanova_stats[1]}\n")
                        print(f'[eggnog] PERMANOVA stats written to: {permpath}')
                    except Exception as e:
                        print('[eggnog] Failed to write PERMANOVA TSV:', e)
                except Exception:
                    pass
            print(f'[eggnog] PCoA saved to: {args.pcoa_out}')
        except Exception as e:
            print('[eggnog] Failed to plot PCoA:', e)


if __name__ == '__main__':
    main()
