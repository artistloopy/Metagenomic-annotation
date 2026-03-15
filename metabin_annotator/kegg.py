# -*- coding: utf-8 -*-
import os
import subprocess
import sys

def install(package):
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])


for pkg in ['pandas', 'seaborn', 'matplotlib']:
    try:
        __import__(pkg)
    except ImportError:
        install(pkg)

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import shutil
import glob
import metagenome_tool.core.io as io

def run_emapper_on_bins(bin_fasta_dir, output_dir, eggnog_db_path=None, cpus=2, emapper_exe=None):
    """
    对指定目录下的每个bin FASTA文件运行eggNOG-mapper进行KEGG注释。
    参数：
        bin_fasta_dir: 存放bin的FASTA文件目录
        output_dir: eggNOG-mapper输出目录
        eggnog_db_path: eggNOG数据库路径（可选）
        cpus: 使用的CPU核心数
    返回：
        注释结果DataFrame
    """
    os.makedirs(output_dir, exist_ok=True)
    # choose emapper executable
    if emapper_exe is None:
        emapper_exe = shutil.which('emapper.py') or 'emapper.py'

    fasta_files = [f for f in os.listdir(bin_fasta_dir) if f.endswith(('.fa', '.fna', '.fasta', '.faa'))]
    results = []
    for fasta in fasta_files:
        bin_name = os.path.splitext(fasta)[0]
        fasta_path = os.path.join(bin_fasta_dir, fasta)
        # emapper expects --output as prefix name and --output_dir as target dir
        cmd = [
            emapper_exe,
            '-i', fasta_path,
            '--output', bin_name,
            '--output_dir', output_dir,
            '--cpu', str(cpus),
            '--data_dir', eggnog_db_path if eggnog_db_path else 'eggnog_data',
            '--override'
        ]
        print(f"[kegg] Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        # 读取eggNOG-mapper输出的注释表
        annot_file = os.path.join(output_dir, f"{bin_name}.emapper.annotations")
        if os.path.exists(annot_file):
            df = io.read_csv(annot_file, sep='\t', comment='#')
            df['bin'] = bin_name
            results.append(df)
        else:
            print(f"[kegg] Warning: {annot_file} not found.")
    if results:
        return pd.concat(results, ignore_index=True)
    else:
        return pd.DataFrame()

def kegg_summary_from_emapper(emapper_df, output_path=None):
    """
    从eggNOG-mapper注释结果提取KEGG注释汇总。
    参数：
        emapper_df: eggNOG-mapper注释结果DataFrame
        output_path: 汇总结果输出路径（可选）
    返回：
        KEGG注释汇总DataFrame
    """
    if emapper_df.empty:
        print("[kegg] No annotation results.")
        return pd.DataFrame()
    kegg_cols = [c for c in emapper_df.columns if 'kegg' in str(c).lower()]
    summary = emapper_df[['bin'] + kegg_cols].groupby('bin').agg(lambda x: ';'.join(x.dropna().astype(str))).reset_index()
    if output_path:
        summary.to_csv(output_path, sep='\t', index=False)
    return summary


def plot_kegg_pathway_heatmap(emapper_input, top_n=20, output_file=None, figsize=(10, 8), cmap='RdBu_r', clustermap=False, log_norm=False, normalize='none', zscore_axis='index'):
    """
    Plot a heatmap of KEGG_Pathway counts per bin.

    emapper_input: path to a .emapper.annotations file or a pandas DataFrame
    top_n: number of most abundant pathways to display
    output_file: if provided, save the figure to this path (PNG/PDF); otherwise show it
    Returns the counts DataFrame (bins x pathways)
    """
    # load data
    if isinstance(emapper_input, str):
        if not os.path.exists(emapper_input):
            raise FileNotFoundError(f"Annotations file not found: {emapper_input}")
        # parse header (lines starting with single '#') and data (non-# lines)
        head = None
        rows = []
        with io.open_read(emapper_input, 'r') as fh:
            for line in fh:
                if line.startswith('##'):
                    continue
                if line.startswith('#'):
                    head = line.lstrip('#').strip().split('\t')
                    continue
                rows.append(line.rstrip('\n').split('\t'))
        if head is None and not rows:
            raise ValueError('No header/data found in annotations file')
        if head is not None:
            df = pd.DataFrame(rows, columns=head)
        else:
            df = pd.DataFrame(rows)
    elif isinstance(emapper_input, pd.DataFrame):
        df = emapper_input.copy()
    else:
        raise TypeError('emapper_input must be a path or a pandas DataFrame')

    # ensure there's a bin column
    if 'bin' not in df.columns:
        # if only one file provided, infer bin name from file path when possible
        if isinstance(emapper_input, str):
            df['bin'] = os.path.splitext(os.path.basename(emapper_input))[0]
        else:
            df['bin'] = 'bin'

    # find the KEGG_Pathway column (coerce column names to str for safety)
    path_col = None
    for c in df.columns:
        cl = str(c).lower()
        if cl == 'kegg_pathway' or 'kegg_pathway' in cl:
            path_col = c
            break
    # fallback: any column that contains 'pathway' and 'kegg'
    if path_col is None:
        for c in df.columns:
            cl = str(c).lower()
            if 'kegg' in cl and 'pathway' in cl:
                path_col = c
                break
    if path_col is None:
        raise ValueError('Could not find a KEGG_Pathway column in annotations')

    # explode pathway entries (comma-separated)
    df[path_col] = df[path_col].fillna('')
    df = df.assign(_pathway=df[path_col].str.split(','))
    df = df.explode('_pathway')
    df['_pathway'] = df['_pathway'].astype(str).str.strip()
    df = df[df['_pathway'] != '']

    # count occurrences per bin x pathway
    counts = df.groupby(['bin', '_pathway']).size().unstack(fill_value=0)

    # select top_n pathways by total abundance
    path_sum = counts.sum(axis=0).sort_values(ascending=False)
    top_paths = list(path_sum.iloc[:top_n].index)
    counts_top = counts.loc[:, top_paths]

    # prepare matrix for plotting
    plot_mat = counts_top.astype(float)

    # optional log normalization (applied before z-score if both requested)
    if log_norm:
        plot_mat = np.log1p(plot_mat)

    # normalization: z-score across rows ('index') or columns ('columns')
    if normalize.lower() == 'zscore':
        if zscore_axis not in ('index', 'columns'):
            raise ValueError("zscore_axis must be 'index' or 'columns'")
        if zscore_axis == 'index':
            # z-score per row (bin)
            means = plot_mat.mean(axis=1)
            stds = plot_mat.std(axis=1).replace(0, 1)
            plot_mat = plot_mat.sub(means, axis=0).div(stds, axis=0)
        else:
            # z-score per column (pathway)
            means = plot_mat.mean(axis=0)
            stds = plot_mat.std(axis=0).replace(0, 1)
            plot_mat = plot_mat.sub(means, axis=1).div(stds, axis=1)

    if clustermap:
        # require at least 2 rows and 2 columns to perform clustering
        if counts_top.shape[0] < 2 or counts_top.shape[1] < 2:
            print('[kegg] Not enough bins or pathways for clustermap; falling back to heatmap')
            clustermap = False

    if clustermap:
        # use seaborn clustermap (returns ClusterGrid)
        # set center=0 for divergent colormap when data is z-scored
        center_val = 0 if normalize.lower() == 'zscore' else None
        cg = sns.clustermap(plot_mat.replace(np.nan, 0), cmap=cmap, figsize=figsize, cbar_kws={'label': 'counts'}, linewidths=0.5, center=center_val)
        cg.ax_heatmap.set_xlabel('KEGG_Pathway')
        cg.ax_heatmap.set_ylabel('bin')
        cg.fig.suptitle(f'Top {len(top_paths)} KEGG pathways per bin (clustermap)')
        cg.fig.tight_layout()
        if output_file:
            # decide format by extension
            ext = os.path.splitext(output_file)[1].lower()
            if ext == '.svg':
                cg.fig.savefig(output_file, format='svg', bbox_inches='tight')
            else:
                cg.fig.savefig(output_file, dpi=200, bbox_inches='tight')
            plt.close(cg.fig)
            print(f'[kegg] KEGG pathway clustermap saved to: {output_file}')
        else:
            plt.show()
    else:
        plt.figure(figsize=figsize)
        sns.heatmap(plot_mat.replace(0, float('nan')), cmap=cmap, cbar_kws={'label': 'counts'}, linewidths=0.5)
        plt.ylabel('bin')
        plt.xlabel('KEGG_Pathway')
        plt.title(f'Top {len(top_paths)} KEGG pathways per bin')
        plt.tight_layout()
        if output_file:
            # decide format by extension
            ext = os.path.splitext(output_file)[1].lower()
            if ext == '.svg':
                plt.savefig(output_file, format='svg', bbox_inches='tight')
            else:
                plt.savefig(output_file, dpi=200, bbox_inches='tight')
            plt.close()
            print(f'[kegg] KEGG pathway heatmap saved to: {output_file}')
        else:
            plt.show()

    return counts_top


def extract_kegg_tsv(annotations_path, output_path=None):
    """Extract KEGG-related columns from a .emapper.annotations file to TSV.

    Returns the path to the written TSV.
    """
    if not os.path.exists(annotations_path):
        raise FileNotFoundError(f"Annotations file not found: {annotations_path}")

    head = None
    rows = []
    with io.open_read(annotations_path, 'r') as fh:
        for line in fh:
            if line.startswith('##'):
                continue
            if line.startswith('#'):
                head = line.lstrip('#').strip().split('\t')
                continue
            rows.append(line.rstrip('\n').split('\t'))

    if head is None and not rows:
        raise ValueError('No header/data found in annotations file')

    # If file doesn't use '#'-prefixed header but the first line is a header row,
    # treat the first data row as header (common for plain TSV outputs).
    if head is None and rows:
        # assume first row contains column names
        head = rows[0]
        data_rows = rows[1:]
        df = pd.DataFrame(data_rows, columns=head)
    else:
        df = pd.DataFrame(rows, columns=head) if head is not None else pd.DataFrame(rows)

    # find KEGG columns (coerce to str for safety)
    kegg_cols = [c for c in df.columns if 'kegg' in str(c).lower()]
    if not kegg_cols:
        raise ValueError('No KEGG columns found in annotations file')

    out_path = output_path if output_path else annotations_path + '.kegg.tsv'
    out_header = [col for col in df.columns if str(col).lower().startswith('query')] + kegg_cols
    # prefer header name 'query' or first column
    if 'query' not in [str(h).lower() for h in df.columns]:
        out_header = [df.columns[0]] + kegg_cols

    df_out = df.loc[:, out_header]
    df_out.to_csv(out_path, sep='\t', index=False)
    print(f'[kegg] KEGG columns extracted to: {out_path}')
    return out_path


def merge_emapper_annotations(paths):
    """Merge multiple .emapper.annotations files into a single DataFrame.

    paths: list of file paths
    Returns combined pandas.DataFrame
    """
    if not paths:
        return pd.DataFrame()
    dfs = []
    for p in paths:
        head = None
        rows = []
        with io.open_read(p, 'r') as fh:
            for line in fh:
                if line.startswith('##'):
                    continue
                if line.startswith('#'):
                    head = line.lstrip('#').strip().split('\t')
                    continue
                rows.append(line.rstrip('\n').split('\t'))
        # handle files with or without '#'-prefixed header
        if head is None and rows:
            # use first row as header when appropriate
            head = rows[0]
            data_rows = rows[1:]
            df = pd.DataFrame(data_rows, columns=head)
        else:
            df = pd.DataFrame(rows, columns=head) if head is not None else pd.DataFrame(rows)
        # infer bin name from filename (strip trailing .emapper if present)
        binname = os.path.splitext(os.path.basename(p))[0]
        if binname.endswith('.emapper'):
            binname = binname.replace('.emapper', '')
        df['bin'] = binname
        dfs.append(df)
    # concat, allow differing columns
    combined = pd.concat(dfs, ignore_index=True, sort=False)
    return combined


def summarize_kegg_column(df, column_candidates, out_path=None, top_n=None):
    """Generic summarizer: explode specified KEGG-like column(s) and count per bin.

    column_candidates: list of possible column names to look for (case-sensitive)
    Returns the counts DataFrame (bins x terms) and writes TSV if out_path provided.
    """
    # find first existing column
    col = None
    for c in df.columns:
        cl = str(c).lower()
        if any(cc.lower() == cl or cc.lower() in cl for cc in column_candidates):
            col = c
            break
    if col is None:
        return pd.DataFrame()

    tmp = df.copy()
    tmp[col] = tmp[col].fillna('')
    tmp = tmp.assign(_term=tmp[col].astype(str).str.split(','))
    tmp = tmp.explode('_term')
    tmp['_term'] = tmp['_term'].astype(str).str.strip()
    tmp = tmp[tmp['_term'] != '']
    if tmp.empty:
        return pd.DataFrame()
    counts = tmp.groupby(['bin', '_term']).size().unstack(fill_value=0)
    if top_n:
        top = counts.sum(axis=0).sort_values(ascending=False).iloc[:top_n].index
        counts = counts.loc[:, top]
    if out_path:
        counts.to_csv(out_path, sep='\t')
    return counts


def kegg_ko_summary(df, out_path=None, top_n=None):
    """Summarize `KEGG_ko` (KO terms) per bin."""
    return summarize_kegg_column(df, ['KEGG_ko', 'KEGG_ko', 'KO'], out_path=out_path, top_n=top_n)


def kegg_module_summary(df, out_path=None, top_n=None):
    """Summarize `KEGG_Module` per bin."""
    return summarize_kegg_column(df, ['KEGG_Module', 'KEGG_module', 'Module'], out_path=out_path, top_n=top_n)


def plot_counts_heatmap(counts_df, output_file=None, clustermap=True, cmap='RdBu_r', figsize=(10,8)):
    """Plot a heatmap or clustermap from a counts DataFrame (bins x terms)."""
    if counts_df.empty:
        raise ValueError('counts_df is empty')
    plot_mat = counts_df.astype(float).replace(0, np.nan)
    if clustermap:
        cg = sns.clustermap(plot_mat.fillna(0), cmap=cmap, figsize=figsize, linewidths=0.5)
        if output_file:
            ext = os.path.splitext(output_file)[1].lower()
            if ext == '.svg':
                cg.fig.savefig(output_file, format='svg', bbox_inches='tight')
            else:
                cg.fig.savefig(output_file, dpi=200, bbox_inches='tight')
            plt.close(cg.fig)
    else:
        plt.figure(figsize=figsize)
        sns.heatmap(plot_mat, cmap=cmap, linewidths=0.5)
        if output_file:
            ext = os.path.splitext(output_file)[1].lower()
            if ext == '.svg':
                plt.savefig(output_file, format='svg', bbox_inches='tight')
            else:
                plt.savefig(output_file, dpi=200, bbox_inches='tight')
            plt.close()


def plot_top_ko_bar(ko_counts_df, top_n=100, output_file=None, figsize=(12,6)):
    """Plot a barplot of the top-N KO terms by total abundance across bins."""
    if ko_counts_df.empty:
        raise ValueError('ko_counts_df is empty')
    totals = ko_counts_df.sum(axis=0).sort_values(ascending=False)
    top = totals.iloc[:top_n]
    plt.figure(figsize=figsize)
    sns.barplot(x=top.values, y=top.index, palette='viridis')
    plt.xlabel('Counts')
    plt.ylabel('KO term')
    plt.title(f'Top {len(top)} KO terms by abundance')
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

    p = argparse.ArgumentParser(description='Extract KEGG columns and/or plot KEGG pathway heatmap from eggNOG-mapper annotations')
    p.add_argument('-i', '--input', required=True, help='.emapper.annotations file')
    p.add_argument('--extract-tsv', help='If set, write KEGG columns to this TSV path')
    p.add_argument('--plot-out', help='If set, generate heatmap/clustermap and write to this path (PNG or SVG)')
    p.add_argument('--top-n', type=int, default=20, help='Top N pathways to include')
    p.add_argument('--clustermap', action='store_true', help='Generate clustermap instead of plain heatmap')
    p.add_argument('--log-norm', action='store_true', help='Apply log1p to counts before plotting')
    p.add_argument('--normalize', choices=['none', 'zscore'], default='none', help='Normalize data before plotting')
    p.add_argument('--zscore-axis', choices=['index', 'columns'], default='index', help="Axis for z-score: 'index' (per-row) or 'columns' (per-column)")
    p.add_argument('--cmap', default='RdBu_r', help='Colormap for heatmap/clustermap')
    p.add_argument('--completeness-tsv', help='TSV mapping bin -> completeness (columns: bin, completeness)')
    p.add_argument('--completeness-threshold', type=float, default=50.0, help='Minimum completeness percentage to keep a bin')
    p.add_argument('--ko-top-n', type=int, default=100, help='Top N abundant KO to plot as barplot')

    args = p.parse_args(argv)

    # detect multiple annotations and merge when present
    input_path = args.input
    combined_df = None
    # if input is a directory, gather all .emapper.annotations inside
    if os.path.isdir(input_path):
        cand = sorted(glob.glob(os.path.join(input_path, '**', '*.emapper.annotations'), recursive=True) + glob.glob(os.path.join(input_path, '**', '*.emapper.emapper.annotations'), recursive=True))
        if cand:
            combined_df = merge_emapper_annotations(cand)
    elif os.path.isfile(input_path):
        # look for other annotation files in the same directory
        d = os.path.dirname(input_path) or '.'
        cand = sorted([os.path.join(d, f) for f in os.listdir(d) if f.endswith('.emapper.annotations') or f.endswith('.emapper.emapper.annotations')])
        if len(cand) > 1:
            combined_df = merge_emapper_annotations(cand)
        else:
            # single file
            combined_df = None
    else:
        combined_df = None

    # if we have a merged DataFrame, prefer that for downstream steps
    if combined_df is not None and not combined_df.empty:
        # write merged annotations for record
        outdir = os.getcwd()
        merged_path = os.path.join(outdir, 'merged_emapper_annotations.tsv')
        try:
            combined_df.to_csv(merged_path, sep='\t', index=False)
            print(f'[kegg] Merged annotations written to: {merged_path}')
        except Exception:
            pass
        # extraction
        if args.extract_tsv:
            # if user requested an extract path, use it; otherwise write next to merged
            extract_out = args.extract_tsv if args.extract_tsv else merged_path + '.kegg.tsv'
            # find KEGG columns and write
            kegg_cols = [c for c in combined_df.columns if 'kegg' in str(c).lower()]
            if kegg_cols:
                out_df = combined_df.loc[:, ['bin'] + kegg_cols]
                out_df.to_csv(extract_out, sep='\t', index=False)
                print(f'[kegg] KEGG columns extracted to: {extract_out}')
            else:
                print('[kegg] No KEGG columns found in merged annotations')

        # KO / Module summaries (always attempt when merged)
        resdir = os.path.dirname(args.plot_out) if args.plot_out else outdir
        ko_out = os.path.join(resdir, 'merged_13_kegg_KO_counts.tsv')
        mod_out = os.path.join(resdir, 'merged_13_kegg_Module_counts.tsv')
        ko_df = kegg_ko_summary(combined_df, out_path=ko_out, top_n=None)
        if not ko_df.empty:
            print(f'[kegg] KO summary written to: {ko_out}')
        else:
            print('[kegg] No KO terms found in merged annotations')

        mod_df = kegg_module_summary(combined_df, out_path=mod_out, top_n=None)
        if not mod_df.empty:
            print(f'[kegg] Module summary written to: {mod_out}')
        else:
            print('[kegg] No KEGG Module terms found in merged annotations')

        # optionally load completeness and filter bins
        completeness = None
        if args.completeness_tsv:
            try:
                completeness = io.read_csv(args.completeness_tsv, sep='\t')
                if 'bin' not in completeness.columns or 'completeness' not in completeness.columns:
                    print('[kegg] completeness TSV must have columns: bin, completeness')
                    completeness = None
                else:
                    completeness['completeness'] = pd.to_numeric(completeness['completeness'], errors='coerce')
            except Exception as e:
                print('[kegg] Failed to read completeness TSV:', e)
                completeness = None

        # filter module counts by completeness threshold if provided
        filtered_mod_df = mod_df.copy() if not mod_df.empty else mod_df
        filtered_ko_df = ko_df.copy() if not ko_df.empty else ko_df
        if completeness is not None:
            good_bins = set(completeness.loc[completeness['completeness'] > args.completeness_threshold, 'bin'].astype(str))
            if filtered_mod_df.shape[0] > 0:
                filtered_mod_df = filtered_mod_df.loc[filtered_mod_df.index.astype(str).isin(good_bins)]
            if filtered_ko_df.shape[0] > 0:
                filtered_ko_df = filtered_ko_df.loc[filtered_ko_df.index.astype(str).isin(good_bins)]

        # plotting: pathway clustermap
        if args.plot_out:
            plot_kegg_pathway_heatmap(combined_df, top_n=args.top_n, output_file=args.plot_out, clustermap=args.clustermap, log_norm=args.log_norm, normalize=args.normalize, zscore_axis=args.zscore_axis, cmap=args.cmap)

        # visualize Module heatmap (filtered)
        mod_heat_out = os.path.join(resdir, 'merged_13_kegg_Module_heatmap.svg')
        if not filtered_mod_df.empty:
            try:
                plot_counts_heatmap(filtered_mod_df, output_file=mod_heat_out, clustermap=True, cmap=args.cmap)
                print(f'[kegg] Module heatmap saved to: {mod_heat_out}')
            except Exception as e:
                print('[kegg] Failed to plot Module heatmap:', e)

        # visualize KO top-N barplot
        ko_bar_out = os.path.join(resdir, 'merged_13_kegg_topKO_barplot.svg')
        if not filtered_ko_df.empty:
            try:
                plot_top_ko_bar(filtered_ko_df, top_n=args.ko_top_n, output_file=ko_bar_out)
                print(f'[kegg] KO barplot saved to: {ko_bar_out}')
            except Exception as e:
                print('[kegg] Failed to plot KO barplot:', e)
        return

    # fallback: single-file behavior
    # extraction
    if args.extract_tsv:
        extract_kegg_tsv(args.input, args.extract_tsv)

    # plotting
    if args.plot_out:
        plot_kegg_pathway_heatmap(args.input, top_n=args.top_n, output_file=args.plot_out, clustermap=args.clustermap, log_norm=args.log_norm, normalize=args.normalize, zscore_axis=args.zscore_axis, cmap=args.cmap)


if __name__ == '__main__':
    main()
