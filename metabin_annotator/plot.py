"""Unified plotting CLI for BASALT / metabin_annotator.

This module provides the implementation behind ``BASALT.plot`` so that
users can invoke plotting tools via::

	python -m BASALT.plot ...

Three main modes are currently supported via ``--mode``:

1. ``ete3`` (default):
	- Simple Newick tree rendering using ete3.
	- ``input``: Newick tree file.
	- ``--output``: output image path.

2. ``tree``:
	- GTDB-Tk integration: use placement as backbone, overlay taxonomy
	 labels and show ANI values in a parallel column (implemented in
	 :mod:`BASALT.tree_module`).
	- ``input``: reference Newick tree file.
	- ``--gtdb-out``: GTDB-Tk output directory (same as used for classify).
	- ``--output``: output image path.
	- ``--ani-reference`` (optional): genome ID used as ANI reference.

"""


from __future__ import annotations

import argparse
import os
import glob
from pathlib import Path
from typing import List, Optional, Sequence, Dict, Set

import pandas as pd


def _run_simple_ete3_tree(input_path: str, output_path: str, width: int, height: int) -> None:
	"""Render a simple tree using ete3 from a Newick file.

	This mode does not use GTDB-Tk outputs; it just renders the tree with
	leaf names and a scale bar.
	"""

	# In headless environments (no DISPLAY), force Qt to use an
	# offscreen platform so that ete3 can render PNGs without a GUI.
	if not os.environ.get("DISPLAY") and not os.environ.get("QT_QPA_PLATFORM"):
		os.environ["QT_QPA_PLATFORM"] = "offscreen"

	try:
		from ete3 import Tree, TreeStyle  # type: ignore
	except Exception as e:  # pragma: no cover - imported lazily
		raise RuntimeError(
			"ete3 is required for '--mode ete3'. Install with 'pip install ete3'."
		) from e

	t = Tree(str(input_path))
	ts = TreeStyle()
	ts.show_leaf_name = True
	ts.show_scale = True

	t.render(str(output_path), w=width, h=height, tree_style=ts)



def _run_gtdb_tree_mode(
	input_path: str,
	gtdb_out: str,
	output_path: str,
	ani_reference: Optional[str],
	width: int,
	height: int,
	metadata_tsv: Optional[str] = None,
) -> None:
	"""Run the GTDB-Tk aware tree plotting mode (``--mode tree``).

	This uses a circular (radial) layout by default and, if
	``metadata_tsv`` is provided, draws additional bar/heatmap faces for
	each genome/bin near the outer ring.
	"""

	try:
		from BASALT.tree_module import draw_gtdb_tree_with_ani
	except Exception as e:  # pragma: no cover
		raise RuntimeError(
			"BASALT.tree_module is required for '--mode tree'. "
			"Make sure the BASALT package is installed from this project."
		) from e

	# Use the tree drawing function from BASALT.tree_module to render
	# a GTDB-aware tree with ANI overlays and optional metadata faces.
	draw_gtdb_tree_with_ani(
		tree_file=input_path,
		gtdb_out_dir=gtdb_out,
		output_path=output_path,
		ani_reference=ani_reference,
		width=width,
		height=height,
		circular=True,
		metadata_tsv=metadata_tsv,
	)


def _extract_rank(taxonomy: str, prefix: str) -> str:
	"""Extract rank (e.g. ``g__``, ``f__``, ``o__``) from a taxonomy string."""

	if not taxonomy:
		return ""
	parts = [p.strip() for p in str(taxonomy).split(";") if p.strip()]
	for p in parts:
		if p.startswith(prefix):
			return p[len(prefix) :]
	return ""


def _extract_genus(taxonomy: str) -> str:
	return _extract_rank(taxonomy, "g__")


def _extract_family(taxonomy: str) -> str:
	return _extract_rank(taxonomy, "f__")


def _extract_order(taxonomy: str) -> str:
	return _extract_rank(taxonomy, "o__")


def _load_gtdb_summary(gtdb_out: str) -> pd.DataFrame:
	"""Load and concatenate all GTDB-Tk *summary.tsv tables under gtdb_out."""

	pattern = os.path.join(gtdb_out, "**", "*summary.tsv")
	summary_files = sorted(set(glob.glob(pattern, recursive=True)))
	if not summary_files:
		raise RuntimeError(f"No GTDB-Tk summary files found under {gtdb_out}")

	frames: List[pd.DataFrame] = []
	for sf in summary_files:
		try:
			df = pd.read_csv(sf, sep="\t", header=0, dtype=str)
		except Exception:
			continue
		if not df.empty:
			frames.append(df)
	if not frames:
		raise RuntimeError("GTDB-Tk summary files could not be read.")

	df_all = pd.concat(frames, ignore_index=True)
	if df_all.empty:
		raise RuntimeError("GTDB-Tk summary table is empty.")
	return df_all


def normalize_gtdb_id(genome_id: Optional[str]) -> Optional[str]:
	"""Normalize/robustly extract a core GTDB accession (GCF_/GCA_) from an ID.

	Returns None for invalid inputs (including 'nan'). If a GCF/GCA pattern
	is found, returns that substring (including version); otherwise returns
	the original string.
	"""
	if not isinstance(genome_id, str):
		return None
	s = genome_id.strip()
	if not s or s.lower() == "nan":
		return None
	import re

	m = re.search(r"(GC[AF]_\d+\.\d+)", s)
	if m:
		return m.group(1)
	return s


def _select_subtree_targets(
	gtdb_out: str,
	max_leaves: int = 100,
	focal_bins: Optional[Sequence[str]] = None,
) -> List[str]:
	"""Select IDs for a local subtree using a three-tier quota.

	The total leaf budget ``max_leaves`` is internally split into
	approximately 70% bins, 20% close references and 10% outgroups.
	When counts exceed the quota, downsampling is performed per-genus or
	per-family to keep representation balanced across clades.
	"""

	max_leaves = max(10, int(max_leaves))
	bins_quota = max(1, int(round(max_leaves * 0.7)))
	ref_quota_nominal = max(0, int(round(max_leaves * 0.2)))
	out_quota_nominal = max(0, max_leaves - bins_quota - ref_quota_nominal)

	df_all = _load_gtdb_summary(gtdb_out)

	# Detect key columns with relaxed heuristics.
	user_col = None
	classification_col = None
	closest_ref_col = None
	closest_tax_col = None
	other_refs_col = None

	for c in df_all.columns:
		lc = c.lower()
		if user_col is None and ("user_genome" in lc or lc == "user" or "genome" in lc):
			user_col = c
		if classification_col is None and "classification" in lc and "method" not in lc and "note" not in lc:
			classification_col = c
		if closest_ref_col is None and ("closest_genome_reference" in lc or ("closest" in lc and "reference" in lc)):
			closest_ref_col = c
		if closest_tax_col is None and ("closest_genome_taxonomy" in lc or ("closest" in lc and "taxonomy" in lc)):
			closest_tax_col = c
		if other_refs_col is None and "other_related_references" in lc:
			other_refs_col = c

	if user_col is None:
		user_col = df_all.columns[0]

	# 1) Bins layer: determine focal bins and downsample to bins_quota.
	focal_given: Set[str] = set()
	if focal_bins is not None:
		focal_given = {str(b).strip() for b in focal_bins if str(b).strip()}

	bins: List[str] = []
	bin_taxonomy: Dict[str, str] = {}
	bin_genus: Dict[str, str] = {}
	bin_family: Dict[str, str] = {}
	bin_order: Dict[str, str] = {}
	# map bin_id -> closest reference (raw string or None)
	bin_closest_ref: Dict[str, Optional[str]] = {}

	for _, row in df_all.iterrows():
		bid = str(row.get(user_col, "")).strip()
		if not bid:
			continue
		if focal_given and bid not in focal_given:
			continue
		if bid in bin_taxonomy:
			continue

		# Skip obvious missing/NaN ids
		if bid.lower() == "nan":
			continue

		tax = str(row.get(classification_col, "")) if classification_col is not None else ""
		bins.append(bid)
		bin_taxonomy[bid] = tax
		bin_genus[bid] = _extract_genus(tax)
		bin_family[bid] = _extract_family(tax)
		bin_order[bid] = _extract_order(tax)

		# record closest reference for later mapping (may be None)
		if closest_ref_col is not None:
			cref = row.get(closest_ref_col)
			cref_s = None
			if cref is not None:
				try:
					cref_s = str(cref).strip()
				except Exception:
					cref_s = None
			if cref_s and cref_s.upper() != "N/A":
				bin_closest_ref[bid] = cref_s
			else:
				bin_closest_ref[bid] = None

	if not bins:
		raise RuntimeError("No focal bins found in GTDB summary; check --bins or summary contents.")

	if len(bins) <= bins_quota:
		selected_bins = list(bins)
	else:
		by_genus: Dict[str, List[str]] = {}
		for bid in bins:
			g = bin_genus.get(bid) or "unclassified"
			by_genus.setdefault(g, []).append(bid)

		selected_bins: List[str] = []
		indices: Dict[str, int] = {g: 0 for g in by_genus}
		gens_sorted = sorted(by_genus.keys())
		while len(selected_bins) < bins_quota:
			progress = False
			for g in gens_sorted:
				idx = indices[g]
				group = by_genus[g]
				if idx < len(group):
					selected_bins.append(group[idx])
					indices[g] = idx + 1
					progress = True
					if len(selected_bins) >= bins_quota:
						break
			if not progress:
				break

	# 2) Reference layer: collect close references and type strains.
	available_for_others = max(0, max_leaves - len(selected_bins))
	# Quick-fix: allocate all remaining slots to other_related_references
	ref_quota = available_for_others
	out_quota = 0

	# Debug: report quota allocation for subtree selection
	print(f"[_select_subtree_targets] bins_quota={bins_quota}, ref_quota={ref_quota}, out_quota={out_quota}, selected_bins={len(selected_bins)}")

	ref_info: Dict[str, Dict[str, object]] = {}
	for _, row in df_all.iterrows():
		bid = str(row.get(user_col, "")).strip()
		if bid not in selected_bins:
			continue

		bin_tax = bin_taxonomy.get(bid, "")
		bin_fam = bin_family.get(bid, "")
		bin_ord = bin_order.get(bid, "")

		def _add_ref(ref_id: str, label: Optional[str], ani: Optional[float]) -> None:
			rid = str(ref_id or "").strip()
			if not rid or rid.upper() == "N/A":
				return
			entry = ref_info.setdefault(rid, {"ani_max": None, "is_type": False, "family": "", "order": ""})
			if ani is not None:
				cur = entry.get("ani_max")
				if cur is None or (isinstance(cur, (int, float)) and ani > float(cur)):
					entry["ani_max"] = float(ani)
			is_type = False
			if label:
				ls = str(label)
				if "(T)" in ls or ls.endswith("_T"):
					is_type = True
			if is_type:
				entry["is_type"] = True
			if bin_fam and not entry.get("family"):
				entry["family"] = bin_fam
			if bin_ord and not entry.get("order"):
				entry["order"] = bin_ord

		# Closest reference.
		if closest_ref_col is not None:
			ref_id = row.get(closest_ref_col)
			ani = None
			ani_col = None
			for c2 in df_all.columns:
				if "closest_genome_ani" in c2.lower():
					ani_col = c2
					break
			if ani_col is not None:
				try:
					ani = float(str(row.get(ani_col)))
				except Exception:
					ani = None
			ref_tax = str(row.get(closest_tax_col, "")) if closest_tax_col is not None else None
			_add_ref(str(ref_id), ref_tax, ani)

		# Other related references.
		if other_refs_col is not None:
			cell = row.get(other_refs_col)
			if isinstance(cell, str) and cell.strip() and cell.upper() != "N/A":
				items = [p.strip() for p in cell.split(";") if p.strip()]
				for item in items:
					parts = [p.strip() for p in item.split(",")]
					if len(parts) < 4:
						continue
					gid = parts[0]
					label = parts[1] if len(parts) >= 2 else None
					ani_val: Optional[float] = None
					try:
						ani_val = float(str(parts[3]).rstrip("%"))
					except Exception:
						ani_val = None
					_add_ref(gid, label, ani_val)

	selected_refs: List[str] = []
	if ref_quota > 0 and ref_info:
		by_family_type: Dict[str, List[tuple[str, Dict[str, object]]]] = {}
		by_family_other: Dict[str, List[tuple[str, Dict[str, object]]]] = {}
		for rid, info in ref_info.items():
			fam = str(info.get("family") or "unclassified")
			is_type = bool(info.get("is_type"))
			bucket = by_family_type if is_type else by_family_other
			bucket.setdefault(fam, []).append((rid, info))

		for fam in by_family_type:
			by_family_type[fam].sort(key=lambda x: float(x[1].get("ani_max") or 0.0), reverse=True)
		for fam in by_family_other:
			by_family_other[fam].sort(key=lambda x: float(x[1].get("ani_max") or 0.0), reverse=True)

		indices_type: Dict[str, int] = {f: 0 for f in by_family_type}
		families_sorted = sorted(by_family_type.keys())
		while len(selected_refs) < ref_quota and families_sorted:
			progress = False
			for fam in families_sorted:
				lst = by_family_type[fam]
				idx = indices_type[fam]
				if idx < len(lst):
					rid, _ = lst[idx]
					if rid not in selected_refs:
						selected_refs.append(rid)
					indices_type[fam] = idx + 1
					progress = True
					if len(selected_refs) >= ref_quota:
						break
			if not progress:
				break

		if len(selected_refs) < ref_quota and by_family_other:
			indices_other: Dict[str, int] = {f: 0 for f in by_family_other}
			families_other_sorted = sorted(by_family_other.keys())
			while len(selected_refs) < ref_quota:
				progress = False
				for fam in families_other_sorted:
					lst = by_family_other[fam]
					idx = indices_other[fam]
					if idx < len(lst):
						rid, _ = lst[idx]
						if rid not in selected_refs:
							selected_refs.append(rid)
						indices_other[fam] = idx + 1
						progress = True
						if len(selected_refs) >= ref_quota:
							break
				if not progress:
					break

	# 3) Outgroup layer: select representatives from related but distinct families.
	selected_outgroups: List[str] = []
	if out_quota_nominal > 0:
		order_counts: Dict[str, int] = {}
		ingroup_families: Set[str] = set()
		for bid in selected_bins:
			ord_val = bin_order.get(bid) or ""
			fam_val = bin_family.get(bid) or ""
			if ord_val:
				order_counts[ord_val] = order_counts.get(ord_val, 0) + 1
			if fam_val:
				ingroup_families.add(fam_val)
		primary_order = ""
		if order_counts:
			primary_order = max(order_counts.items(), key=lambda kv: kv[1])[0]

		from BASALT import tree_module as _tm  # type: ignore

		try:
			ref_tax = _tm._load_gtdb_reference_taxonomy("gtdb_data/taxonomy")  # type: ignore[attr-defined]
		except Exception:
			ref_tax = {}

		if ref_tax and primary_order:
			candidates_by_family: Dict[str, List[str]] = {}
			for gid, tax in ref_tax.items():
				fam = _extract_family(tax) or ""
				ord_val = _extract_order(tax) or ""
				if not ord_val or ord_val != primary_order:
					continue
				if fam and fam in ingroup_families:
					continue
				fam_key = fam or "unclassified"
				candidates_by_family.setdefault(fam_key, []).append(gid)

			if candidates_by_family:
				families_sorted2 = sorted(candidates_by_family.keys())
				indices2: Dict[str, int] = {f: 0 for f in families_sorted2}
				while len(selected_outgroups) < out_quota_nominal:
					progress = False
					for fam in families_sorted2:
						lst = candidates_by_family[fam]
						idx = indices2[fam]
						if idx < len(lst):
							gid = lst[idx]
							if gid not in selected_outgroups:
								selected_outgroups.append(gid)
							indices2[fam] = idx + 1
							progress = True
							if len(selected_outgroups) >= out_quota_nominal:
								break
					if not progress:
						break

	targets: List[str] = []
	# Map selected bins to their closest reference when possible (prefer refs for tree matching)
	for bid in selected_bins:
		cref = bin_closest_ref.get(bid)
		if cref:
			targets.append(cref)
		else:
			# fallback: include bin id if no closest reference is available
			targets.append(bid)
	for rid in selected_refs:
		if rid not in targets:
			targets.append(rid)
	for gid in selected_outgroups:
		if gid not in targets:
			targets.append(gid)

	# Return targets plus selected_bins and the bin->closest_ref map for downstream highlighting
	return targets, selected_bins, bin_closest_ref


def _run_gtdb_subtree_mode(
	input_path: str,
	gtdb_out: str,
	output_path: str,
	ani_reference: Optional[str],
	width: int,
	height: int,
	metadata_tsv: Optional[str] = None,
	focal_bins: Optional[Sequence[str]] = None,
	max_leaves: int = 100,
) -> None:
	"""Run the GTDB-Tk subtree plotting mode (``--mode subtree``)."""

	try:
		from BASALT.tree_module import draw_gtdb_subtree_with_ani
	except Exception as e:  # pragma: no cover
		raise RuntimeError(
			"BASALT.tree_module is required for '--mode subtree'. "
			"Make sure the BASALT package is installed from this project."
		) from e

	target_ids, selected_bins, bin_closest_ref = _select_subtree_targets(
		gtdb_out=gtdb_out,
		max_leaves=max_leaves,
		focal_bins=focal_bins,
	)

	# Determine backbone tree to use for mapping: prefer GTDB-Tk classify/backbone
	from glob import glob
	from ete3 import Tree  # type: ignore

	backbone_tree = str(input_path)
	# look for GTDB-Tk classify/backbone trees under gtdb_out
	candidates = sorted(glob(os.path.join(str(gtdb_out), "classify", "gtdbtk*.tree")))
	# prefer a file named 'gtdbtk.backbone' if present
	for c in candidates:
		if "backbone" in os.path.basename(c):
			backbone_tree = c
			break
	if not candidates and os.path.isfile(os.path.join(str(gtdb_out), "classify", "gtdbtk.bac120.classify.tree.6.tree")):
		backbone_tree = os.path.join(str(gtdb_out), "classify", "gtdbtk.bac120.classify.tree.6.tree")
	if candidates and backbone_tree == str(input_path):
		# choose the last candidate by default (most recent index)
		backbone_tree = candidates[-1]

	print(f"[subtree_backbone] using backbone tree: {backbone_tree}")

	leaf_names = set()
	try:
		tree_obj = None
		try:
			tree_obj = Tree(backbone_tree)
		except Exception:
			# fallback parse options
			tree_obj = Tree(backbone_tree, format=1, quoted_node_names=True)
		leaf_names = set(tree_obj.get_leaf_names())
	except Exception:
		leaf_names = set()

	def _map_to_leaf(tid: str) -> Optional[str]:
		if not tid:
			return None
		core = normalize_gtdb_id(tid) or tid
		# direct exact match
		if tid in leaf_names:
			return tid
		if core in leaf_names:
			return core
		# try substr match (leaf contains core)
		for ln in leaf_names:
			if core and core in ln:
				return ln
		# try common prefixes
		for prefix in ("RS_", "GB_"):
			cand = prefix + core
			if cand in leaf_names:
				return cand
		return None

	mapped = []
	unmapped = []
	for t in target_ids:
		m = _map_to_leaf(t)
		if m:
			if m not in mapped:
				mapped.append(m)
		else:
			unmapped.append(t)

	if unmapped:
		print(f"[subtree_mapping] unmapped_count={len(unmapped)} sample_unmapped={unmapped[:10]}")

	# Use mapped targets when available, otherwise fall back to original list
	final_targets = mapped if mapped else target_ids

	# Build highlight list: map selected_bins -> leaf names (if possible)
	highlight_leaf_names = []
	for bid in selected_bins:
		cref = bin_closest_ref.get(bid)
		if not cref:
			# try to map bin id itself
			m = _map_to_leaf(bid)
		else:
			m = _map_to_leaf(cref)
		if m and m not in highlight_leaf_names:
			highlight_leaf_names.append(m)

	draw_gtdb_subtree_with_ani(
		tree_file=backbone_tree,
		gtdb_out_dir=gtdb_out,
		output_path=output_path,
		target_ids=final_targets,
		ani_reference=ani_reference,
		max_leaves=max_leaves,
		highlight_ids=highlight_leaf_names,
		width=width,
		height=height,
		circular=True,
		metadata_tsv=metadata_tsv,
	)


def build_arg_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(
		prog="BASALT.plot",
		description=(
			"Unified plotting CLI for BASALT/metabin_annotator. "
			"Supports simple ete3 tree rendering and GTDB-Tk based trees."
		),
	)

	parser.add_argument(
		"input",
		help=(
			"Input file. For '--mode ete3' and '--mode tree', this is a "
			"Newick tree file."
		),
	)

	parser.add_argument(
		"-m",
		"--mode",
		choices=["ete3", "tree", "subtree"],
		default="ete3",
		help=(
			"Plotting mode: 'ete3' for a simple Newick tree, 'tree' for "
			"GTDB-Tk placement + taxonomy + ANI visualization, "
			"'subtree' for a local GTDB-based subtree around focal bins."
		),
	)

	parser.add_argument(
		"-o",
		"--output",
		required=True,
		help="Output image file path (e.g. tree.png).",
	)

	parser.add_argument(
		"--width",
		type=int,
		default=1000,
		help="Image width in pixels (backend-dependent).",
	)
	parser.add_argument(
		"--height",
		type=int,
		default=800,
		help="Image height in pixels (backend-dependent).",
	)

	# GTDB-Tk specific options for '--mode tree' / '--mode subtree'
	parser.add_argument(
		"--gtdb-out",
		help=(
			"GTDB-Tk output directory (directory that contains summary, ANI "
			"and placement files). Required for '--mode tree' and "
			"'--mode subtree'."
		),
	)
	parser.add_argument(
		"--ani-reference",
		help=(
			"Optional genome ID used as ANI reference when summarizing ANI "
			"hits in '--mode tree'."
		),
	)
	parser.add_argument(
		"--metadata-tsv",
		help=(
			"Optional TSV with per-genome metadata for outer-ring faces "
			"(columns like: id, genome_size, has_gene). Used only in "
			"'--mode tree' and '--mode subtree'."
		),
	)
	parser.add_argument(
		"--max-leaves",
		type=int,
		default=100,
		help=(
			"Approximate maximum number of leaves for '--mode subtree'. "
			"Internally split into bins / close references / outgroups "
			"using a 70/20/10 quota."
		),
	)
	parser.add_argument(
		"--bins",
		help=(
			"Optional comma-separated list of user_genome IDs to treat as "
			"focal bins in '--mode subtree'. If omitted, all genomes in "
			"the GTDB summary are used as focal bins before downsampling."
		),
	)

	return parser


def main(argv: Optional[List[str]] = None) -> None:
	"""Entry point for the BASALT / metabin_annotator plotting CLI."""

	parser = build_arg_parser()
	args = parser.parse_args(argv)

	input_path = Path(args.input)
	if not input_path.is_file():
		parser.error(f"Input file not found: {input_path}")

	output_path = Path(args.output)

	if args.mode == "ete3":
		_run_simple_ete3_tree(
			str(input_path),
			str(output_path),
			width=args.width,
			height=args.height,
		)
		return

	if args.mode == "tree":
		if not args.gtdb_out:
			parser.error("'--gtdb-out' is required when '--mode tree' is selected.")

		gtdb_out = Path(args.gtdb_out)
		if not gtdb_out.exists() or not gtdb_out.is_dir():
			parser.error(f"GTDB-Tk output directory not found: {gtdb_out}")

		_run_gtdb_tree_mode(
			input_path=str(input_path),
			gtdb_out=str(gtdb_out),
			output_path=str(output_path),
			ani_reference=args.ani_reference,
			width=args.width,
			height=args.height,
			metadata_tsv=args.metadata_tsv,
		)
		return

	if args.mode == "subtree":
		if not args.gtdb_out:
			parser.error("'--gtdb-out' is required when '--mode subtree' is selected.")

		gtdb_out = Path(args.gtdb_out)
		if not gtdb_out.exists() or not gtdb_out.is_dir():
			parser.error(f"GTDB-Tk output directory not found: {gtdb_out}")

		focal_bins: Optional[List[str]] = None
		if args.bins:
			focal_bins = [b.strip() for b in str(args.bins).split(",") if b.strip()]

		# Force subtree output to a single SVG with embedded legend. If the
		# user passed a non-SVG path, preserve the stem but use an SVG file
		# named "<stem>_with_legend.svg" to avoid producing multiple formats
		# from different code paths.
		_out_path = Path(output_path)
		if _out_path.suffix.lower() != ".svg":
			out_svg = _out_path.with_suffix("")
			out_svg = out_svg.with_name(out_svg.name + "_with_legend.svg")
		else:
			stem = _out_path.stem
			if not stem.endswith("_with_legend"):
				out_svg = _out_path.with_name(stem + "_with_legend.svg")
			else:
				out_svg = _out_path

		_run_gtdb_subtree_mode(
			input_path=str(input_path),
			gtdb_out=str(gtdb_out),
			output_path=str(out_svg),
			ani_reference=args.ani_reference,
			width=args.width,
			height=args.height,
			metadata_tsv=args.metadata_tsv,
			focal_bins=focal_bins,
			max_leaves=args.max_leaves,
		)
		return

	# Should not reach here due to 'choices', but keep a safeguard.
	parser.error(f"Unknown mode: {args.mode}")


if __name__ == "__main__":  # pragma: no cover
	main()
