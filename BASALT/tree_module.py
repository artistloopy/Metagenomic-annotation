"""Utilities for drawing phylogenetic trees from GTDB-Tk outputs using ete3.

Main idea
---------
- Use GTDB-Tk summary/placement/ANI outputs parsed by
  :func:`metabin_annotator.taxonomy.parse_gtdbtk_outputs`.
- Use placement information as the backbone (which genomes are placed),
  overlay taxonomy labels, and show ANI data in a parallel column next
  to the tree using ete3 faces.

This module does **not** run GTDB-Tk itself; it only visualizes existing
outputs given a reference tree in Newick format.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from metabin_annotator.taxonomy import parse_gtdbtk_outputs


def _strip_extensions(name: str) -> str:
	"""Strip common FASTA/archive extensions from an ID or filename.

	This mirrors the logic used in ``metabin_annotator.taxonomy`` so that
	genome IDs coming from GTDB-Tk outputs can be matched to leaf names in
	a reference Newick tree.
	"""

	lower = name.lower()
	exts = (
		".fna.gz",
		".fa.gz",
		".fasta.gz",
		".fna",
		".fa",
		".fasta",
		".gz",
		".zip",
		".tar.gz",
		".tgz",
	)
	for ext in exts:
		if lower.endswith(ext):
			return name[: -len(ext)]
	return name


def _normalize_id(raw: str) -> str:
	"""Normalize an ID for matching across GTDB-Tk outputs and tree leaves."""

	from os.path import basename

	if not raw:
		return ""
	base = basename(str(raw))
	return _strip_extensions(base)


def _normalize_core_gtdb_id(raw: str) -> str:
	"""Return a core GTDB accession (e.g. GCF_/GCA_ with version) or a cleaned ID.

	This is used to match IDs between summary files and tree leaves when
	prefixes like RS_/GB_ differ.
	"""
	import re

	if not raw:
		return ""
	s = str(raw).strip()
	m = re.search(r"(GC[AF]_\d+\.\d+)", s)
	if m:
		return m.group(1)
	# fallback: strip common prefixes like RS_/GB_ if present
	s2 = re.sub(r'^(RS_|GB_)', '', s)
	s2 = _strip_extensions(s2)
	return s2

from metagenome_tool.viz.base_plot import (
	TAXONOMY_COLORS,
	VIRIDIS_PALETTE,
	MAGMA_PALETTE,
	sample_palette as _sample_palette,
	phylum_to_color as _phylum_to_color,
	lighten_color as _lighten_color,
	make_tree_style as _make_tree_style,
)


def _extract_phylum(taxonomy: str) -> str:
	"""Extract phylum name from a GTDB/NCBI-style taxonomy string.

	Examples of accepted formats::

		d__Bacteria;p__Bacteroidota;c__Bacteroidia;...
		Bacteroidota;Bacteroidia;...
	"""

	if not taxonomy:
		return ""

	parts = [p.strip() for p in str(taxonomy).split(";") if p.strip()]
	if not parts:
		return ""

	phylum = ""
	for p in parts:
		if p.startswith("p__"):
			phylum = p[3:]
			break
	if not phylum:
		# Fallback: use first non-domain part without rank prefix.
		candidate = parts[0]
		if candidate.startswith(("d__", "k__", "p__")) and "__" in candidate:
			candidate = candidate.split("__", 1)[1]
		phylum = candidate

	return phylum


def _extract_genus(taxonomy: str) -> str:
	"""Extract genus from taxonomy string (supports 'g__' prefix or fallback)."""
	if not taxonomy:
		return ""
	parts = [p.strip() for p in str(taxonomy).split(";") if p.strip()]
	for p in parts:
		if p.startswith("g__"):
			return p[3:]
	# fallback: pick first part that looks like a genus (contains no rank prefix)
	for p in parts[::-1]:
		if "__" not in p:
			return p
	return ""


def load_gtdb_results(out_dir: str | Path) -> Dict[str, Dict[str, Any]]:
	"""Load GTDB-Tk results and normalize keys for easier matching.

	Parameters
	----------
	out_dir:
		Directory containing GTDB-Tk outputs (same as used for
		:func:`parse_gtdbtk_outputs`).

	Returns
	-------
	dict
		Mapping ``normalized_genome_id`` -> info dict with at least
		``taxonomy`` and optionally ``ani`` (list) and ``placement`` (list).
	"""

	out_dir = str(out_dir)
	raw = parse_gtdbtk_outputs(out_dir)
	normalized: Dict[str, Dict[str, Any]] = {}
	for gid, info in raw.items():
		key = _normalize_id(gid)
		normalized[key] = dict(info)
	return normalized


def _load_gtdb_reference_taxonomy(base_dir: str | Path) -> Dict[str, str]:
	"""Load GTDB reference taxonomy for all GTDB leaves.

	This reads the bundled ``gtdb_data/taxonomy/gtdb_taxonomy.tsv`` table
	and returns a mapping ``normalized_leaf_id -> taxonomy_string``.
	"""

	import os

	base_dir = str(base_dir)
	# 在仓库结构中，gtdb_data 与 src 同级；这里从当前模块文件
	# 的上级目录推断 gtdb_data 位置，以便在作为包安装时仍能工作。
	module_root = Path(__file__).resolve().parents[2]
	default_tax_path = module_root / "gtdb_data" / "taxonomy" / "gtdb_taxonomy.tsv"

	# 用户也可以通过 base_dir 相对路径提供一个自定义 taxonomy TSV
	candidate_paths = [
		default_tax_path,
		Path(base_dir) / "gtdb_taxonomy.tsv",
	]

	tax_path: Optional[Path] = None
	for p in candidate_paths:
		if p.is_file():
			tax_path = p
			break

	if tax_path is None:
		return {}

	ref_map: Dict[str, str] = {}
	with tax_path.open("r", encoding="utf-8") as fh:
		for line in fh:
			line = line.rstrip("\n")
			if not line:
				continue
			parts = line.split("\t")
			if len(parts) < 2:
				continue
			leaf_id, tax = parts[0].strip(), parts[1].strip()
			if not leaf_id or not tax:
				continue
			key = _normalize_id(leaf_id)
			ref_map[key] = tax

	return ref_map


def _select_ani_value(ani_hits: List[Dict[str, Any]], reference: Optional[str] = None) -> Optional[float]:
	"""Select a representative ANI value from a list of hits.

	If ``reference`` is provided, prefer hits where ``other == reference``.
	Otherwise, return the maximum ANI value.
	"""

	if not ani_hits:
		return None

	ref_key = _normalize_id(reference) if reference else None
	best: Optional[float] = None

	for hit in ani_hits:
		other = _normalize_id(str(hit.get("other", "")))
		val = hit.get("ani")
		try:
			ani_val = float(val)
		except Exception:
			continue

		if ref_key is not None and other != ref_key:
			continue

		if best is None or ani_val > best:
			best = ani_val

	# If we filtered by reference and found nothing, fall back to global max
	if best is None and ref_key is not None:
		for hit in ani_hits:
			val = hit.get("ani")
			try:
				ani_val = float(val)
			except Exception:
				continue
			if best is None or ani_val > best:
				best = ani_val

	return best


def _ani_to_color(ani: float) -> str:

	"""Map ANI value (0-100) to a Viridis-derived hex color.

	Returns a neutral light color for missing values.
	"""

	if ani is None:
		return "#f5f5f5"
	"""Map ANI value (0-100) to a Viridis-derived hex color.

	Returns a neutral light color for missing values.
	"""

	if ani is None:
		return "#f5f5f5"
	try:
		val = float(ani)
	except Exception:
		return "#f5f5f5"
	val = max(0.0, min(100.0, val))  # clamp
	norm = val / 100.0  # normalize to 0..1
	return _sample_palette(VIRIDIS_PALETTE, norm, 0.0, 1.0)



def _phylum_to_color(phylum: str) -> str:
	"""Map a phylum name to a color using prefix matching.

	If no suitable entry is found in ``TAXONOMY_COLORS``, return a
	neutral light gray.
	"""

	if not phylum:
		return "#e0e0e0"

	color_key = phylum.lower()
	for k, v in TAXONOMY_COLORS.items():
		if color_key.startswith(k):
			return v
	return "#e0e0e0"


def _lighten_color(color: str, factor: float = 0.5) -> str:
	"""Return a lighter version of ``color`` by mixing with white.

	``factor`` in [0, 1]: 0 -> original color, 1 -> pure white.
	"""

	color = color.lstrip("#")
	if len(color) != 6:
		return color if color.startswith("#") else f"#{color}"

	r = int(color[0:2], 16)
	g = int(color[2:4], 16)
	b = int(color[4:6], 16)

	r = int(r + (255 - r) * factor)
	g = int(g + (255 - g) * factor)
	b = int(b + (255 - b) * factor)

	return f"#{r:02x}{g:02x}{b:02x}"


def _prepare_qt_env() -> None:
	"""Configure Qt/ete3 backend for headless rendering.

	- Use offscreen Qt platform when there is no DISPLAY.
	- Try importing PyQt5 so that ete3 can find a Qt backend explicitly.
	"""

	import os

	if not os.environ.get("DISPLAY") and not os.environ.get("QT_QPA_PLATFORM"):
		os.environ["QT_QPA_PLATFORM"] = "offscreen"

	try:  # pragma: no cover - 图形后端仅在渲染时使用
		import PyQt5  # type: ignore  # noqa: F401
	except Exception:
		# 如果没有 PyQt5，就保持 ete3 的默认行为。
		pass


# Tree style creation is provided by metagenome_tool.viz.base_plot.make_tree_style


def _add_support_markers(tree, min_support: float = 0.9) -> None:
	"""Add small dot markers on internal nodes with high support.

	- Does not show numeric values to avoid clutter.
	- ``min_support`` is interpreted as 0–1; if node.support>1 we
	  assume it is in 0–100 and rescale.
	"""

	from ete3 import faces  # type: ignore

	for node in tree.traverse():
		if node.is_leaf():
			continue
		val = getattr(node, "support", None)
		if val is None:
			# 某些树可能把支持度存在 name 里，尝试解析。
			try:
				val = float(getattr(node, "name", ""))
			except Exception:
				continue
		try:
			s = float(val)
		except Exception:
			continue
		# 统一到 0–1 区间
		if s > 1.0:
			s = s / 100.0
		if s < min_support:
			continue
		# Map support in [min_support, 1] to dot radius (2-6 px)
		frac = (s - min_support) / max(1e-6, 1.0 - min_support)
		frac = max(0.0, min(1.0, frac))
		radius = 2 + int(4 * frac)  # 2–6 pixels
		# Use a semi-opaque grey by choosing a mid-grey color; ete3 may not
		# accept alpha in hex, so pick a lighter grey for the semi-transparent
		# visual effect.
		dot = faces.CircleFace(radius=radius, color="#777777")
		# Place above the node so it doesn't interfere with aligned columns.
		# Place the circle centered on the branch line (branch-right places
		# the face adjacent to the branch). Adjust margins so the circle's
		# center aligns with the branch visually.
		try:
			# small negative left margin to nudge center onto branch line
			dot.margin_left = -max(0, radius // 2)
		except Exception:
			pass
		node.add_face(dot, column=0, position="branch-right")


def annotate_tree_with_gtdb(
	tree,
	results: Dict[str, Dict[str, Any]],
	ani_reference: Optional[str] = None,
	taxonomy_column: int = 0,
	ani_column: int = 1,
	metadata: Optional[Dict[str, Dict[str, Any]]] = None,
) -> None:
	"""Annotate an ete3 ``Tree`` with taxonomy labels and ANI / metadata faces.

	- Placement information is used to highlight branches that have
	  GTDB-Tk placement records ("placement" as the backbone).
	- Taxonomy strings are shown as an aligned text column.
	- ANI values are shown as another aligned column next to the tree.
	- Optional ``metadata`` can be used to draw extra faces, such as
	  genome-size bars or presence/absence heatmap blocks.
	"""

	# Local import so that ete3 remains an optional dependency for the
	# overall package.
	from ete3 import TextFace, NodeStyle, faces  # type: ignore

	# 先构建一个针对整棵树的 taxonomy 映射：
	# 1) 你的 GTDB summary 结果 (results)
	# 2) 全 GTDB 参考 taxonomy 表（gtdb_data/taxonomy/gtdb_taxonomy.tsv）
	ref_tax = _load_gtdb_reference_taxonomy(base_dir=Path("gtdb_data/taxonomy"))
	taxonomy_map: Dict[str, str] = {}
	for lid, info in results.items():
		taxonomy = str(info.get("taxonomy") or "").strip()
		if taxonomy:
			taxonomy_map[lid] = taxonomy
	for lid, tax in ref_tax.items():
		# 不覆盖已有的（以 summary 为准）
		if lid not in taxonomy_map:
			taxonomy_map[lid] = tax

	# 记录每个门对应的叶节点，用于后续为整个演化支着色背景。
	phylum_leaves: Dict[str, List[Any]] = {}

	for leaf in tree.iter_leaves():
		key = _normalize_id(leaf.name)
		info = results.get(key, {})
		taxonomy = taxonomy_map.get(key, str(info.get("taxonomy") or ""))
		if not taxonomy and not info:
			continue

		# 从现有样式开始叠加（如果之前已设置），否则新建一个
		# NodeStyle，后续分支颜色和 placement 高亮都在同一个 style
		# 上组合，避免互相覆盖。
		try:
			style = leaf._get_style()  # type: ignore[attr-defined]
		except Exception:
			style = None
		if style is None:
			style = NodeStyle()

		ani_hits: List[Dict[str, Any]] = info.get("ani") or []
		placement: List[Dict[str, Any]] = info.get("placement") or []

		# Determine phylum and corresponding color
		phylum = _extract_phylum(taxonomy)
		color = _phylum_to_color(phylum)
		phylum_leaves.setdefault(phylum, []).append(leaf)

		# 用门级颜色给终端分支线着色，使树的拓扑结构
		# 与分类信息在视觉上对应起来。
		style["hz_line_color"] = color
		style["vt_line_color"] = color

		# Color strip between leaf name and metadata columns
		# (implemented as a colored rectangle face). 放大一点以便肉眼
		# 更容易区分不同门的颜色。
		strip_face = faces.RectFace(width=50, height=14, fgcolor=color, bgcolor=color)
		# small white gap to the right to separate from next aligned column
		strip_face.margin_right = 2
		leaf.add_face(strip_face, column=taxonomy_column, position="aligned")

		# Taxonomy label text placed after the colored strip. We keep the
		# text background transparent and add a small left margin so that
		# it does not touch the strip, improving readability for long
		# taxonomy strings.
		if taxonomy:
			tax_face = TextFace(str(taxonomy), fsize=10)
			tax_face.margin_left = 10
			leaf.add_face(tax_face, column=taxonomy_column + 1, position="aligned")

		# ANI column (single representative value) as a small color block
		# followed by a numeric percentage.
		ani_val = _select_ani_value(ani_hits, reference=ani_reference)
		if ani_val is not None:
			ani_color = _ani_to_color(ani_val)
			ani_col_index = max(ani_column, taxonomy_column + 2)

			# Background color block (slightly smaller for a cleaner look).
			ani_rect = faces.RectFace(width=30, height=8, fgcolor=ani_color, bgcolor=ani_color)
			ani_rect.margin_left = 5
			ani_rect.margin_right = 2
			leaf.add_face(ani_rect, column=ani_col_index, position="aligned")

			# Numeric ANI value placed after the block, with a percent
			# sign. Use a neutral grey text color.
			ani_text = TextFace(f"{ani_val:.1f}%", fsize=8, fgcolor="#555555")
			ani_text.margin_left = 5
			ani_text.margin_right = 2
			leaf.add_face(ani_text, column=ani_col_index + 1, position="aligned")

		# Optional extra metadata faces near the outer edge:
		# - genome-size bar (width proportional to genome size)
		# - presence/absence block for a particular gene/feature.
		if metadata is not None and key in metadata:
			md = metadata.get(key, {})
			genome_size = md.get("genome_size")
			has_gene = md.get("has_gene")

			# Place metadata faces after ANI block + text so that they
			# appear closest to the outer ring in circular layouts.
			meta_col = (ani_col_index + 2) if ani_val is not None else max(ani_column, taxonomy_column + 2)

			# Genome-size bar: expect genome_size in bp; scale to a pixel
			# width in a gentle way so that very large genomes don't
			# dominate the figure. We also print the value in Mb above/
			# beside the bar (e.g. "2.5 Mb").
			try:
				if genome_size is not None:
					gs_float = float(genome_size)
					mbp = max(0.0, gs_float / 1e6)
					bar_width = int(20 + 8 * min(mbp, 10.0))
					# color the genome-size bar using MAGMA palette based on MBp (0-10 Mbp)
					m_frac = min(mbp / 10.0, 1.0)
					bar_color = _sample_palette(MAGMA_PALETTE, m_frac, 0.0, 1.0)
					bar_face = faces.RectFace(
						width=bar_width,
						height=10,
						fgcolor=bar_color,
						bgcolor=bar_color,
					)
					bar_face.margin_right = 2
					leaf.add_face(bar_face, column=meta_col, position="aligned")
					# Text label with units (Mb) next to the bar.
					label = TextFace(f"{mbp:.1f} Mb", fsize=8)
					leaf.add_face(label, column=meta_col + 1, position="aligned")
			except Exception:
				pass

			# Presence/absence heatmap-style block for a feature.
			if has_gene is not None:
				flag = str(has_gene).strip().lower()
				present = flag in ("1", "true", "yes", "y")
				# Gene presence/absence color scheme:
				# - present: deep teal (#008B8B)
				# - absent: light gray (#D3D3D3)
			color = "#008B8B" if present else "#D3D3D3"
			heat_face = faces.RectFace(width=10, height=10, fgcolor=color, bgcolor=color)
			heat_face.margin_left = 1
			heat_face.margin_right = 1
			leaf.add_face(heat_face, column=meta_col + 2, position="aligned")

		# Highlight leaves that have placement info (placement as backbone)，
		# 在现有 style 上叠加，而不是创建全新的 style。
		if placement:
			style["bgcolor"] = "#ffe5e5"  # light highlight for placed tips
			style["hz_line_width"] = 2
			style["vt_line_width"] = 2

		# 应用综合后的样式（包含分支颜色 + placement 高亮）。
		leaf.set_style(style)

	# 为每一个门对应的演化支（clade）添加淡色背景，帮助整体识别。
	from ete3 import NodeStyle as _NS  # type: ignore
	for phylum, leaves in phylum_leaves.items():
		if not phylum or len(leaves) < 2:
			continue
		base_color = _phylum_to_color(phylum)
		if base_color == "#e0e0e0":
			# 未知/非重点门不额外高亮背景。
			continue
		try:
			clade = tree.get_common_ancestor(leaves)
		except Exception:
			continue
		try:
			cstyle = clade._get_style()  # type: ignore[attr-defined]
		except Exception:
			cstyle = None
		if cstyle is None:
			cstyle = _NS()
		# 使用更浅的同色系作为背景，模拟“半透明高亮”。
		cstyle["bgcolor"] = _lighten_color(base_color, factor=0.6)
		clade.set_style(cstyle)



def _load_metadata_tsv(path: str | Path) -> Dict[str, Dict[str, Any]]:
	"""Load per-genome metadata from a TSV file.

	Expected minimal columns::

		id\tgenome_size\thas_gene

	- ``id``: genome or bin identifier (will be normalized like GTDB IDs).
	- ``genome_size``: genome size in base pairs (or any numeric unit).
	- ``has_gene``: 1/0, yes/no, true/false for presence of a feature.
	"""

	import csv

	path = Path(path)
	if not path.is_file():
		return {}

	meta: Dict[str, Dict[str, Any]] = {}
	with path.open("r", encoding="utf-8") as fh:
		reader = csv.DictReader(fh, delimiter="\t")
		for row in reader:
			raw_id = row.get("id") or row.get("bin_id") or row.get("genome_id")
			if not raw_id:
				continue
			key = _normalize_id(str(raw_id))
			entry: Dict[str, Any] = {}
			if "genome_size" in row and row["genome_size"] not in (None, ""):
				entry["genome_size"] = row["genome_size"]
			if "has_gene" in row and row["has_gene"] not in (None, ""):
				entry["has_gene"] = row["has_gene"]
			meta[key] = entry
	return meta


def draw_gtdb_tree_with_ani(
	tree_file: str | Path,
	gtdb_out_dir: str | Path,
	output_path: str | Path,
	ani_reference: Optional[str] = None,
	width: int = 1000,
	height: int = 800,
	circular: bool = True,
	metadata_tsv: Optional[str | Path] = None,
) -> None:
	"""Draw a phylogenetic tree with GTDB-Tk placement, taxonomy and ANI data.

	Parameters
	----------
	tree_file:
		Newick tree file to use as the backbone tree.
	gtdb_out_dir:
		Directory with GTDB-Tk outputs (summary / ANI / placement files).
	output_path:
		Path to the rendered image (e.g. ``tree_ani.png``).
	ani_reference:
		Optional genome ID to use as reference for ANI (e.g. a
		reference genome). If omitted, the maximum ANI over all hits
		for each genome is shown.
	width, height:
		Output image size in pixels.
	"""

	from ete3 import Tree  # type: ignore

	# 配置 Qt/ete3 后端（offscreen + PyQt5，如果可用）。
	_prepare_qt_env()

	tree_file = str(tree_file)
	output_path = str(output_path)

	# Load tree. GTDB-Tk backbone / decorated trees may contain
	# internal node labels with colons and quotes (e.g.
	# '100.0:o__Brevinematales'), which can confuse ete3's default
	# parser. Try the default first, then fall back to a more
	# permissive format/quoted-node parsing.
	try:
		t = Tree(tree_file)
	except Exception:
		# format=1 enables support values on internal nodes; enabling
		# quoted_node_names helps with labels that include colons or
		# other special characters.
		t = Tree(tree_file, format=1, quoted_node_names=True)

	# Root the tree using midpoint rooting so that the direction of
	# evolution is well-defined even without an explicit outgroup.
	try:
		mid = t.get_midpoint_outgroup()
		if mid is not None:
			t.set_outgroup(mid)
	except Exception:
		pass

	# Load and normalize GTDB results
	results = load_gtdb_results(gtdb_out_dir)

	# Optional per-genome metadata for extra faces (bars/heatmaps).
	meta_map: Optional[Dict[str, Dict[str, Any]]] = None
	if metadata_tsv is not None:
		try:
			meta_map = _load_metadata_tsv(metadata_tsv)
		except Exception:
			meta_map = None

	# Annotate tree with placement, taxonomy, ANI and optional metadata.
	annotate_tree_with_gtdb(t, results, ani_reference=ani_reference, metadata=meta_map)
	# Add bootstrap/support markers on internal nodes (no numeric labels).
	_add_support_markers(t)

	# 统一创建 TreeStyle，使整体布局与子树绘图保持一致。
	ts = _make_tree_style(circular=circular)

	# Use dpi=300 for bitmap outputs; for vector outputs (svg/pdf) omit dpi
	_out = str(output_path).lower()
	bitmap_exts = (".png", ".jpg", ".jpeg", ".tiff", ".bmp")
	render_kwargs = {"w": width, "h": height, "tree_style": ts}
	if any(_out.endswith(x) for x in bitmap_exts):
		render_kwargs["dpi"] = 300

	t.render(output_path, **render_kwargs)

	# If vector SVG, post-process to add a legend in empty space
	if str(output_path).lower().endswith(".svg"):
		try:
			_postprocess_svg_add_legend(output_path, t, results)
		except Exception:
			pass


def draw_gtdb_subtree_with_ani(
	tree_file: str | Path,
	gtdb_out_dir: str | Path,
	output_path: str | Path,
	target_ids: Optional[List[str]] = None,
	ani_reference: Optional[str] = None,
	max_leaves: int = 100,
	highlight_ids: Optional[List[str]] = None,
	width: int = 800,
	height: int = 800,
	circular: bool = True,
	metadata_tsv: Optional[str | Path] = None,
) -> None:
	"""Draw a zoomed-in subtree for a set of genomes (e.g. your bins).

	This function assumes a pre-selected set of target IDs (bins +
	references + outgroups). It:

	1. Loads the full backbone tree (GTDB-Tk classify backbone).
	2. Locates leaves matching ``target_ids`` (after normalisation).
	3. Takes the lowest common ancestor (LCA) of these leaves.
	4. Copies that clade and prunes it so only target leaves remain.
	5. Annotates the subtree with taxonomy/ANI and renders it.
	"""

	from ete3 import Tree  # type: ignore

	_prepare_qt_env()

	tree_file = str(tree_file)
	output_path = str(output_path)

	try:
		full_tree = Tree(tree_file)
	except Exception:
		full_tree = Tree(tree_file, format=1, quoted_node_names=True)

	results = load_gtdb_results(gtdb_out_dir)

	if target_ids is None:
		# Fallback: show all genomes present in GTDB-Tk results.
		target_norm: Set[str] = set(results.keys())
	else:
		target_norm = {_normalize_core_gtdb_id(tid) for tid in target_ids}

	# Map normalised IDs -> leaf nodes in the full tree.
	leaves_by_norm: Dict[str, List[Any]] = {}
	for leaf in full_tree.iter_leaves():
		key = _normalize_core_gtdb_id(leaf.name)
		leaves_by_norm.setdefault(key, []).append(leaf)

	selected_leaves: List[Any] = []
	for key in target_norm:
		selected_leaves.extend(leaves_by_norm.get(key, []))

	if not selected_leaves:
		raise ValueError("No target leaves found in the backbone tree for the provided IDs.")

	# Determine an LCA anchor and climb ancestors so the subtree provides
	# enough background context. The climb target is at least 100 leaves
	# (to avoid overly narrow context), but otherwise guided by the
	# requested `max_leaves` value.
	lca = full_tree.get_common_ancestor(selected_leaves)
	leaf_threshold = max(100, int(max_leaves or 100))

	anchor = lca
	try:
		while anchor.up is not None and len(anchor.get_leaves()) < leaf_threshold:
			anchor = anchor.up
	except Exception:
		anchor = lca

	subtree = anchor.copy()
	# Background downsampling: compress subtree leaves to a manageable size
	# while protecting mandatory leaves (highlight + original targets).
	try:
		all_leaves = list(subtree.iter_leaves())
		total_leaves = len(all_leaves)
		# desired final total: use the user-provided `max_leaves` as the
		# target final leaf count (so `--max-leaves 100` -> ~100 leaves).
		desired_total = int(max_leaves or 100)

		# Build normalized key -> leaf mapping
		leaf_core_map = {}
		for leaf in all_leaves:
			key = _normalize_core_gtdb_id(leaf.name)
			leaf_core_map.setdefault(key, []).append(leaf)

		# Mandatory cores: targets plus highlight ids
		mandatory_cores: Set[str] = set()
		try:
			mandatory_cores.update({_normalize_core_gtdb_id(x) for x in target_ids or [] if x})
		except Exception:
			pass
		if highlight_ids:
			try:
				mandatory_cores.update({_normalize_core_gtdb_id(x) for x in highlight_ids if x})
			except Exception:
				pass

		# Collect mandatory leaves to keep
		mandatory_leaves = []
		for core in mandatory_cores:
			for lf in leaf_core_map.get(core, []):
				if lf not in mandatory_leaves:
					mandatory_leaves.append(lf)

		remaining_slots = max(0, desired_total - len(mandatory_leaves))
		# --- Clade collapsing: for large genus-only clades made entirely of
		# background (non-mandatory) leaves, replace the clade with a single
		# collapsed tip (triangle-like face). The triangle 'depth' is encoded
		# via font size / repeated glyph and is proportional to clade size.
		collapse_min_size = 8
		from ete3 import faces as _faces, TextFace as _TextFace

		# collect genus buckets within subtree
		genus_map: Dict[str, List[Any]] = {}
		for lf in all_leaves:
			core = _normalize_core_gtdb_id(lf.name)
			tax = results.get(core, {}).get("taxonomy") if isinstance(results, dict) else None
			gen = _extract_genus(tax or "") or "unclassified"
			genus_map.setdefault(gen, []).append(lf)

		# nodes to collapse (postorder to avoid modifying parents before children)
		collapse_nodes: List[Any] = []
		for gen, leaves in genus_map.items():
			if len(leaves) < collapse_min_size:
				continue
			# if none of the leaves are mandatory, consider collapsing their LCA
			if any(lf in mandatory_leaves for lf in leaves):
				continue
			try:
				lca = subtree.get_common_ancestor(leaves)
			except Exception:
				continue
			# ensure LCA contains only these leaves (avoid collapsing mixed clades)
			if set(lca.get_leaves()) == set(leaves):
				# avoid collapsing root or immediate children of root
				if lca.up is None:
					continue
				collapse_nodes.append((lca, len(leaves), gen))

		# perform collapsing: replace each node with a single leaf child
		for node, n_leaves, gen in sorted(collapse_nodes, key=lambda x: -x[1]):
			parent = node.up
			if parent is None:
				continue
			# create a new leaf under parent to represent the collapsed clade
			label = f"{gen} ({n_leaves})"
			new_leaf = parent.add_child(name=label)
			# style the new leaf and add a triangle-like text face whose size
			# encodes diversity
			size = 8 + int(min(18, max(0, (n_leaves // 4))))
			tri = _TextFace("▲", fsize=size, fgcolor="#444444")
			# add count text next to triangle
			count = _TextFace(f" {n_leaves}", fsize=max(8, int(size * 0.6)), fgcolor="#444444")
			new_leaf.add_face(tri, column=0, position="branch-right")
			new_leaf.add_face(count, column=1, position="branch-right")
			# detach the original node (removes the clade)
			node.detach()

		# If we already within target, keep subtree as-is but ensure mandatory kept
		if total_leaves <= desired_total:
			keep_set = set(all_leaves)
		else:
			# Group remaining (non-mandatory) leaves by genus for balanced sampling
			genus_buckets: Dict[str, List[Any]] = {}
			for lf in all_leaves:
				if lf in mandatory_leaves:
					continue
				core = _normalize_core_gtdb_id(lf.name)
				tax = results.get(core, {}).get("taxonomy") if isinstance(results, dict) else None
				genus = _extract_genus(tax or "") or "unclassified"
				genus_buckets.setdefault(genus, []).append(lf)

			# Round-robin pick one per genus until slots exhausted
			selected_bg: List[Any] = []
			if genus_buckets:
				indices = {g: 0 for g in genus_buckets}
				gens_sorted = sorted(genus_buckets.keys())
				while len(selected_bg) < remaining_slots:
					progress = False
					for g in gens_sorted:
						lst = genus_buckets[g]
						idx = indices[g]
						if idx < len(lst):
							selected_bg.append(lst[idx])
							indices[g] = idx + 1
							progress = True
							if len(selected_bg) >= remaining_slots:
								break
					if not progress:
						break

			# If still not enough, fill by regular interval sampling from leftovers
			if len(selected_bg) < remaining_slots:
				leftovers = [lf for lf in all_leaves if lf not in mandatory_leaves and lf not in selected_bg]
				if leftovers:
					step = max(1, len(leftovers) // (remaining_slots - len(selected_bg) + 1))
					for i in range(0, len(leftovers), step):
						selected_bg.append(leftovers[i])
						if len(selected_bg) >= remaining_slots:
							break

			keep_set = set(mandatory_leaves) | set(selected_bg)

		# Prune subtree to keep_set
		try:
			if keep_set:
				subtree.prune(list(keep_set), preserve_branch_length=True)
		except Exception:
			pass
	except Exception:
		# If any downsampling error, fall back to original subtree
		pass

	# Midpoint root the subtree for consistent orientation.
	try:
		mid = subtree.get_midpoint_outgroup()
		if mid is not None:
			subtree.set_outgroup(mid)
	except Exception:
		pass

	meta_map: Optional[Dict[str, Dict[str, Any]]] = None
	if metadata_tsv is not None:
		try:
			meta_map = _load_metadata_tsv(metadata_tsv)
		except Exception:
			meta_map = None

	annotate_tree_with_gtdb(subtree, results, ani_reference=ani_reference, metadata=meta_map)
	_add_support_markers(subtree)

	# Apply palette:
	# - Focal Bins (scarlet): #FF3B30
	# - References (bright blue): #007AFF
	# - Main Branches: #2C3E50
	# - Background leaves: #BDC3C7
	focal_color = "#FF3B30"
	ref_color = "#007AFF"
	branch_color = "#2C3E50"
	bg_leaf_color = "#BDC3C7"

	# 1) Set main branch color for all internal nodes
	from ete3 import NodeStyle  # type: ignore
	for node in subtree.traverse():
		try:
			nstyle = node._get_style()
		except Exception:
			nstyle = None
		if nstyle is None:
			nstyle = NodeStyle()
		# set branch line colors for main branches
		nstyle["hz_line_color"] = branch_color
		nstyle["vt_line_color"] = branch_color
		node.set_style(nstyle)

	# 2) Color leaves: focal bins (highlight_ids) -> scarlet; references -> blue; others -> background
	highlight_norm = {_normalize_core_gtdb_id(h) for h in highlight_ids or [] if h}
	target_norms = {_normalize_core_gtdb_id(t) for t in (target_ids or []) if t}
	ref_norms = target_norms - highlight_norm

	for leaf in subtree.iter_leaves():
		core = _normalize_core_gtdb_id(leaf.name)
		try:
			style = leaf._get_style()
		except Exception:
			style = None
		if style is None:
			style = NodeStyle()

		if core in highlight_norm:
			# focal bins: strong scarlet background and thicker lines
			style["bgcolor"] = focal_color
			style["hz_line_width"] = 3
			style["vt_line_width"] = 3
		elif core in ref_norms:
			# references: blue strip -- set a subtle background and thinner highlight
			style["bgcolor"] = "#e6f0ff"
			style["hz_line_color"] = ref_color
			style["vt_line_color"] = ref_color
			style["hz_line_width"] = 2
			style["vt_line_width"] = 2
		else:
			# background leaves: very muted
			style["bgcolor"] = bg_leaf_color
			style["hz_line_width"] = 1
			style["vt_line_width"] = 1

		leaf.set_style(style)

	# --- Multi-ring faces: phylum strip (inner), binary heatmap (middle), abundance bar (outer)
	# Genes to show in heatmap (binary presence/absence)
	genes = ["dsrAB", "mcrA"]

	from ete3 import faces, TextFace, RectFace  # type: ignore

	# prepare abundance values if present in metadata
	abund_vals = []
	if meta_map is not None:
		for leaf in subtree.iter_leaves():
			core = _normalize_core_gtdb_id(leaf.name)
			md = meta_map.get(core, {})
			val = None
			for k in ("relative_abundance", "abundance", "rel_abundance", "abund"):
				if k in md:
					try:
						val = float(md[k])
					except Exception:
						val = None
					if val is not None:
						break
			if val is not None:
				abund_vals.append(max(1e-9, val))

	max_log = 1.0
	if abund_vals:
		import math
		log_vals = [math.log10(v + 1e-9) for v in abund_vals]
		max_log = max(log_vals) if log_vals else 1.0

	# Determine a safe base column for our extra aligned faces.
	# Compute the maximum aligned column already used across leaves
	# and append our new columns immediately after to avoid gaps
	# (gaps can trigger ete3 renderer KeyError when columns are non-contiguous).
	existing_cols = set()
	for lf in subtree.iter_leaves():
		try:
			keys = list(getattr(lf.faces, "aligned").keys())
			for k in keys:
				# keys are numeric column indices
				existing_cols.add(int(k))
		except Exception:
			pass
	max_existing = max(existing_cols) if existing_cols else -1
	base_col = max_existing + 1

	# Add faces per leaf
	for leaf in subtree.iter_leaves():
		core = _normalize_core_gtdb_id(leaf.name)
		# Phylum strip: use taxonomy map (if available from results)
		tax = results.get(core, {}).get("taxonomy") if isinstance(results, dict) else None
		phylum = _extract_phylum(tax or "")
		ph_color = _phylum_to_color(phylum)
		strip = RectFace(width=40, height=12, fgcolor=ph_color, bgcolor=ph_color)
		# small white gap to separate rings
		strip.margin_right = 2
		leaf.add_face(strip, column=base_col, position="aligned")

		# Heatmap binary rings for genes
		md = meta_map.get(core, {}) if meta_map is not None else {}
		for i, g in enumerate(genes):
			present = False
			if g in md:
				v = md.get(g)
				if v is not None and str(v).strip().lower() in ("1", "true", "yes", "y"):
					present = True
				# some metadata may store as percent or score; consider non-zero numeric
				else:
					try:
						if float(str(v)) > 0:
							present = True
					except Exception:
						pass
			col = "#2C7BB6" if present else "#ffffff"
			hm = RectFace(width=12, height=12, fgcolor=col, bgcolor=col)
			hm.margin_left = 1
			hm.margin_right = 1
			leaf.add_face(hm, column=base_col + 1 + i, position="aligned")

		# Abundance bar (outermost)
		bar_col_val = None
		if meta_map is not None:
			md = meta_map.get(core, {})
			for k in ("relative_abundance", "abundance", "rel_abundance", "abund"):
				if md and k in md:
					try:
						bar_col_val = float(md[k])
					except Exception:
						bar_col_val = None
		if bar_col_val is not None:
			import math
			w = int(6 + 40 * (math.log10(bar_col_val + 1e-9) / max_log)) if max_log > 0 else 6
			# color abundance bar using MAGMA palette
			import math as _math
			logv = _math.log10(bar_col_val + 1e-9)
			norm = (logv / max_log) if max_log > 0 else 0.0
			ab_color = _sample_palette(MAGMA_PALETTE, norm, 0.0, 1.0)
			bar = RectFace(width=max(1, w), height=8, fgcolor=ab_color, bgcolor=ab_color)
			bar.margin_right = 2
			leaf.add_face(bar, column=base_col + 1 + len(genes), position="aligned")

	# Add bold labels only for highlight (focal) leaves
	for leaf in subtree.iter_leaves():
		core = _normalize_core_gtdb_id(leaf.name)
		if core in highlight_norm:
			lab = TextFace(str(leaf.name), fsize=10, fgcolor="#000000")
			lab.margin_left = 4
			lab.margin_right = 4
			leaf.add_face(lab, column=base_col + 2 + len(genes), position="aligned")

	ts = _make_tree_style(circular=circular)

	# Choose rendering arguments based on output format:
	# If SVG requested, render directly to a *_with_legend.svg filename so
	# only the legend-bearing SVG is produced (avoid generating multiple
	# sibling outputs).
	from pathlib import Path as _Path
	if str(output_path).lower().endswith(".svg"):
		_p = _Path(output_path)
		_stem = _p.stem
		if not _stem.endswith("_with_legend"):
			output_path = str(_p.with_name(_stem + "_with_legend.svg"))
		else:
			output_path = str(_p)

	_out = str(output_path).lower()
	bitmap_exts = (".png", ".jpg", ".jpeg", ".tiff", ".bmp")
	# For bitmap outputs use high DPI; for vector (svg/pdf) omit dpi so the
	# backend emits scaleless vector content.
	render_kwargs = {"w": width, "h": height, "tree_style": ts}
	if any(_out.endswith(x) for x in bitmap_exts):
		render_kwargs["dpi"] = 300

	subtree.render(output_path, **render_kwargs)

	# If SVG, add legend overlay
	if str(output_path).lower().endswith(".svg"):
		try:
			_postprocess_svg_add_legend(output_path, subtree, results)
		except Exception:
			pass

	try:
		leaf_count = len(list(subtree.iter_leaves()))
		print(f"[draw_gtdb_subtree_with_ani] leaves: {leaf_count}")
	except Exception:
		pass


__all__ = [
	"load_gtdb_results",
	"annotate_tree_with_gtdb",
	"draw_gtdb_tree_with_ani",
	"draw_gtdb_subtree_with_ani",
]


def _postprocess_svg_add_legend(svg_path: str | Path, tree, results: Dict[str, Dict[str, Any]]) -> None:
	"""Embed a small legend into an existing SVG file.

	Adds:
	- Phylum color swatches (top 8 phyla present)
	- ANI gradient bar (Viridis)
	- Bootstrap size samples (uses same mapping as _add_support_markers)
	"""
	import xml.etree.ElementTree as ET

	svg_path = str(svg_path)
	ET.register_namespace("", "http://www.w3.org/2000/svg")
	tree_xml = ET.parse(svg_path)
	root = tree_xml.getroot()

	# Determine SVG size: prefer viewBox if present (gives coordinate space),
	# otherwise fall back to explicit width/height attributes.
	vb = root.get("viewBox")
	w = root.get("width")
	h = root.get("height")
	svg_w = None
	svg_h = None
	# try viewBox first
	if vb:
		try:
			parts = [float(x) for x in vb.strip().split()]
			if len(parts) >= 4:
				svg_w = int(parts[2])
				svg_h = int(parts[3])
		except Exception:
			svg_w = None
	# fallback to width/height attributes
	if svg_w is None:
		try:
			if w:
				if isinstance(w, str) and w.endswith("mm"):
					# numeric coordinate space unknown; keep physical mm value for scaling
					svg_w = int(float(w.replace("mm", "")))
				else:
					svg_w = int(float(w.replace("px", "")))
			else:
				svg_w = 1200
		except Exception:
			svg_w = 1200
	if svg_h is None:
		try:
			if h:
				if isinstance(h, str) and h.endswith("mm"):
					svg_h = int(float(h.replace("mm", "")))
				else:
					svg_h = int(float(h.replace("px", "")))
			else:
				svg_h = 800
		except Exception:
			svg_h = 800

	padding = 40  # 增大右侧空白
	legend_w = 300  # 增大图例宽度
	legend_h = 140
	# 始终扩展SVG宽度，保证右侧空白充足
	desired_svg_w = svg_w + legend_w + padding * 2
	try:
		root.set("viewBox", f"0 0 {desired_svg_w} {svg_h}")
	except Exception:
		pass
	# if original width had physical units (mm), scale the physical width
	if isinstance(w, str) and w.endswith("mm"):
		try:
			orig_mm = float(w.replace("mm", ""))
			new_mm = orig_mm * (desired_svg_w / float(svg_w or 1))
			root.set("width", f"{new_mm:.3f}mm")
		except Exception:
			# fallback: set numeric width
			root.set("width", str(desired_svg_w))
	else:
		# set numeric width attribute to match coordinate space
		try:
			root.set("width", str(desired_svg_w))
		except Exception:
			pass
	x0 = desired_svg_w - legend_w - padding
	y0 = padding

	ns = {"svg": "http://www.w3.org/2000/svg"}

	def _add(elem):
		root.append(elem)

	# background box for legend (white semi-transparent)
	bg = ET.Element("{http://www.w3.org/2000/svg}rect", {
		"x": str(x0),
		"y": str(y0),
		"width": str(legend_w),
		"height": str(legend_h),
		"fill": "#ffffff",
		"fill-opacity": "0.92",
		"stroke": "#cccccc",
		"stroke-width": "1",
		"rx": "4",
		"ry": "4",
	})
	_add(bg)

	# Title
	title = ET.Element("{http://www.w3.org/2000/svg}text", {
		"x": str(x0 + 10),
		"y": str(y0 + 18),
		"font-size": "12",
		"font-family": "sans-serif",
		"fill": "#222222",
		"font-weight": "bold",
	})
	title.text = "Legend"
	_add(title)

	# Phylum swatches: collect phylum -> count from subtree leaves
	phylum_count: Dict[str, int] = {}
	for lf in tree.iter_leaves():
		key = _normalize_core_gtdb_id(lf.name)
		tax = results.get(key, {}).get("taxonomy") if isinstance(results, dict) else None
		ph = _extract_phylum(tax or "") or "unknown"
		phylum_count[ph] = phylum_count.get(ph, 0) + 1

	# take top N phyla
	top_phyla = sorted(phylum_count.items(), key=lambda x: -x[1])[:6]
	yy = y0 + 32
	for ph, cnt in top_phyla:
		col = _phylum_to_color(ph)
		sw = ET.Element("{http://www.w3.org/2000/svg}rect", {
			"x": str(x0 + 10),
			"y": str(yy - 10),
			"width": "12",
			"height": "12",
			"fill": col,
			"stroke": "#888888",
			"stroke-width": "0.3",
		})
		_add(sw)
		txt = ET.Element("{http://www.w3.org/2000/svg}text", {
			"x": str(x0 + 28),
			"y": str(yy),
			"font-size": "10",
			"font-family": "sans-serif",
			"fill": "#222222",
		})
		txt.text = f"{ph} ({cnt})"
		_add(txt)
		yy += 16

	# ANI gradient bar
	grad_id = "legend_ani_grad"
	defs = ET.Element("{http://www.w3.org/2000/svg}defs")
	lin = ET.Element("{http://www.w3.org/2000/svg}linearGradient", {"id": grad_id})
	lin.set("x1", "0%")
	lin.set("x2", "100%")
	# sample VIRIDIS_PALETTE into stops
	for i, col in enumerate(VIRIDIS_PALETTE):
		off = int(100.0 * i / max(1, len(VIRIDIS_PALETTE) - 1))
		stop = ET.Element("{http://www.w3.org/2000/svg}stop", {"offset": f"{off}%", "stop-color": col})
		lin.append(stop)
	defs.append(lin)
	_add(defs)

	# gradient rect and labels
	g_x = x0 + 10
	g_y = yy + 4
	g_w = 120
	grad_rect = ET.Element("{http://www.w3.org/2000/svg}rect", {
		"x": str(g_x),
		"y": str(g_y),
		"width": str(g_w),
		"height": "10",
		"fill": f"url(#{grad_id})",
		"stroke": "#888888",
		"stroke-width": "0.3",
	})
	_add(grad_rect)
	# labels 0% and 100%
	t0 = ET.Element("{http://www.w3.org/2000/svg}text", {"x": str(g_x), "y": str(g_y + 26), "font-size": "9", "font-family": "sans-serif", "fill": "#222222"})
	t0.text = "0%"
	_add(t0)
	t1 = ET.Element("{http://www.w3.org/2000/svg}text", {"x": str(g_x + g_w - 18), "y": str(g_y + 26), "font-size": "9", "font-family": "sans-serif", "fill": "#222222"})
	t1.text = "100%"
	_add(t1)

	# Bootstrap size legend (use same mapping: min_support 0.7 -> radius mapping 2-6)
	b_y = g_y + 36
	lbl = ET.Element("{http://www.w3.org/2000/svg}text", {"x": str(x0 + 10), "y": str(b_y + 10), "font-size": "10", "font-family": "sans-serif", "fill": "#222222"})
	lbl.text = "Bootstrap"
	_add(lbl)
	# sample supports
	sample_supports = [0.75, 0.85, 0.95]
	sx = x0 + 10
	for s in sample_supports:
		# reuse the mapping from _add_support_markers: radius = 2 + int(4 * frac)
		min_s = 0.7
		frac = (s - min_s) / max(1e-6, 1.0 - min_s)
		frac = max(0.0, min(1.0, frac))
		radius = 2 + int(4 * frac)
		circ = ET.Element("{http://www.w3.org/2000/svg}circle", {"cx": str(sx + radius), "cy": str(b_y + 30), "r": str(radius), "fill": "#777777", "stroke": "#555555", "stroke-width": "0.3", "opacity": "0.85"})
		_add(circ)
		labx = sx + radius * 2 + 6
		lab = ET.Element("{http://www.w3.org/2000/svg}text", {"x": str(labx), "y": str(b_y + 34), "font-size": "9", "font-family": "sans-serif", "fill": "#222222"})
		lab.text = f"{int(s*100)}%"
		_add(lab)
		sx = labx + 36

	# write back
	tree_xml.write(svg_path, encoding="utf-8", xml_declaration=True)
