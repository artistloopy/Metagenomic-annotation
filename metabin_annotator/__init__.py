# metagenome-bin-annotator/src/metabin_annotator/__init__.py

__version__ = "0.1.0"

# Public API re-exports. These imports are kept lightweight so that
# modules which only need plotting or basic I/O do not require optional
# heavy dependencies such as SQLAlchemy.
from .annotate import annotate_binsets
from .io import read_binsets, write_annotations
from .parsers import parse_binset_file, parse_annotation_file, validate_data

try:  # pragma: no cover - optional dependency
    from .database import DatabaseManager  # type: ignore
except Exception:  # pragma: no cover
    DatabaseManager = None  # type: ignore[assignment]

from .classifiers import Classifier, load_classifier
from .utils import load_config, save_results, validate_binset, format_annotation

__all__ = [
    "annotate_binsets",
    "read_binsets",
    "write_annotations",
    "parse_binset_file",
    "parse_annotation_file",
    "validate_data",
    "Classifier",
    "load_classifier",
    "load_config",
    "save_results",
    "validate_binset",
    "format_annotation",
]

if DatabaseManager is not None:
    __all__.append("DatabaseManager")