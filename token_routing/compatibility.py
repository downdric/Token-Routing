from pathlib import Path


def resolve_annotation_path(path):
    path = Path(path).expanduser()
    if path.is_file():
        return path
    legacy = path.with_name(path.stem + "_psalm" + path.suffix)
    if legacy.is_file():
        return legacy
    raise FileNotFoundError(f"Annotation file not found: {path}")
