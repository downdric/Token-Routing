from pathlib import Path
from fvcore.common.config import CfgNode
from .config import Config

DEFAULT_MASK_CONFIG = str(
    Path(__file__).resolve().parent / "maskformer2_swin_base_384_bs16_50ep.yaml"
)


def get_mask_config(config=None):
    path = Path(config or DEFAULT_MASK_CONFIG).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Mask configuration not found: {path}")
    return Config(CfgNode.load_yaml_with_base(str(path), allow_unsafe=False))


__all__ = ["DEFAULT_MASK_CONFIG", "get_mask_config", "Config"]
