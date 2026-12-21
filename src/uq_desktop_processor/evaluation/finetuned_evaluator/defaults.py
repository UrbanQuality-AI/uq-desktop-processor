"""
Default checkpoint paths and inference settings for fine-tuned ViT scoring.
"""

from collections.abc import Sequence

# Fixed output-head order used during training (PlacePulse.cat_to_idx).
# Always initialize the model with these 6 heads; use category_order only to
# filter / reorder results in the returned JSON.
MODEL_CATEGORY_ORDER: Sequence[str] = (
    "safer",
    "wealthier",
    "more beautiful",
    "livelier",
    "less depressing",
    "less boring",
)

DEFAULT_CATEGORY_ORDER: Sequence[str] = MODEL_CATEGORY_ORDER

DEFAULT_MODEL_NAME: str = "vit_base_patch14_reg4_dinov2.lvd142m"
DEFAULT_IMAGE_SIZE: int = 294
