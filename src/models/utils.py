from src.models.dinov2 import SUPPORTED_DINOV2_MODELS, get_model as get_dinov2_model
from src.models.lora_dinov2 import SUPPORTED_LORA_MODELS, get_model as get_lora_model

# Keep optional model dependencies out of DINOv2-only runs.
SUPPORTED_DEIT3_MODELS = ["deit3_small_patch16_224", "deit3_base_patch16_224",
                          "deit3_large_patch16_224", "deit3_huge_patch14_224"]

ALL_SUPPORTED_MODELS = (SUPPORTED_DINOV2_MODELS + SUPPORTED_LORA_MODELS
                        + SUPPORTED_DEIT3_MODELS)


def get_model(**kwargs):
    model_name = kwargs["name"]

    if model_name not in ALL_SUPPORTED_MODELS:
        raise ValueError(
            f"Model {model_name} not supported. Supported models are: {ALL_SUPPORTED_MODELS}"
        )

    if model_name in SUPPORTED_LORA_MODELS:
        return get_lora_model(**kwargs)

    if model_name in SUPPORTED_DINOV2_MODELS:
        return get_dinov2_model(**kwargs)

    if model_name in SUPPORTED_DEIT3_MODELS:
        from src.models.deit3 import get_model as get_deit3_model
        return get_deit3_model(**kwargs)
