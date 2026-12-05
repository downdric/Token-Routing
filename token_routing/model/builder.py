from token_routing.mask_config import DEFAULT_MASK_CONFIG
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
)
import torch
from token_routing.mask_config import get_mask_config
from token_routing.model.language_model.token_routing import (
    TokenRoutingForSegmentation,
    TokenRoutingConfig,
)


def load_pretrained_model(
    model_path,
    model_base,
    model_name,
    model_args,
    mask_config=DEFAULT_MASK_CONFIG,
    load_8bit=False,
    load_4bit=False,
    device_map="auto",
    device="cuda",
):
    kwargs = {"device_map": "cpu"}
    if load_8bit:
        kwargs["load_in_8bit"] = True
    elif load_4bit:
        kwargs["load_in_4bit"] = True
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    else:
        kwargs["torch_dtype"] = torch.float16
    model_map = {"token_routing": TokenRoutingForSegmentation}
    model_map_name = model_args.model_map_name
    mask_cfg = get_mask_config(getattr(model_args, "mask_config", mask_config))
    mask_cfg.MODEL.MASK_FORMER.SEG_TASK = (
        model_args.seg_task if hasattr(model_args, "seg_task") else "instance"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    model = model_map[model_map_name].from_pretrained(
        model_path,
        config=TokenRoutingConfig.from_pretrained(model_path),
        mask_decoder_cfg=mask_cfg,
        **kwargs
    )
    vision_tower = model.get_vision_tower()
    vision_tower.to(device=device)
    image_processor = vision_tower.image_processor
    if hasattr(model.config, "max_sequence_length"):
        context_len = model.config.max_sequence_length
    else:
        context_len = 2048
    return (tokenizer, model, image_processor, context_len)
