from token_routing.mask_config import DEFAULT_MASK_CONFIG
import torch
import os
from tqdm import tqdm
from token_routing.model.builder import load_pretrained_model
from token_routing.mm_utils import (
    get_model_name_from_path,
)
from token_routing.eval.segmentation_evaluation.panoptic_evaluation import (
    PanopticSegmentationEvaluator,
    SemanticSegmentationEvaluator,
)
from transformers import StoppingCriteria
from torch.utils.data import DataLoader
from token_routing import conversation as conversation_lib
import math
from detectron2.data import MetadataCatalog, DatasetCatalog
from typing import Optional
from dataclasses import dataclass, field
from token_routing.train.train_datasets import (
    DataCollatorForCOCODatasetV2,
    COCO_panoptic_dataset,
)
import transformers


@dataclass
class DataArguments:
    data_path: str = field(
        default=None, metadata={"help": "Path to the training data."}
    )
    lazy_preprocess: bool = False
    is_multimodal: bool = False
    image_folder: Optional[str] = field(default="data/coco/val2017")
    model_path: Optional[str] = field(default="checkpoints/token-routing")
    mask_config: Optional[str] = field(default=DEFAULT_MASK_CONFIG)
    image_aspect_ratio: str = "square"
    image_grid_pinpoints: Optional[str] = field(default=None)
    json_path: str = "data/coco"
    model_map_name: str = "token_routing"
    version: str = "token_routing"
    output_dir: str = "./output/panoptic_segmentation"
    segmentation: bool = True
    eval_batch_size: int = 1
    dataloader_num_workers: int = 4
    seg_task: Optional[str] = field(default="panoptic")


class StoppingCriteriaSub(StoppingCriteria):

    def __init__(self, stops=[], encounters=1):
        super().__init__()
        self.stops = stops

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        last_token = input_ids[0][-1]
        for stop in self.stops:
            if stop == last_token:
                return True
        return False


def split_list(lst, n):
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


def evaluation():
    parser = transformers.HfArgumentParser(DataArguments)
    data_args = parser.parse_args_into_dataclasses()[0]
    if data_args.eval_batch_size != 1:
        raise ValueError("These per-image evaluators require --eval_batch_size 1")
    transformers.set_seed(42)
    model_path = os.path.expanduser(data_args.model_path)
    model_name = get_model_name_from_path(model_path)
    (tokenizer, model, image_processor, context_len) = load_pretrained_model(
        model_path,
        None,
        model_name,
        mask_config=data_args.mask_config,
        model_args=data_args,
    )
    data_args.image_processor = image_processor
    data_args.is_multimodal = True
    conversation_lib.default_conversation = conversation_lib.conv_templates[
        data_args.version
    ]
    eval_dataset = COCO_panoptic_dataset(
        json_path=data_args.json_path,
        tokenizer=tokenizer,
        data_args=data_args,
        is_train=False,
    )
    data_collator = DataCollatorForCOCODatasetV2(tokenizer=tokenizer)
    dataloader_params = {
        "batch_size": data_args.eval_batch_size,
        "num_workers": data_args.dataloader_num_workers,
    }
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=dataloader_params["batch_size"],
        collate_fn=data_collator,
        num_workers=dataloader_params["num_workers"],
    )

    def load_instruction_dataset():
        return eval_dataset

    DatasetCatalog.register("instruction_dataset", load_instruction_dataset)
    MetadataCatalog.get("instruction_dataset").set(
        panoptic_json=eval_dataset.panoptic_json_path,
        panoptic_root=eval_dataset.panoptic_gt_path,
    )
    evaluator = PanopticSegmentationEvaluator(
        "instruction_dataset",
        output_dir=data_args.output_dir,
        dataset_id_to_cont_id=eval_dataset.coco_id_to_cont_id,
        is_thing_list=eval_dataset.coco_is_thing,
    )
    sem_evaluator = SemanticSegmentationEvaluator(
        "instruction_dataset",
        output_dir=data_args.output_dir,
        dataset_id_to_cont_id=eval_dataset.coco_id_to_cont_id,
        class_name=eval_dataset.coco_class_name[:-1],
        ignore_label=255,
    )
    evaluator.reset()
    sem_evaluator.reset()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dtype=torch.float32, device=device).eval()
    with torch.no_grad():
        for idx, inputs in tqdm(enumerate(eval_dataloader), total=len(eval_dataloader)):
            inputs = {
                k: v.to(device) if torch.is_tensor(v) else v
                for (k, v) in inputs.items()
            }
            outputs = model.eval_seg(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                images=inputs["images"].float(),
                seg_info=inputs["seg_info"],
                class_name_embedding_indices=inputs["class_name_embedding_indices"],
                class_name_ids=inputs["class_name_ids"],
                cls_indices=inputs["cls_indices"],
                labels=inputs["labels"],
                is_thing_list=eval_dataset.coco_is_thing,
            )
            evaluator.process(inputs["seg_info"], outputs)
            sem_evaluator.process(inputs["seg_info"], outputs)
            (panoptic_mask, segments_info_pred) = outputs[0]["panoptic_seg"]
            panoptic_mask = panoptic_mask.cpu().numpy()
            inputs["seg_info"][0]["file_name"]
    results = evaluator.evaluate()
    sem_evaluator.evaluate()
    if results is None:
        results = {}
    return results


def intersectionAndUnionGPU(output, target, K, ignore_index=255):
    assert output.dim() in [1, 2, 3]
    assert output.shape == target.shape
    output = output.view(-1)
    target = target.view(-1)
    output[target == ignore_index] = ignore_index
    intersection = output[output == target]
    area_intersection = torch.histc(intersection, bins=K, min=0, max=K - 1)
    area_output = torch.histc(output, bins=K, min=0, max=K - 1)
    area_target = torch.histc(target, bins=K, min=0, max=K - 1)
    area_union = area_output + area_target - area_intersection
    return (area_intersection, area_union, area_target)


if __name__ == "__main__":
    evaluation()
