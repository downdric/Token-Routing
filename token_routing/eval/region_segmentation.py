from token_routing.compatibility import resolve_annotation_path
from token_routing.mask_config import DEFAULT_MASK_CONFIG
import torch
import os
from enum import Enum
import json
from tqdm import tqdm
import numpy as np
from token_routing.model.builder import load_pretrained_model
from token_routing.mm_utils import (
    get_model_name_from_path,
)
import cv2
from torch.utils.data import DataLoader
from token_routing import conversation as conversation_lib
from token_routing.train.train_datasets import (
    COCO_interactive_dataset,
    DataCollatorForCOCODatasetV2,
)
from detectron2.data import MetadataCatalog, DatasetCatalog
from pycocotools import mask
from typing import Optional
from dataclasses import dataclass, field
import torch.distributed as dist
import transformers
import pickle
from pathlib import Path


class Summary(Enum):
    NONE = 0
    AVERAGE = 1
    SUM = 2
    COUNT = 3


class AverageMeter(object):

    def __init__(self, name, fmt=":f", summary_type=Summary.AVERAGE):
        self.name = name
        self.fmt = fmt
        self.summary_type = summary_type
        self.reset()

    def reset(self):
        self.val = None
        self.avg = None
        self.sum = None
        self.count = 0

    def update(self, val, n=1):
        val = np.array(val)
        if self.sum is None:
            self.sum = np.zeros_like(val, dtype=np.float64)
            self.count = 0
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def all_reduce(self):
        if not dist.is_initialized():
            return
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sum_tensor = torch.tensor(self.sum, device=device, dtype=torch.float64)
        count_tensor = torch.tensor([self.count], device=device, dtype=torch.float64)
        dist.all_reduce(sum_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(count_tensor, op=dist.ReduceOp.SUM)
        self.sum = sum_tensor.cpu().numpy()
        self.count = int(count_tensor.item())
        self.avg = self.sum / self.count

    def __str__(self):
        return f"{self.name}: {self.avg}"

    def summary(self):
        if self.summary_type == Summary.AVERAGE:
            return f"{self.name} {self.avg:.3f}"
        elif self.summary_type == Summary.SUM:
            return f"{self.name} {self.sum:.3f}"
        elif self.summary_type == Summary.COUNT:
            return f"{self.name} {self.count:.3f}"
        return ""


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
    json_path: str = "data/refer_seg/coco_interactive_val.json"
    model_map_name: str = "token_routing"
    version: str = "token_routing"
    output_dir: str = "./output/panoptic_segmentation"
    segmentation: bool = True
    eval_batch_size: int = 1
    dataloader_num_workers: int = 4
    seg_task: Optional[str] = field(default="region")
    region_mask_type: Optional[str] = field(default="box_visual_prompt_mask")


def parse_outputs(outputs, gt_mask):
    res_list = []
    for output in outputs:
        pred_mask = output["instances"].pred_masks
        pred_mask = pred_mask.cpu().numpy()
        scores = output["instances"].scores.transpose(1, 0).cpu().numpy()
        gt_mask = output["gt"].cpu().numpy().astype(np.uint8)
        try:
            pred_cls = output["instances"].pred_classes.cpu().numpy()
        except:
            pred_cls = None
        assert scores.shape[0] == gt_mask.shape[0]
        for i in range(gt_mask.shape[0]):
            res = {
                "pred": pred_mask,
                "gt": gt_mask[i],
                "scores": scores[i],
                "pred_cls": pred_cls,
            }
            res_list.append(res)
    return res_list


def compute_metric(
    intersection_meter, union_meter, acc_iou_meter, results_list, num_classes=2
):
    pred_list = []
    gt_list = []
    results_list = list(results_list)
    for results in results_list:
        gt = results["gt"]
        preds = results["pred"]
        scores = results["scores"]
        preds = preds.astype(np.uint8)
        topk = 1
        (topk_scores, idx) = torch.topk(torch.tensor(scores), topk)
        idx = idx.cpu().numpy()
        topk_preds = preds[idx, :]
        max_acc_iou = -1
        max_iou = np.zeros(num_classes)
        max_intersection = np.zeros(num_classes)
        max_union = np.zeros(num_classes)
        max_i = 0
        for i, pred_ in enumerate(topk_preds):
            (intersection, union, _) = intersectionAndUnionGPU(
                torch.tensor(pred_).int().cuda().contiguous().clone(),
                torch.tensor(gt).int().cuda().contiguous(),
                num_classes,
                ignore_index=255,
            )
            intersection = intersection.cpu().numpy()
            union = union.cpu().numpy()
            acc_iou = intersection / (union + 1e-10)
            acc_iou[union == 0] = 1.0
            if acc_iou.mean() > max_acc_iou:
                max_acc_iou = acc_iou.mean()
                max_iou = acc_iou
                max_intersection = intersection
                max_union = union
                max_i = i
        intersection_meter.update(max_intersection)
        union_meter.update(max_union)
        acc_iou_meter.update(max_iou, n=1)
        pred_list.append(topk_preds[max_i])
        gt_list.append(gt)
    return (pred_list, gt_list)


def evaluation():
    parser = transformers.HfArgumentParser(DataArguments)
    data_args = parser.parse_args_into_dataclasses()[0]
    data_args.json_path = str(resolve_annotation_path(data_args.json_path))
    if data_args.eval_batch_size != 1:
        raise ValueError("These per-image evaluators require --eval_batch_size 1")
    transformers.set_seed(42)
    model_path = os.path.expanduser(data_args.model_path)
    model_name = get_model_name_from_path(model_path)
    save_suffix = os.path.basename(data_args.json_path).split(".")[0]
    if data_args.region_mask_type is not None:
        save_suffix += "_" + data_args.region_mask_type.split("_")[0]
    (tokenizer, model, image_processor, context_len) = load_pretrained_model(
        model_path,
        None,
        model_name,
        model_args=data_args,
        mask_config=data_args.mask_config,
        device="cuda",
    )
    data_args.image_processor = image_processor
    data_args.is_multimodal = True
    conversation_lib.default_conversation = conversation_lib.conv_templates[
        data_args.version
    ]
    eval_dataset = COCO_interactive_dataset(
        json_path=data_args.json_path, tokenizer=tokenizer, data_args=data_args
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

    def load_ref_dataset():
        return COCO_interactive_dataset(
            json_path=data_args.json_path, tokenizer=tokenizer, data_args=data_args
        )

    DatasetCatalog.register("refcoco_dataset", load_ref_dataset)
    MetadataCatalog.get("refcoco_dataset").set(stuff_classes=["object"])
    gt_json_path = data_args.json_path
    with open(gt_json_path) as f:
        gt_data = json.load(f)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device=device, dtype=torch.float).eval()
    save_list = []
    intersection_meter = AverageMeter("Intersec", ":6.3f", Summary.SUM)
    union_meter = AverageMeter("Union", ":6.3f", Summary.SUM)
    acc_iou_meter = AverageMeter("gIoU", ":6.3f", Summary.SUM)
    with torch.no_grad():
        for idx, inputs in tqdm(enumerate(eval_dataloader), total=len(eval_dataloader)):
            gt = gt_data[idx]["anns"]
            (h, w) = (
                gt_data[idx]["image_info"]["height"],
                gt_data[idx]["image_info"]["width"],
            )
            masks = []
            for annotation in gt:
                if isinstance(annotation["segmentation"], list):
                    segm = np.zeros((h, w), dtype=np.uint8)
                    for poly in annotation["segmentation"]:
                        poly = np.array(poly, dtype=np.int32).reshape(-1, 2)
                        cv2.fillPoly(segm, [poly], 1)
                    masks.append(segm.astype(np.bool_))
                else:
                    if isinstance(annotation["segmentation"]["counts"], list):
                        rle = mask.frPyObjects(
                            annotation["segmentation"],
                            *annotation["segmentation"]["size"],
                        )
                        segm = mask.decode(rle)
                    else:
                        segm = mask.decode(annotation["segmentation"])
                    masks.append(segm.astype(np.bool_))
            gt_mask = [mask_.astype(np.uint8) for mask_ in masks]
            gt_mask = np.stack(gt_mask, axis=0)
            inputs = {
                k: v.to(device) if torch.is_tensor(v) else v
                for (k, v) in inputs.items()
            }
            outputs = model.eval_seg(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                images=inputs["images"].float(),
                seg_info=inputs["seg_info"],
                labels=inputs["labels"],
            )
            cur_res = parse_outputs(outputs, gt_mask)
            (pred, gt_mask) = compute_metric(
                intersection_meter, union_meter, acc_iou_meter, cur_res
            )
            (H, W) = pred[0].shape
            save_info = {
                "pred": [mask.encode(np.asfortranarray(pred_)) for pred_ in pred],
                "gt": [
                    mask.encode(np.asfortranarray(gt_mask_)) for gt_mask_ in gt_mask
                ],
                "name": inputs["seg_info"][0]["file_name"],
            }
            save_list.append(save_info)
    iou_class = intersection_meter.sum / (union_meter.sum + 1e-10)
    miou = iou_class.mean()
    ciou = iou_class[1]
    giou = acc_iou_meter.avg[1]
    msg = "benchmark: {}: giou: {:.4f}, ciou: {:.4f}".format(save_suffix, giou, ciou)
    miou = iou_class.mean()
    msg += f"mIoU (mean over classes): {miou:.4f}\n"
    for i, iou in enumerate(iou_class):
        msg += f"  Class {i}: IoU = {iou:.4f}\n"
    if acc_iou_meter.avg is not None:
        for i, giou in enumerate(acc_iou_meter.avg):
            msg += f"  Class {i}: avg per-image IoU = {giou:.4f}\n"
    save_path = os.path.join(data_args.model_path, "pred_pkl")
    Path(save_path).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(save_path, f"pred_{save_suffix}.pkl"), "wb") as f:
        pickle.dump(save_list, f)
    with open(os.path.join(save_path, f"pred_{save_suffix}.txt"), "w") as f:
        f.write(msg)


if __name__ == "__main__":
    evaluation()
