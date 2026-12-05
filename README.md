# Token Routing

Code for our **AAAI 2026** paper, **[Efficient Segmentation with Multimodal Large Language Model via Token Routing](https://ojs.aaai.org/index.php/AAAI/article/view/38032)**.

Token Routing reduces the computation of multimodal segmentation through mask-token routing and proxy-guided image-token routing.

Our model is trained based on the original [PSALM training code](https://github.com/zamling/PSALM).

## Training

Set the dataset path and the Phi-1.5, vision/decoder, and projector checkpoint paths at the top of `scripts/train.sh`.

Example layout using the default paths:

```text
data/
├── coco/
│   ├── train2017/
│   ├── panoptic_train2017/
│   ├── panoptic_semseg_train2017/
│   └── annotations/panoptic_train2017.json
├── refer_seg/
│   ├── coco_interactive_train.json
│   ├── refcoco/refcoco_train.json
│   ├── refcoco+/refcoco+_train.json
│   ├── refcocog/refcocog_train.json
│   └── images/mscoco/train2014/
└── llava1_5/LLaVA-Instruct-150K/
    ├── llava_v1_5_mix665k_onlyMM_filtered.json
    └── ...
```

Launch training with 8 GPUs by default:

```bash
bash scripts/train.sh
```
