import random
import time

from mmengine import DefaultScope
from mmengine.registry import TRANSFORMS as MMENGINE_TRANSFORMS
from mmdet.structures.bbox import get_box_tensor

from mmrotate.datasets import HRSCDataset
from mmrotate.datasets.transforms import ConvertBoxType


def main() -> None:
    current_scope = DefaultScope.get_current_instance()
    if current_scope is None or current_scope.scope_name != 'mmengine':
        DefaultScope.get_instance(f'mmengine-{time.time()}', scope_name='mmengine')

    if 'ConvertBoxType' not in MMENGINE_TRANSFORMS:
        MMENGINE_TRANSFORMS.register_module(module=ConvertBoxType, force=True)

    data_root = r"C:\Users\26021\mmrotate\data\hrsc2016"
    ann_file = "ImageSets/train.txt"
    data_prefix = dict(sub_data_root="FullDataSet/")
    pipeline = [
        dict(type='mmdet.LoadImageFromFile'),
        dict(type='mmdet.LoadAnnotations', with_bbox=True, box_type='qbox'),
        dict(type='ConvertBoxType', box_type_mapping=dict(gt_bboxes='rbox')),
    ]

    dataset = HRSCDataset(
        data_root=data_root,
        ann_file=ann_file,
        data_prefix=data_prefix,
        pipeline=pipeline)

    if len(dataset) == 0:
        raise RuntimeError("Dataset is empty; check ann_file and paths.")

    idx = random.randint(0, len(dataset) - 1)
    data = dataset[idx]

    img_path = data.get('img_path')
    bboxes = data.get('gt_bboxes')
    labels = data.get('gt_bboxes_labels')
    bboxes_tensor = get_box_tensor(bboxes) if bboxes is not None else None

    bbox_count = 0 if bboxes_tensor is None else bboxes_tensor.size(0)
    if bbox_count > 0:
        angles = bboxes_tensor[:, 4]
        angle_min = angles.min().item()
        angle_max = angles.max().item()
    else:
        angle_min = 0.0
        angle_max = 0.0

    classes = dataset.metainfo.get('classes', ())
    label_names = []
    if labels is not None:
        if hasattr(labels, 'numel'):
            has_labels = labels.numel() > 0
            label_list = labels.detach().cpu().tolist() if has_labels else []
        else:
            label_list = labels.tolist() if hasattr(labels, 'tolist') else list(labels)
            has_labels = len(label_list) > 0
        if has_labels:
            label_names = sorted(set(classes[i] for i in label_list))

    print(f"index: {idx}")
    print(f"img_path: {img_path}")
    print(f"bbox_count: {bbox_count}")
    print(f"angle_range: [{angle_min:.6f}, {angle_max:.6f}]")
    print(f"labels: {label_names}")


if __name__ == "__main__":
    main()
