# Copyright (c) OpenMMLab. All rights reserved.
from typing import Optional, Sequence

import mmcv
import numpy as np
import torch
from mmcv.transforms import BaseTransform, to_tensor
from mmcv.transforms.utils import cache_randomness
from mmdet.datasets.transforms import PackDetInputs
from mmdet.structures.bbox import BaseBoxes
from mmengine.structures import InstanceData

from mmrotate.registry import TRANSFORMS
from mmrotate.structures.bbox import (filter_rboxes_inside,
                                      get_keep_shape_rotation_matrix,
                                      rotate_rboxes_keep_shape)


@TRANSFORMS.register_module()
class DualViewKeepShapeRotate(BaseTransform):
    """Generate a keep-shape rotated auxiliary view for RE consistency.

    The original image / boxes are kept intact. The transform appends a second
    view in ``img_phi`` and the corresponding rotated annotations in
    ``gt_bboxes_phi`` / ``gt_bboxes_labels_phi``.
    """

    def __init__(self,
                 prob: float = 1.0,
                 angle_range: float = 180.,
                 angles: Optional[Sequence[float]] = None,
                 angle_version: str = 'le90',
                 img_border_value=0,
                 interpolation: str = 'bilinear',
                 min_bbox_size: float = 1.) -> None:
        self.prob = prob
        self.angle_range = angle_range
        self.angles = angles
        self.angle_version = angle_version
        self.interpolation = interpolation
        self.min_bbox_size = min_bbox_size
        if isinstance(img_border_value, (float, int)):
            img_border_value = tuple([float(img_border_value)] * 3)
        self.img_border_value = img_border_value

    @cache_randomness
    def _is_rotate(self) -> bool:
        return np.random.rand() < self.prob

    @cache_randomness
    def _sample_angle(self) -> float:
        if self.angles is not None:
            return float(np.random.choice(self.angles))
        return float(self.angle_range * (2 * np.random.rand() - 1))

    def transform(self, results: dict) -> dict:
        angle = self._sample_angle() if self._is_rotate() else 0.0
        img = results['img']
        img_shape = results['img_shape']

        img_phi = mmcv.imrotate(
            img,
            angle,
            border_value=self.img_border_value,
            interpolation=self.interpolation,
            auto_bound=False)
        results['img_phi'] = img_phi
        results['img_shape_phi'] = img_phi.shape[:2]
        results['rot_angle'] = angle
        results['homography_matrix_phi'] = get_keep_shape_rotation_matrix(
            img_shape, angle).cpu().numpy()

        if 'gt_bboxes' in results:
            boxes_phi = rotate_rboxes_keep_shape(results['gt_bboxes'], img_shape,
                                                 angle, self.angle_version)
            boxes_phi, keep = filter_rboxes_inside(boxes_phi, img_shape[:2],
                                                   self.min_bbox_size)
            box_type = results['gt_bboxes'].__class__
            results['gt_bboxes_phi'] = box_type(boxes_phi, clone=False)

            if 'gt_bboxes_labels' in results:
                results['gt_bboxes_labels_phi'] = results['gt_bboxes_labels'][
                    keep.cpu().numpy()]
            if 'gt_ignore_flags' in results:
                results['gt_ignore_flags_phi'] = results['gt_ignore_flags'][
                    keep.cpu().numpy()]

        return results

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(prob={self.prob}, '
                f'angle_range={self.angle_range}, angles={self.angles}, '
                f'angle_version={self.angle_version}, '
                f'interpolation={self.interpolation}, '
                f'min_bbox_size={self.min_bbox_size})')


@TRANSFORMS.register_module()
class PackDualViewDetInputs(PackDetInputs):
    """Pack the original image plus the rotated auxiliary view."""

    def __init__(self,
                 meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                            'scale_factor', 'flip', 'flip_direction'),
                 dual_meta_keys=('rot_angle', 'img_shape_phi',
                                 'homography_matrix_phi')) -> None:
        super().__init__(meta_keys=meta_keys)
        self.dual_meta_keys = dual_meta_keys

    def _pack_img(self, img: np.ndarray) -> torch.Tensor:
        if len(img.shape) < 3:
            img = np.expand_dims(img, -1)
        if not img.flags.c_contiguous:
            img = np.ascontiguousarray(img.transpose(2, 0, 1))
            return to_tensor(img)
        return to_tensor(img).permute(2, 0, 1).contiguous()

    def _pack_instances(self,
                        results: dict,
                        suffix: str = '') -> tuple[InstanceData, InstanceData]:
        instance_data = InstanceData()
        ignore_instance_data = InstanceData()
        ignore_key = f'gt_ignore_flags{suffix}'
        if ignore_key in results:
            valid_idx = np.where(results[ignore_key] == 0)[0]
            ignore_idx = np.where(results[ignore_key] == 1)[0]
        else:
            valid_idx = ignore_idx = None

        for key, mapped_key in self.mapping_table.items():
            packed_key = f'{key}{suffix}'
            if packed_key not in results:
                continue
            value = results[packed_key]
            if key == 'gt_masks' or isinstance(value, BaseBoxes):
                if valid_idx is None:
                    instance_data[mapped_key] = value
                else:
                    instance_data[mapped_key] = value[valid_idx]
                    ignore_instance_data[mapped_key] = value[ignore_idx]
            else:
                if valid_idx is None:
                    instance_data[mapped_key] = to_tensor(value)
                else:
                    instance_data[mapped_key] = to_tensor(value[valid_idx])
                    ignore_instance_data[mapped_key] = to_tensor(
                        value[ignore_idx])
        return instance_data, ignore_instance_data

    def transform(self, results: dict) -> dict:
        packed_results = super().transform(results)
        data_sample = packed_results['data_samples']

        if 'img_phi' in results:
            data_sample.set_field(
                self._pack_img(results['img_phi']),
                'img_phi',
                dtype=torch.Tensor)

        if 'gt_bboxes_phi' in results:
            instances_phi, ignored_instances_phi = self._pack_instances(
                results, suffix='_phi')
            data_sample.set_field(
                instances_phi, 'gt_instances_phi', dtype=InstanceData)
            data_sample.set_field(
                ignored_instances_phi,
                'ignored_instances_phi',
                dtype=InstanceData)

        dual_meta = {
            key: results[key]
            for key in self.dual_meta_keys if key in results
        }
        if dual_meta:
            data_sample.set_metainfo(dual_meta)

        return packed_results

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(meta_keys={self.meta_keys}, '
                f'dual_meta_keys={self.dual_meta_keys})')
