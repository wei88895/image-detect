# Copyright (c) OpenMMLab. All rights reserved.
import copy
import unittest

import numpy as np
import torch
from torch.testing import assert_close

from mmrotate.datasets.transforms import DualViewKeepShapeRotate
from mmrotate.structures.bbox import (RotatedBoxes,
                                      get_keep_shape_rotation_matrix,
                                      regularize_rboxes,
                                      rotate_rboxes_keep_shape)


class TestRotateEquivariance(unittest.TestCase):

    def test_box_rotation_matches_corner_projection(self):
        boxes = torch.tensor([
            [120., 90., 60., 24., 0.3],
            [200., 150., 48., 18., -0.7],
        ])
        img_shape = (256, 320)
        angle = 37.

        rotated = rotate_rboxes_keep_shape(boxes, img_shape, angle, 'le90')
        corners = RotatedBoxes.rbox2corner(boxes)
        matrix = get_keep_shape_rotation_matrix(
            img_shape, angle, dtype=boxes.dtype, device=boxes.device)
        corners_h = torch.cat([corners, torch.ones_like(corners[..., :1])],
                              dim=-1)
        rotated_corners = (corners_h @ matrix.T)[..., :2].contiguous().float()
        rotated_from_corners = RotatedBoxes.corner2rbox(rotated_corners)
        rotated_from_corners = regularize_rboxes(rotated_from_corners, 'le90')

        assert_close(rotated[:, :4], rotated_from_corners[:, :4], atol=1e-3,
                     rtol=1e-3)
        assert_close(
            torch.stack([torch.cos(2 * rotated[:, 4]),
                         torch.sin(2 * rotated[:, 4])], dim=-1),
            torch.stack([
                torch.cos(2 * rotated_from_corners[:, 4]),
                torch.sin(2 * rotated_from_corners[:, 4])
            ],
                        dim=-1),
            atol=1e-3,
            rtol=1e-3)

    def test_dual_view_keep_shape_rotate(self):
        results = dict(
            img=np.zeros((128, 160, 3), dtype=np.uint8),
            img_shape=(128, 160),
            gt_bboxes=RotatedBoxes(
                torch.tensor([[80., 64., 32., 16., 0.1]], dtype=torch.float32)),
            gt_bboxes_labels=np.array([0], dtype=np.int64),
        )

        transform = DualViewKeepShapeRotate(prob=1.0, angles=[30.0])
        transformed = transform(copy.deepcopy(results))

        expected = rotate_rboxes_keep_shape(results['gt_bboxes'],
                                            results['img_shape'], 30.0, 'le90')
        assert_close(transformed['gt_bboxes_phi'].tensor, expected, atol=1e-4,
                     rtol=1e-4)
        self.assertEqual(transformed['img_phi'].shape, results['img'].shape)
        self.assertEqual(float(transformed['rot_angle']), 30.0)


if __name__ == '__main__':
    unittest.main()
