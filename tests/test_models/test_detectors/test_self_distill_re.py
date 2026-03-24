# Copyright (c) OpenMMLab. All rights reserved.
import copy
import time
from unittest import TestCase

import torch
from mmengine.logging import MessageHub
from mmengine.structures import InstanceData

from mmrotate.registry import MODELS
from mmrotate.testing import demo_mm_inputs
from mmrotate.utils import register_all_modules


class TestRotatedRetinaNetSelfDistillRE(TestCase):

    def setUp(self):
        register_all_modules()

    def _build_model_cfg(self):
        train_cfg = dict(
            assigner=dict(
                type='mmdet.MaxIoUAssigner',
                pos_iou_thr=0.5,
                neg_iou_thr=0.4,
                min_pos_iou=0,
                ignore_iof_thr=-1,
                iou_calculator=dict(type='RBboxOverlaps2D')),
            sampler=dict(type='mmdet.PseudoSampler'),
            allowed_border=-1,
            pos_weight=-1,
            debug=False)

        return dict(
            type='RotatedRetinaNetSelfDistillRE',
            data_preprocessor=dict(
                type='mmdet.DetDataPreprocessor',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                bgr_to_rgb=True,
                pad_size_divisor=32,
                boxtype2tensor=False),
            backbone=dict(
                type='mmdet.ResNet',
                depth=18,
                num_stages=4,
                out_indices=(0, 1, 2, 3),
                frozen_stages=1,
                norm_cfg=dict(type='BN', requires_grad=True),
                norm_eval=True,
                style='pytorch',
                init_cfg=None),
            neck=dict(
                type='mmdet.FPN',
                in_channels=[64, 128, 256, 512],
                out_channels=256,
                start_level=1,
                add_extra_convs='on_input',
                num_outs=5),
            bbox_head=dict(
                type='RotatedRetinaHead',
                num_classes=1,
                in_channels=256,
                stacked_convs=1,
                feat_channels=256,
                anchor_generator=dict(
                    type='FakeRotatedAnchorGenerator',
                    angle_version='le90',
                    octave_base_scale=4,
                    scales_per_octave=3,
                    ratios=[1.0, 0.5, 2.0],
                    strides=[8, 16, 32, 64, 128]),
                bbox_coder=dict(
                    type='DeltaXYWHTRBBoxCoder',
                    angle_version='le90',
                    norm_factor=None,
                    edge_swap=True,
                    proj_xy=True,
                    target_means=(.0, .0, .0, .0, .0),
                    target_stds=(1.0, 1.0, 1.0, 1.0, 1.0)),
                loss_cls=dict(
                    type='mmdet.FocalLoss',
                    use_sigmoid=True,
                    gamma=2.0,
                    alpha=0.25,
                    loss_weight=1.0),
                loss_bbox=dict(type='mmdet.L1Loss', loss_weight=1.0)),
            probe_neck=dict(
                type='C3ProbeNeck',
                in_channels=128,
                out_channels=256,
                num_outs=5),
            probe_head=dict(
                type='RotatedRetinaHead',
                num_classes=1,
                in_channels=256,
                stacked_convs=1,
                feat_channels=256,
                anchor_generator=dict(
                    type='FakeRotatedAnchorGenerator',
                    angle_version='le90',
                    octave_base_scale=4,
                    scales_per_octave=3,
                    ratios=[1.0, 0.5, 2.0],
                    strides=[8, 16, 32, 64, 128]),
                bbox_coder=dict(
                    type='DeltaXYWHTRBBoxCoder',
                    angle_version='le90',
                    norm_factor=None,
                    edge_swap=True,
                    proj_xy=True,
                    target_means=(.0, .0, .0, .0, .0),
                    target_stds=(1.0, 1.0, 1.0, 1.0, 1.0)),
                loss_cls=dict(
                    type='mmdet.FocalLoss',
                    use_sigmoid=True,
                    gamma=2.0,
                    alpha=0.25,
                    loss_weight=1.0),
                loss_bbox=dict(type='mmdet.L1Loss', loss_weight=1.0)),
            distill_cfg=dict(gamma_feat=0.1),
            ratio_cfg=dict(rho=0.1),
            re_consistency_cfg=dict(enabled=True, conf_thr=0.3, topM=10),
            train_cfg=train_cfg,
            test_cfg=dict(
                nms_pre=200,
                min_bbox_size=0,
                score_thr=0.05,
                nms=dict(type='nms_rotated', iou_threshold=0.1),
                max_per_img=200))

    @staticmethod
    def _sum_loss_value(value):
        if isinstance(value, list):
            return sum(value)
        return value

    def _demo_batch(self):
        packed_inputs = demo_mm_inputs(
            2, [[3, 128, 128], [3, 128, 128]], use_box_type=True)
        for inp, data_sample in zip(packed_inputs['inputs'],
                                    packed_inputs['data_samples']):
            data_sample.gt_instances.labels.zero_()
            data_sample.set_field(inp.clone(), 'img_phi', dtype=torch.Tensor)
            data_sample.set_field(
                copy.deepcopy(data_sample.gt_instances),
                'gt_instances_phi',
                dtype=InstanceData)
            data_sample.set_metainfo(dict(rot_angle=0.0))
        return packed_inputs

    def test_forward_loss(self):
        message_hub = MessageHub.get_instance(
            f'test_forward_loss-{time.time()}')
        message_hub.update_info('iter', 0)
        message_hub.update_info('epoch', 0)

        model = MODELS.build(self._build_model_cfg())
        model.init_weights()

        packed_inputs = self._demo_batch()
        data = model.data_preprocessor(packed_inputs, True)
        losses = model.forward(**data, mode='loss')
        self.assertIn('loss_teacher_cls', losses)
        self.assertIn('loss_probe_cls', losses)
        self.assertIn('loss_kd_cls', losses)
        self.assertIn('loss_re_cls', losses)

    def test_probe_backbone_detach_and_staging(self):
        message_hub = MessageHub.get_instance(
            f'test_probe_backbone_detach-{time.time()}')
        message_hub.update_info('iter', 0)
        message_hub.update_info('epoch', 0)

        model_cfg = self._build_model_cfg()
        model_cfg.update(probe_detach_backbone=True)
        model_cfg['distill_cfg'].update(start_epoch=3, warmup_epochs=2)
        model_cfg['re_consistency_cfg'].update(start_epoch=5, warmup_epochs=2)
        model = MODELS.build(model_cfg)
        model.init_weights()

        packed_inputs = self._demo_batch()
        data = model.data_preprocessor(packed_inputs, True)
        losses = model.forward(**data, mode='loss')
        self.assertEqual(float(losses['distill_scale']), 0.0)
        self.assertEqual(float(losses['re_scale']), 0.0)
        self.assertEqual(float(losses['ratio_weight']), 0.0)

        model.zero_grad(set_to_none=True)
        detached_total = (
            self._sum_loss_value(losses['loss_probe_cls']) +
            self._sum_loss_value(losses['loss_probe_bbox']) +
            self._sum_loss_value(losses['loss_kd_cls']) +
            self._sum_loss_value(losses['loss_kd_reg']) +
            self._sum_loss_value(losses['loss_re_cls']) +
            self._sum_loss_value(losses['loss_re_bbox']))
        detached_total.backward()
        self.assertIsNone(model.backbone.conv1.weight.grad)

        message_hub.update_info('epoch', 2)
        model.zero_grad(set_to_none=True)
        losses = model.forward(**data, mode='loss')
        self.assertAlmostEqual(float(losses['distill_scale']), 0.5, places=4)
        self.assertEqual(float(losses['re_scale']), 0.0)

        message_hub.update_info('epoch', 4)
        losses = model.forward(**data, mode='loss')
        self.assertAlmostEqual(float(losses['distill_scale']), 1.0, places=4)
        self.assertAlmostEqual(float(losses['re_scale']), 0.5, places=4)
