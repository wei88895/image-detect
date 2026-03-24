# Copyright (c) OpenMMLab. All rights reserved.
import copy
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models.utils import unpack_gt_instances
from mmdet.structures import OptSampleList, SampleList
from mmdet.structures.bbox import get_box_tensor
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
from mmengine.logging import MessageHub
from mmengine.structures import InstanceData
from torch import Tensor

from mmrotate.models.losses.self_distill_losses import (
    angle_distill_loss, feature_l2_distill_loss, sigmoid_kl_distill_loss,
    weighted_smooth_l1_distill_loss)
from mmrotate.registry import MODELS
from mmrotate.structures.bbox import (RotatedBoxes, filter_rboxes_inside,
                                      rotate_rboxes_keep_shape)
from .rotated_single_stage_detector import RotatedSingleStageDetector


@MODELS.register_module()
class RotatedRetinaNetSelfDistillRE(RotatedSingleStageDetector):
    """Rotated RetinaNet with C3 probe self-distillation and RE consistency."""

    def __init__(self,
                 backbone: ConfigType,
                 neck: OptConfigType,
                 bbox_head: OptConfigType,
                 probe_enabled: bool = True,
                 probe_detach_backbone: bool = False,
                 c3_index: int = 1,
                 probe_neck: OptConfigType = None,
                 probe_head: OptConfigType = None,
                 probe_sup_weight: float = 1.0,
                 distill_cfg: Optional[dict] = None,
                 ratio_cfg: Optional[dict] = None,
                 re_consistency_cfg: Optional[dict] = None,
                 early_exit_cfg: Optional[dict] = None,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None) -> None:
        teacher_head_cfg = copy.deepcopy(bbox_head)
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=teacher_head_cfg,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg)

        self.probe_enabled = probe_enabled
        self.probe_detach_backbone = probe_detach_backbone
        self.c3_index = c3_index
        self.probe_sup_weight = probe_sup_weight
        self.distill_cfg = self._merge_cfg(
            dict(
                temperature=2.0,
                gamma_cls=1.0,
                gamma_reg=1.0,
                gamma_angle=1.0,
                gamma_feat=0.0,
                reg_conf_thr=0.05,
                beta=1.0,
                feat_level=0,
                start_epoch=1,
                warmup_epochs=1), distill_cfg)
        self.ratio_cfg = self._merge_cfg(
            dict(ema_m=0.1, tau=1.0, margin=0.0, rho=0.0, eps=1e-6),
            ratio_cfg)
        self.re_consistency_cfg = self._merge_cfg(
            dict(
                enabled=True,
                conf_thr=0.4,
                topM=50,
                kappa=1.0,
                eta=1.0,
                use_sym=False,
                min_bbox_size=1.0,
                start_epoch=1,
                warmup_epochs=1), re_consistency_cfg)
        self.early_exit_cfg = self._merge_cfg(dict(enabled=False),
                                              early_exit_cfg)
        self.angle_version = getattr(self.bbox_head, 'angle_version', 'le90')

        if self.probe_enabled:
            probe_neck_cfg = copy.deepcopy(probe_neck)
            probe_head_cfg = copy.deepcopy(probe_head or bbox_head)
            probe_head_cfg.update(train_cfg=train_cfg)
            probe_head_cfg.update(test_cfg=test_cfg)
            self.probe_neck = MODELS.build(probe_neck_cfg)
            self.probe_head = MODELS.build(probe_head_cfg)

            teacher_channels = getattr(self.bbox_head, 'in_channels', 256)
            probe_channels = getattr(self.probe_neck, 'out_channels',
                                     teacher_channels)
            self.feat_align = (nn.Identity() if probe_channels ==
                               teacher_channels else nn.Conv2d(
                                   probe_channels, teacher_channels, 1))

        self.register_buffer('ratio_mu', torch.tensor(0.0), persistent=True)
        self.register_buffer('ratio_var', torch.tensor(1.0), persistent=True)

    @staticmethod
    def _merge_cfg(default_cfg: dict, custom_cfg: Optional[dict]) -> dict:
        merged = copy.deepcopy(default_cfg)
        if custom_cfg is not None:
            merged.update(custom_cfg)
        return merged

    @staticmethod
    def _zero_loss(reference: Tensor) -> Tensor:
        return reference.new_zeros(())

    @staticmethod
    def _prefix_losses(losses: Dict[str, Union[Tensor, List[Tensor]]],
                       prefix: str) -> Dict[str, Union[Tensor, List[Tensor]]]:
        prefixed = {}
        for key, value in losses.items():
            if key.startswith('loss_'):
                new_key = f'loss_{prefix}_{key[5:]}'
            else:
                new_key = f'{prefix}_{key}'
            prefixed[new_key] = value
        return prefixed

    @staticmethod
    def _scale_losses(losses: Dict[str, Union[Tensor, List[Tensor]]],
                      scale: float) -> Dict[str, Union[Tensor, List[Tensor]]]:
        if scale == 1.0:
            return losses
        scaled = {}
        for key, value in losses.items():
            if isinstance(value, list):
                scaled[key] = [item * scale for item in value]
            else:
                scaled[key] = value * scale
        return scaled

    def _sum_loss_dict(self, losses: Dict[str, Union[Tensor,
                                                     List[Tensor]]]) -> Tensor:
        total = None
        for key, value in losses.items():
            if 'loss' not in key:
                continue
            current = sum(value) if isinstance(value, list) else value
            total = current if total is None else total + current
        if total is None:
            total = next(self.parameters()).new_zeros(())
        return total

    def _extract_backbone_and_teacher(self, batch_inputs: Tensor):
        backbone_feats = self.backbone(batch_inputs)
        teacher_feats = self.neck(backbone_feats) if self.with_neck \
            else backbone_feats
        return backbone_feats, teacher_feats

    def _extract_probe_feats(self, backbone_feats: Tuple[Tensor, ...]):
        probe_source = backbone_feats[self.c3_index]
        if self.probe_detach_backbone:
            probe_source = probe_source.detach()
        return self.probe_neck(probe_source)

    @staticmethod
    def _message_hub_epoch() -> int:
        try:
            message_hub = MessageHub.get_current_instance()
            epoch = message_hub.get_info('epoch')
        except Exception:
            epoch = 0
        if epoch is None:
            epoch = 0
        return int(epoch) + 1

    def _epoch_scale(self, stage_cfg: dict) -> Tensor:
        current_epoch = self._message_hub_epoch()
        start_epoch = max(int(stage_cfg.get('start_epoch', 1)), 1)
        warmup_epochs = max(int(stage_cfg.get('warmup_epochs', 1)), 1)
        if current_epoch < start_epoch:
            return self.ratio_mu.new_zeros(())
        if warmup_epochs == 1:
            scale = self.ratio_mu.new_ones(())
        else:
            progress = (current_epoch - start_epoch + 1) / warmup_epochs
            progress = min(max(progress, 0.0), 1.0)
            scale = self.ratio_mu.new_tensor(progress)

        # Allow distillation stages to end explicitly for late-stage ablations.
        end_epoch = stage_cfg.get('end_epoch', None)
        if end_epoch is None:
            return scale

        end_epoch = int(end_epoch)
        if current_epoch <= end_epoch:
            return scale

        cooldown_epochs = max(int(stage_cfg.get('cooldown_epochs', 1)), 1)
        if cooldown_epochs == 1:
            return self.ratio_mu.new_zeros(())

        cooldown_progress = (current_epoch - end_epoch) / cooldown_epochs
        cooldown_progress = min(max(cooldown_progress, 0.0), 1.0)
        return scale * (1.0 - cooldown_progress)

    def _head_loss_by_feat(self, head, outs, batch_gt_instances,
                           batch_img_metas, batch_gt_instances_ignore=None):
        return head.loss_by_feat(*outs, batch_gt_instances, batch_img_metas,
                                 batch_gt_instances_ignore)

    def _head_predict_by_feat(self, head, outs, batch_img_metas):
        return head.predict_by_feat(
            *outs,
            batch_img_metas=batch_img_metas,
            rescale=False,
            with_nms=True)

    def _prepare_auxiliary_inputs(self, batch_inputs: Tensor,
                                  batch_data_samples: SampleList) -> Tensor:
        target_h, target_w = batch_inputs.shape[-2:]
        processed = []
        for data_sample in batch_data_samples:
            img = data_sample.img_phi.float()
            if self.data_preprocessor._channel_conversion and img.size(0) == 3:
                img = img[[2, 1, 0], ...]
            if self.data_preprocessor._enable_normalize:
                img = (img - self.data_preprocessor.mean) / \
                    self.data_preprocessor.std
            pad_h = target_h - img.shape[-2]
            pad_w = target_w - img.shape[-1]
            if pad_h > 0 or pad_w > 0:
                img = F.pad(img, (0, pad_w, 0, pad_h),
                            value=self.data_preprocessor.pad_value)
            processed.append(img)
        return torch.stack(processed, dim=0)

    def _compute_kd_losses(self,
                           teacher_outs,
                           probe_outs,
                           probe_feats: Tuple[Tensor, ...],
                           teacher_feats: Tuple[Tensor, ...],
                           batch_img_metas: List[dict],
                           batch_inputs: Tensor) -> Dict[str, Tensor]:
        cls_scores_t, bbox_preds_t = teacher_outs[:2]
        cls_scores_s, bbox_preds_s = probe_outs[:2]
        temperature = self.distill_cfg['temperature']
        reg_conf_thr = self.distill_cfg['reg_conf_thr']
        beta = self.distill_cfg['beta']

        cls_losses = []
        reg_losses = []
        angle_losses = []
        feat_losses = []

        featmap_sizes = [feat.shape[-2:] for feat in cls_scores_s]
        mlvl_anchors = self.probe_head.prior_generator.grid_priors(
            featmap_sizes,
            dtype=bbox_preds_s[0].dtype,
            device=bbox_preds_s[0].device)

        for level_idx, (t_cls, s_cls) in enumerate(zip(cls_scores_t,
                                                       cls_scores_s)):
            t_cls = t_cls.detach().permute(0, 2, 3, 1).reshape(
                t_cls.size(0), -1, self.bbox_head.cls_out_channels)
            s_cls = s_cls.permute(0, 2, 3, 1).reshape(
                s_cls.size(0), -1, self.probe_head.cls_out_channels)
            teacher_prob = torch.sigmoid(t_cls / temperature)
            cls_weight = teacher_prob.max(dim=-1).values.detach().reshape(-1)
            cls_losses.append(
                sigmoid_kl_distill_loss(
                    s_cls.reshape(-1, s_cls.size(-1)),
                    t_cls.reshape(-1, t_cls.size(-1)),
                    temperature=temperature,
                    weight=cls_weight))

            priors = get_box_tensor(mlvl_anchors[level_idx]).reshape(-1, 5)
            t_bbox = bbox_preds_t[level_idx].detach().permute(0, 2, 3, 1)
            s_bbox = bbox_preds_s[level_idx].permute(0, 2, 3, 1)
            t_bbox = t_bbox.reshape(t_bbox.size(0), -1,
                                    self.bbox_head.bbox_coder.encode_size)
            s_bbox = s_bbox.reshape(s_bbox.size(0), -1,
                                    self.probe_head.bbox_coder.encode_size)

            for img_id in range(t_bbox.size(0)):
                anchor_weight = teacher_prob[img_id].max(dim=-1).values.detach()
                reg_mask = anchor_weight > reg_conf_thr
                if not reg_mask.any():
                    continue
                max_shape = batch_img_metas[img_id]['img_shape']
                teacher_boxes = get_box_tensor(
                    self.bbox_head.bbox_coder.decode(
                        priors, t_bbox[img_id], max_shape=max_shape))
                student_boxes = get_box_tensor(
                    self.probe_head.bbox_coder.decode(
                        priors, s_bbox[img_id], max_shape=max_shape))
                reg_weight = anchor_weight[reg_mask]
                reg_losses.append(
                    weighted_smooth_l1_distill_loss(
                        student_boxes[reg_mask, :4],
                        teacher_boxes[reg_mask, :4],
                        weight=reg_weight,
                        beta=beta))
                angle_losses.append(
                    angle_distill_loss(
                        student_boxes[reg_mask, 4],
                        teacher_boxes[reg_mask, 4],
                        angle_version=self.angle_version,
                        weight=reg_weight))

        if self.distill_cfg['gamma_feat'] > 0:
            feat_level = min(self.distill_cfg['feat_level'],
                             len(probe_feats) - 1, len(teacher_feats) - 1)
            feat_losses.append(
                feature_l2_distill_loss(
                    self.feat_align(probe_feats[feat_level]),
                    teacher_feats[feat_level].detach()))

        zero = batch_inputs.new_zeros(())
        return dict(
            kd_cls=torch.stack(cls_losses).mean() if cls_losses else zero,
            kd_reg=torch.stack(reg_losses).mean() if reg_losses else zero,
            kd_angle=torch.stack(angle_losses).mean()
            if angle_losses else zero,
            kd_feat=torch.stack(feat_losses).mean() if feat_losses else zero)

    def _build_pseudo_instances(self, predictions, batch_data_samples,
                                inverse: bool = False) -> List[InstanceData]:
        pseudo_instances = []
        conf_thr = self.re_consistency_cfg['conf_thr']
        top_m = self.re_consistency_cfg['topM']
        min_bbox_size = self.re_consistency_cfg['min_bbox_size']

        for pred_instances, data_sample in zip(predictions, batch_data_samples):
            bboxes = get_box_tensor(pred_instances.bboxes)
            scores = pred_instances.scores
            labels = pred_instances.labels
            keep = scores > conf_thr
            if keep.any():
                keep_idx = keep.nonzero(as_tuple=False).flatten()
                if top_m > 0 and keep_idx.numel() > top_m:
                    _, top_order = scores[keep_idx].topk(top_m)
                    keep_idx = keep_idx[top_order]
                scores = scores[keep_idx]
                labels = labels[keep_idx]
                bboxes = bboxes[keep_idx]
                rot_angle = float(data_sample.metainfo.get('rot_angle', 0.0))
                angle = -rot_angle if inverse else rot_angle
                bboxes = rotate_rboxes_keep_shape(
                    bboxes, data_sample.metainfo['img_shape'], angle,
                    self.angle_version)
                bboxes, valid = filter_rboxes_inside(
                    bboxes, data_sample.metainfo['img_shape'], min_bbox_size)
                labels = labels[valid]
                scores = scores[valid]
            else:
                bboxes = bboxes.new_zeros((0, 5))
                labels = labels.new_zeros((0, ), dtype=torch.long)
                scores = scores.new_zeros((0, ))

            pseudo = InstanceData()
            pseudo.bboxes = RotatedBoxes(bboxes)
            pseudo.labels = labels
            pseudo.scores = scores
            pseudo_instances.append(pseudo)

        return pseudo_instances

    def _compute_re_losses(self,
                           batch_inputs: Tensor,
                           batch_data_samples: SampleList,
                           batch_img_metas: List[dict],
                           teacher_outs,
                           probe_outs) -> Dict[str, Tensor]:
        zero = self._zero_loss(batch_inputs)
        if not self.re_consistency_cfg['enabled']:
            return dict(eq_cls=zero, eq_bbox=zero)
        if not all(hasattr(sample, 'img_phi') for sample in batch_data_samples):
            return dict(eq_cls=zero, eq_bbox=zero)

        with torch.no_grad():
            teacher_predictions = self._head_predict_by_feat(
                self.bbox_head, teacher_outs, batch_img_metas)
        pseudo_phi = self._build_pseudo_instances(teacher_predictions,
                                                  batch_data_samples)

        batch_inputs_phi = self._prepare_auxiliary_inputs(batch_inputs,
                                                          batch_data_samples)
        backbone_phi, _ = self._extract_backbone_and_teacher(batch_inputs_phi)
        probe_feats_phi = self._extract_probe_feats(backbone_phi)
        probe_outs_phi = self.probe_head(probe_feats_phi)
        losses_phi = self._head_loss_by_feat(self.probe_head, probe_outs_phi,
                                             pseudo_phi, batch_img_metas)
        eq_cls = sum(losses_phi['loss_cls'])
        eq_bbox = sum(losses_phi['loss_bbox'])

        if self.re_consistency_cfg['use_sym']:
            with torch.no_grad():
                teacher_feats_phi = self.neck(backbone_phi) if self.with_neck \
                    else backbone_phi
                teacher_outs_phi = self.bbox_head(teacher_feats_phi)
                teacher_predictions_phi = self._head_predict_by_feat(
                    self.bbox_head, teacher_outs_phi, batch_img_metas)
            pseudo_x = self._build_pseudo_instances(
                teacher_predictions_phi, batch_data_samples, inverse=True)
            losses_x = self._head_loss_by_feat(self.probe_head, probe_outs,
                                               pseudo_x, batch_img_metas)
            eq_cls = 0.5 * (eq_cls + sum(losses_x['loss_cls']))
            eq_bbox = 0.5 * (eq_bbox + sum(losses_x['loss_bbox']))

        return dict(eq_cls=eq_cls, eq_bbox=eq_bbox)

    def _compute_ratio_weight(self,
                              ratio_raw: Tensor,
                              enabled: bool = True) -> Tuple[Tensor, Tensor]:
        if not enabled:
            zero = ratio_raw.new_zeros(())
            return zero, zero
        ratio_detached = ratio_raw.detach()
        if self.training:
            ema_m = self.ratio_cfg['ema_m']
            mu = (1 - ema_m) * self.ratio_mu + ema_m * ratio_detached
            var = (1 - ema_m) * self.ratio_var + \
                ema_m * (ratio_detached - mu).pow(2)
            self.ratio_mu.copy_(mu)
            self.ratio_var.copy_(var.clamp_min(self.ratio_cfg['eps']))

        z = (ratio_detached - self.ratio_mu) / torch.sqrt(
            self.ratio_var + self.ratio_cfg['eps'])
        weight = torch.sigmoid(z / self.ratio_cfg['tau'])
        return weight, z

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        outputs = unpack_gt_instances(batch_data_samples)
        (batch_gt_instances, batch_gt_instances_ignore,
         batch_img_metas) = outputs

        backbone_feats, teacher_feats = self._extract_backbone_and_teacher(
            batch_inputs)
        teacher_outs = self.bbox_head(teacher_feats)
        teacher_sup = self._head_loss_by_feat(self.bbox_head, teacher_outs,
                                              batch_gt_instances,
                                              batch_img_metas,
                                              batch_gt_instances_ignore)
        losses = self._prefix_losses(teacher_sup, 'teacher')

        if not self.probe_enabled:
            return losses

        probe_feats = self._extract_probe_feats(backbone_feats)
        probe_outs = self.probe_head(probe_feats)
        probe_sup = self._head_loss_by_feat(self.probe_head, probe_outs,
                                            batch_gt_instances, batch_img_metas,
                                            batch_gt_instances_ignore)
        probe_sup = self._scale_losses(probe_sup, self.probe_sup_weight)
        losses.update(self._prefix_losses(probe_sup, 'probe'))

        kd_losses = self._compute_kd_losses(teacher_outs, probe_outs,
                                            probe_feats, teacher_feats,
                                            batch_img_metas, batch_inputs)
        re_losses = self._compute_re_losses(batch_inputs, batch_data_samples,
                                            batch_img_metas, teacher_outs,
                                            probe_outs)

        distill_scale = self._epoch_scale(self.distill_cfg)
        re_scale = self._epoch_scale(self.re_consistency_cfg)
        kd_total = (
            self.distill_cfg['gamma_cls'] * kd_losses['kd_cls'] +
            self.distill_cfg['gamma_reg'] * kd_losses['kd_reg'] +
            self.distill_cfg['gamma_angle'] * kd_losses['kd_angle'] +
            self.distill_cfg['gamma_feat'] * kd_losses['kd_feat'])
        re_total = re_scale * (
            self.re_consistency_cfg['kappa'] * re_losses['eq_cls'] +
            self.re_consistency_cfg['kappa'] *
            self.re_consistency_cfg['eta'] * re_losses['eq_bbox'])
        distill_total = distill_scale * kd_total + re_total

        teacher_ref = self._sum_loss_dict(teacher_sup).detach()
        ratio_active = bool((distill_scale > 0).item() or (re_scale > 0).item())
        if ratio_active:
            ratio_raw = torch.log((distill_total + self.ratio_cfg['eps']) /
                                  (teacher_ref + self.ratio_cfg['eps']))
        else:
            ratio_raw = self._zero_loss(batch_inputs)
        ratio_weight, ratio_z = self._compute_ratio_weight(
            ratio_raw, enabled=ratio_active)

        losses['loss_kd_cls'] = ratio_weight * \
            distill_scale * self.distill_cfg['gamma_cls'] * kd_losses['kd_cls']
        losses['loss_kd_reg'] = ratio_weight * \
            distill_scale * self.distill_cfg['gamma_reg'] * kd_losses['kd_reg']
        losses['loss_kd_angle'] = ratio_weight * \
            distill_scale * self.distill_cfg['gamma_angle'] * \
            kd_losses['kd_angle']
        losses['loss_kd_feat'] = ratio_weight * \
            distill_scale * self.distill_cfg['gamma_feat'] * kd_losses['kd_feat']
        losses['loss_re_cls'] = ratio_weight * \
            re_scale * self.re_consistency_cfg['kappa'] * re_losses['eq_cls']
        losses['loss_re_bbox'] = ratio_weight * \
            re_scale * self.re_consistency_cfg['kappa'] * \
            self.re_consistency_cfg['eta'] * re_losses['eq_bbox']
        losses['loss_ratio_pen'] = self.ratio_cfg['rho'] * \
            torch.relu(ratio_raw - self.ratio_cfg['margin']).pow(2)
        losses['ratio_weight'] = ratio_weight.detach()
        losses['ratio_z'] = ratio_z.detach()
        losses['distill_ratio'] = ratio_raw.detach()
        losses['distill_scale'] = distill_scale.detach()
        losses['re_scale'] = re_scale.detach()

        return losses

    def _use_probe_for_inference(self) -> bool:
        test_use_probe = False
        if isinstance(self.test_cfg, dict):
            test_use_probe = self.test_cfg.get('use_probe', False)
        return self.probe_enabled and (
            self.early_exit_cfg['enabled'] or test_use_probe)

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        if self._use_probe_for_inference():
            backbone_feats = self.backbone(batch_inputs)
            probe_feats = self._extract_probe_feats(backbone_feats)
            results_list = self.probe_head.predict(
                probe_feats, batch_data_samples, rescale=rescale)
        else:
            _, teacher_feats = self._extract_backbone_and_teacher(batch_inputs)
            results_list = self.bbox_head.predict(
                teacher_feats, batch_data_samples, rescale=rescale)
        return self.add_pred_to_datasample(batch_data_samples, results_list)

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        if self._use_probe_for_inference():
            backbone_feats = self.backbone(batch_inputs)
            probe_feats = self._extract_probe_feats(backbone_feats)
            return self.probe_head.forward(probe_feats)

        _, teacher_feats = self._extract_backbone_and_teacher(batch_inputs)
        return self.bbox_head.forward(teacher_feats)
