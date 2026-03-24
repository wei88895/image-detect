# Copyright (c) OpenMMLab. All rights reserved.
import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from mmdet.models.dense_heads import RetinaHead
from mmdet.models.utils import (filter_scores_and_topk, images_to_levels,
                                multi_apply, select_single_mlvl)
from mmdet.structures.bbox import cat_boxes, get_box_tensor
from mmengine.config import ConfigDict
from mmengine.structures import InstanceData

# 【重要保持】使用 mmcv.ops 导入 batched_nms
from mmcv.ops import batched_nms

from mmrotate.registry import MODELS

@MODELS.register_module()
class RotatedRetinaHead(RetinaHead):
    """Rotated retina head."""

    def __init__(self,
                 *args,
                 loss_bbox_type: str = 'normal',
                 angle_version: str = 'le90',
                 use_aqe: bool = False,
                 loss_aqe: Optional[dict] = None,
                 aqe_loss_weight: float = 1.0,
                 sigma_act: str = 'softplus',
                 eps: float = 1e-6,
                 angle_period: Optional[float] = None,
                 nms_aqe: bool = False,
                 nms_aqe_xi: float = 0.1,
                 nms_aqe_return_fused: bool = False,
                 **kwargs) -> None:
        self.angle_version = angle_version
        self.use_aqe = use_aqe
        self.aqe_loss_weight = aqe_loss_weight
        self.sigma_act = sigma_act
        self.eps = eps
        self.angle_period = angle_period
        self.nms_aqe = nms_aqe
        self.nms_aqe_xi = nms_aqe_xi
        self.nms_aqe_return_fused = nms_aqe_return_fused
        super().__init__(*args, **kwargs)
        self.loss_aqe = MODELS.build(loss_aqe) if loss_aqe is not None else None
        self.loss_bbox_type = loss_bbox_type

    def _init_layers(self) -> None:
        super()._init_layers()
        if self.use_aqe:
            # One variance value per anchor (aligned to angle channel).
            self.retina_angle_var = nn.Conv2d(
                self.feat_channels, self.num_base_priors, 3, padding=1)

    def forward_single(self, x: Tensor):
        """Forward feature of a single scale level."""
        cls_feat = x
        reg_feat = x
        for cls_conv in self.cls_convs:
            cls_feat = cls_conv(cls_feat)
        for reg_conv in self.reg_convs:
            reg_feat = reg_conv(reg_feat)
        cls_score = self.retina_cls(cls_feat)
        bbox_pred = self.retina_reg(reg_feat)
        if self.use_aqe:
            angle_var_pred = self.retina_angle_var(reg_feat)
            return cls_score, bbox_pred, angle_var_pred
        return cls_score, bbox_pred

    def _apply_sigma_activation(self, raw: Tensor) -> Tensor:
        if self.sigma_act == 'softplus':
            return F.softplus(raw) + self.eps
        if self.sigma_act == 'exp':
            return raw.exp() + self.eps
        if self.sigma_act == 'none':
            return raw + self.eps
        raise ValueError(f'Unsupported sigma_act: {self.sigma_act}')

    def _get_angle_period(self) -> Optional[float]:
        if self.angle_period is not None:
            return self.angle_period
        angle_version = self.angle_version or getattr(
            self.bbox_coder, 'angle_version', None)
        if angle_version in ('le90', 'le135'):
            period = math.pi
        elif angle_version == 'oc':
            period = math.pi / 2
        elif angle_version == 'r360':
            period = 2 * math.pi
        else:
            return None

        if not self.reg_decoded_bbox:
            norm_factor = getattr(self.bbox_coder, 'norm_factor', None)
            if norm_factor:
                period = period / (norm_factor * math.pi)
        return period

    def _loss_by_feat_single_aqe(self, cls_score: Tensor, bbox_pred: Tensor,
                                 angle_var_pred: Tensor, anchors: Tensor,
                                 labels: Tensor, label_weights: Tensor,
                                 bbox_targets: Tensor, bbox_weights: Tensor,
                                 avg_factor: int) -> tuple:
        """Calculate loss with AQE angle NLL for a single scale level."""
        cls_score = cls_score.float()
        bbox_pred = bbox_pred.float()
        angle_var_pred = angle_var_pred.float()

        labels = labels.reshape(-1)
        label_weights = label_weights.reshape(-1)
        cls_score = cls_score.permute(0, 2, 3,
                                      1).reshape(-1, self.cls_out_channels)
        loss_cls = self.loss_cls(
            cls_score, labels, label_weights, avg_factor=avg_factor)

        target_dim = bbox_targets.size(-1)
        bbox_targets = bbox_targets.reshape(-1, target_dim)
        bbox_weights = bbox_weights.reshape(-1, target_dim)
        bbox_pred = bbox_pred.permute(0, 2, 3,
                                      1).reshape(-1,
                                                 self.bbox_coder.encode_size)
        angle_var_pred = angle_var_pred.permute(0, 2, 3, 1).reshape(-1, 1)

        angle_idx = target_dim - 1
        bbox_pred_for_angle = bbox_pred
        bbox_targets_for_angle = bbox_targets

        if self.reg_decoded_bbox and (self.loss_bbox_type != 'kfiou'):
            anchors = anchors.reshape(-1, anchors.size(-1))
            bbox_pred = self.bbox_coder.decode(anchors, bbox_pred)
            bbox_pred = get_box_tensor(bbox_pred)
            bbox_pred_for_angle = bbox_pred

        if self.loss_bbox_type == 'normal':
            bbox_weights_xywh = bbox_weights.clone()
            bbox_weights_xywh[:, angle_idx] = 0.
            loss_bbox = self.loss_bbox(
                bbox_pred, bbox_targets, bbox_weights_xywh,
                avg_factor=avg_factor)
        elif self.loss_bbox_type == 'kfiou':
            anchors = anchors.reshape(-1, anchors.size(-1))
            bbox_pred_decode = self.bbox_coder.decode(anchors, bbox_pred)
            bbox_pred_decode = get_box_tensor(bbox_pred_decode)
            bbox_targets_decode = self.bbox_coder.decode(anchors, bbox_targets)
            bbox_targets_decode = get_box_tensor(bbox_targets_decode)
            bbox_weights_xywh = bbox_weights.clone()
            bbox_weights_xywh[:, angle_idx] = 0.
            loss_bbox = self.loss_bbox(
                bbox_pred,
                bbox_targets,
                bbox_weights_xywh,
                pred_decode=bbox_pred_decode,
                targets_decode=bbox_targets_decode,
                avg_factor=avg_factor)
            bbox_pred_for_angle = bbox_pred_decode
            bbox_targets_for_angle = bbox_targets_decode
        else:
            raise NotImplementedError

        angle_pred = bbox_pred_for_angle[:, angle_idx:angle_idx + 1]
        angle_targets = bbox_targets_for_angle[:, angle_idx:angle_idx + 1]
        angle_weights = bbox_weights[:, angle_idx:angle_idx + 1]

        sigma2 = self._apply_sigma_activation(angle_var_pred)
        period = self._get_angle_period()
        if self.loss_aqe is None:
            diff = (angle_pred - angle_targets).abs()
            if period is not None:
                diff = torch.remainder(diff, period)
                diff = torch.minimum(diff, period - diff)

            loss_aqe = 0.5 * (diff * diff / sigma2 + sigma2.log())
            loss_aqe = loss_aqe * angle_weights
            loss_aqe = loss_aqe.sum() / avg_factor
        else:
            loss_aqe = self.loss_aqe(
                angle_pred,
                sigma2,
                angle_targets,
                weight=angle_weights,
                avg_factor=avg_factor,
                angle_period=period)
        loss_aqe = loss_aqe * self.aqe_loss_weight

        return loss_cls, loss_bbox, loss_aqe

    def loss_by_feat(self,
                     cls_scores: List[Tensor],
                     bbox_preds: List[Tensor],
                     *args,
                     **kwargs) -> dict:
        if not self.use_aqe:
            return super().loss_by_feat(cls_scores, bbox_preds, *args, **kwargs)

        angle_var_preds = None
        if len(args) >= 3 and isinstance(args[0], list) and len(args[0]) > 0 \
                and isinstance(args[0][0], torch.Tensor):
            angle_var_preds = args[0]
            batch_gt_instances = args[1]
            batch_img_metas = args[2]
            batch_gt_instances_ignore = args[3] if len(args) > 3 else None
        else:
            batch_gt_instances = args[0]
            batch_img_metas = args[1]
            batch_gt_instances_ignore = args[2] if len(args) > 2 else None

        if angle_var_preds is None:
            return super().loss_by_feat(cls_scores, bbox_preds,
                                        batch_gt_instances, batch_img_metas,
                                        batch_gt_instances_ignore)

        featmap_sizes = [featmap.size()[-2:] for featmap in cls_scores]
        assert len(featmap_sizes) == self.prior_generator.num_levels

        device = cls_scores[0].device
        anchor_list, valid_flag_list = self.get_anchors(
            featmap_sizes, batch_img_metas, device=device)
        cls_reg_targets = self.get_targets(
            anchor_list,
            valid_flag_list,
            batch_gt_instances,
            batch_img_metas,
            batch_gt_instances_ignore=batch_gt_instances_ignore)
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         avg_factor) = cls_reg_targets

        num_level_anchors = [anchors.size(0) for anchors in anchor_list[0]]
        concat_anchor_list = []
        for i in range(len(anchor_list)):
            concat_anchor_list.append(cat_boxes(anchor_list[i]))
        all_anchor_list = images_to_levels(concat_anchor_list,
                                           num_level_anchors)

        losses_cls, losses_bbox, losses_aqe = multi_apply(
            self._loss_by_feat_single_aqe,
            cls_scores,
            bbox_preds,
            angle_var_preds,
            all_anchor_list,
            labels_list,
            label_weights_list,
            bbox_targets_list,
            bbox_weights_list,
            avg_factor=avg_factor)
        return dict(
            loss_cls=losses_cls, loss_bbox=losses_bbox, loss_aqe=losses_aqe)

    def predict_by_feat(self,
                        cls_scores: List[Tensor],
                        bbox_preds: List[Tensor],
                        angle_var_preds: Optional[List[Tensor]] = None,
                        score_factors: Optional[List[Tensor]] = None,
                        batch_img_metas: Optional[List[dict]] = None,
                        cfg: Optional[ConfigDict] = None,
                        rescale: bool = False,
                        with_nms: bool = True):
        if not self.use_aqe:
            if angle_var_preds is not None and score_factors is None:
                score_factors = angle_var_preds
            return super().predict_by_feat(
                cls_scores,
                bbox_preds,
                score_factors=score_factors,
                batch_img_metas=batch_img_metas,
                cfg=cfg,
                rescale=rescale,
                with_nms=with_nms)

        if angle_var_preds is None:
            raise ValueError('angle_var_preds is required when use_aqe=True.')

        if score_factors is None:
            with_score_factors = False
        else:
            with_score_factors = True
            assert len(cls_scores) == len(score_factors)

        num_levels = len(cls_scores)
        featmap_sizes = [cls_scores[i].shape[-2:] for i in range(num_levels)]
        mlvl_priors = self.prior_generator.grid_priors(
            featmap_sizes,
            dtype=cls_scores[0].dtype,
            device=cls_scores[0].device)

        result_list = []
        for img_id in range(len(batch_img_metas)):
            img_meta = batch_img_metas[img_id]
            cls_score_list = select_single_mlvl(
                cls_scores, img_id, detach=True)
            bbox_pred_list = select_single_mlvl(
                bbox_preds, img_id, detach=True)
            angle_var_pred_list = select_single_mlvl(
                angle_var_preds, img_id, detach=True)
            if with_score_factors:
                score_factor_list = select_single_mlvl(
                    score_factors, img_id, detach=True)
            else:
                score_factor_list = [None for _ in range(num_levels)]

            results = self._predict_by_feat_single_aqe(
                cls_score_list=cls_score_list,
                bbox_pred_list=bbox_pred_list,
                angle_var_pred_list=angle_var_pred_list,
                score_factor_list=score_factor_list,
                mlvl_priors=mlvl_priors,
                img_meta=img_meta,
                cfg=cfg,
                rescale=rescale,
                with_nms=with_nms)
            result_list.append(results)
        return result_list

    def _predict_by_feat_single_aqe(self,
                                    cls_score_list: List[Tensor],
                                    bbox_pred_list: List[Tensor],
                                    angle_var_pred_list: List[Tensor],
                                    score_factor_list: List[Tensor],
                                    mlvl_priors: List[Tensor],
                                    img_meta: dict,
                                    cfg: ConfigDict,
                                    rescale: bool = False,
                                    with_nms: bool = True) -> InstanceData:
        if score_factor_list[0] is None:
            with_score_factors = False
        else:
            with_score_factors = True

        cfg = self.test_cfg if cfg is None else cfg
        cfg = ConfigDict(cfg) if not isinstance(cfg, ConfigDict) \
            else cfg.copy()
        img_shape = img_meta['img_shape']
        nms_pre = cfg.get('nms_pre', -1)

        mlvl_bbox_preds = []
        mlvl_valid_priors = []
        mlvl_scores = []
        mlvl_labels = []
        mlvl_angle_var_preds = []
        if with_score_factors:
            mlvl_score_factors = []
        else:
            mlvl_score_factors = None

        for cls_score, bbox_pred, angle_var_pred, score_factor, priors in \
                zip(cls_score_list, bbox_pred_list, angle_var_pred_list,
                    score_factor_list, mlvl_priors):
            cls_score = cls_score.float()
            bbox_pred = bbox_pred.float()
            angle_var_pred = angle_var_pred.float()

            assert cls_score.size()[-2:] == bbox_pred.size()[-2:]

            dim = self.bbox_coder.encode_size
            bbox_pred = bbox_pred.permute(1, 2, 0).reshape(-1, dim)
            angle_var_pred = angle_var_pred.permute(1, 2, 0).reshape(-1, 1)
            if with_score_factors:
                score_factor = score_factor.permute(1, 2, 0).reshape(-1).sigmoid()
            cls_score = cls_score.permute(1, 2,
                                          0).reshape(-1,
                                                     self.cls_out_channels)
            if self.use_sigmoid_cls:
                scores = cls_score.sigmoid()
            else:
                scores = cls_score.softmax(-1)[:, :-1]

            score_thr = cfg.get('score_thr', 0)
            results = filter_scores_and_topk(
                scores,
                score_thr,
                nms_pre,
                dict(bbox_pred=bbox_pred,
                     priors=priors,
                     angle_var_pred=angle_var_pred))
            scores, labels, keep_idxs, filtered_results = results

            bbox_pred = filtered_results['bbox_pred']
            priors = filtered_results['priors']
            angle_var_pred = filtered_results['angle_var_pred']

            if with_score_factors:
                score_factor = score_factor[keep_idxs]

            mlvl_bbox_preds.append(bbox_pred)
            mlvl_valid_priors.append(priors)
            mlvl_scores.append(scores)
            mlvl_labels.append(labels)
            mlvl_angle_var_preds.append(angle_var_pred)

            if with_score_factors:
                mlvl_score_factors.append(score_factor)

        bbox_pred = torch.cat(mlvl_bbox_preds)
        priors = cat_boxes(mlvl_valid_priors)
        bboxes = self.bbox_coder.decode(priors, bbox_pred, max_shape=img_shape)

        results = InstanceData()
        results.bboxes = bboxes
        results.scores = torch.cat(mlvl_scores)
        results.labels = torch.cat(mlvl_labels)
        if with_score_factors:
            results.score_factors = torch.cat(mlvl_score_factors)

        angle_var_pred = torch.cat(mlvl_angle_var_preds)
        if self.nms_aqe:
            sigma2 = self._apply_sigma_activation(angle_var_pred)
            q_theta = 1.0 / (1.0 + sigma2)
            fused_scores = results.scores + self.nms_aqe_xi * q_theta.squeeze(-1)
            results.nms_scores = fused_scores
            if self.nms_aqe_return_fused:
                results.fused_scores = fused_scores

        return self._bbox_post_process(
            results=results,
            cfg=cfg,
            rescale=rescale,
            with_nms=with_nms,
            img_meta=img_meta)

    # =====================================================================
    # 🔥 【核心修复】手动实现旋转框缩放 (兼容 2D/4D scale_factor)
    # =====================================================================
    def _bbox_post_process(self,
                           results,
                           cfg,
                           rescale: bool = False,
                           with_nms: bool = True,
                           img_meta = None):
        """Post-process the results of the head."""
        
        # 1. 手动处理缩放 (Rescale)
        if rescale:
            assert img_meta.get('scale_factor') is not None
            scale_factor = img_meta['scale_factor']
            
            # A. 确保 bboxes 是纯 Tensor
            if not isinstance(results.bboxes, torch.Tensor):
                if hasattr(results.bboxes, 'tensor'):
                    results.bboxes = results.bboxes.tensor
                else:
                    results.bboxes = get_box_tensor(results.bboxes)

            # B. 准备缩放因子
            if not isinstance(scale_factor, torch.Tensor):
                scale_factor = results.bboxes.new_tensor(scale_factor)
            else:
                scale_factor = scale_factor.to(results.bboxes.device)

            # --- 【关键逻辑】维度自动补全 ---
            
            # 情况1：只有 2 个元素 [sx, sy] -> 先变成 4 个 [sx, sy, sx, sy]
            if scale_factor.shape[-1] == 2:
                # 假设 scale_factor 可能是 (2,) 或 (1, 2)
                # 我们先展平再重复
                scale_factor = scale_factor.view(-1).repeat(2)
                
            # 情况2：现在有 4 个元素了 [sx, sy, sx, sy] -> 补第 5 个 [..., 1.0]
            if scale_factor.shape[-1] == 4:
                # 确保是 (1, 4) 形式方便拼接
                scale_factor = scale_factor.view(1, 4)
                ones = scale_factor.new_ones((1, 1))
                scale_factor = torch.cat([scale_factor, ones], dim=-1)
            
            # --- 此时 scale_factor 必定是 (1, 5) ---
            
            # 确保维度可以广播: (N, 5) * (1, 5)
            scale_factor = scale_factor.view(1, -1)
            
            # 直接相乘
            results.bboxes = results.bboxes * scale_factor

        # 2. 处理 NMS
        if with_nms:
            if results.bboxes.numel() > 0:
                if not isinstance(results.bboxes, torch.Tensor):
                    if hasattr(results.bboxes, 'tensor'):
                        results.bboxes = results.bboxes.tensor
                    else:
                        results.bboxes = get_box_tensor(results.bboxes)
                bboxes = results.bboxes
                scores = results.scores
                labels = results.labels
                use_nms_scores = hasattr(results, 'nms_scores')
                nms_scores = results.nms_scores if use_nms_scores else scores

                det_bboxes, keep_idxs = batched_nms(
                    bboxes, nms_scores, labels, cfg.nms)
                
                results = results[keep_idxs]
                results.scores = det_bboxes[:, -1]
                if use_nms_scores:
                    if self.nms_aqe_return_fused:
                        results.fused_scores = results.nms_scores
                    try:
                        del results.nms_scores
                    except Exception:
                        pass
                
                if cfg.get('max_per_img', -1) > 0 and len(results) > 0:
                    if cfg.max_per_img < len(results):
                        results = results[:cfg.max_per_img]
            else:
                pass

        return results

    def loss_by_feat_single(self, cls_score: Tensor, bbox_pred: Tensor,
                            anchors: Tensor, labels: Tensor,
                            label_weights: Tensor, bbox_targets: Tensor,
                            bbox_weights: Tensor, avg_factor: int) -> tuple:
        """Calculate the loss of a single scale level."""
        # classification loss
        labels = labels.reshape(-1)
        label_weights = label_weights.reshape(-1)
        cls_score = cls_score.permute(0, 2, 3,
                                      1).reshape(-1, self.cls_out_channels)
        loss_cls = self.loss_cls(
            cls_score, labels, label_weights, avg_factor=avg_factor)
        # regression loss
        target_dim = bbox_targets.size(-1)
        bbox_targets = bbox_targets.reshape(-1, target_dim)
        bbox_weights = bbox_weights.reshape(-1, target_dim)
        bbox_pred = bbox_pred.permute(0, 2, 3,
                                      1).reshape(-1,
                                                 self.bbox_coder.encode_size)

        if self.reg_decoded_bbox and (self.loss_bbox_type != 'kfiou'):
            anchors = anchors.reshape(-1, anchors.size(-1))
            bbox_pred = self.bbox_coder.decode(anchors, bbox_pred)
            bbox_pred = get_box_tensor(bbox_pred)

        if self.loss_bbox_type == 'normal':
            loss_bbox = self.loss_bbox(
                bbox_pred, bbox_targets, bbox_weights, avg_factor=avg_factor)
        elif self.loss_bbox_type == 'kfiou':
            anchors = anchors.reshape(-1, anchors.size(-1))
            bbox_pred_decode = self.bbox_coder.decode(anchors, bbox_pred)
            bbox_pred_decode = get_box_tensor(bbox_pred_decode)
            bbox_targets_decode = self.bbox_coder.decode(anchors, bbox_targets)
            bbox_targets_decode = get_box_tensor(bbox_targets_decode)
            loss_bbox = self.loss_bbox(
                bbox_pred,
                bbox_targets,
                bbox_weights,
                pred_decode=bbox_pred_decode,
                targets_decode=bbox_targets_decode,
                avg_factor=avg_factor)
        else:
            raise NotImplementedError

        return loss_cls, loss_bbox
