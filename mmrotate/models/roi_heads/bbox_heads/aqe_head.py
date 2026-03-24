import torch
import torch.nn as nn
from mmcv.ops import batched_nms
from mmdet.models.utils import multi_apply
from mmrotate.registry import MODELS
# 修复 1: 使用相对导入，解决 circular import 错误
from .rotated_bbox_head import RotatedBBoxHead

@MODELS.register_module()
class AQEBBoxHead(RotatedBBoxHead):
    """
    AQE-Detector Custom Head implementing:
    1. Angle Quality Estimation (AQE) Branch
    2. Double-A Loss (Aspect-Ratio Perception)
    3. NMS-AQ (Angle Quality based NMS)
    """

    def __init__(self, num_classes, *args, **kwargs):
        super(AQEBBoxHead, self).__init__(num_classes=num_classes, *args, **kwargs)
        
        # --- Innovation 1: AQE Branch Structure ---
        # Output dimension is 2: [Mean (angle), Variance (quality/uncertainty)]
        # We assume fc_out_channels matches the output of shared FCs
        self.fc_aqe = nn.Linear(self.fc_out_channels, 2)

    def forward(self, x):
        # Shared fully connected layers (from parent RotatedBBoxHead)
        if self.num_shared_convs > 0:
            for conv in self.shared_convs:
                x = conv(x)
        if self.num_shared_fcs > 0:
            if self.with_avg_pool:
                x = self.avg_pool(x)
            x = x.flatten(1)
            for fc in self.shared_fcs:
                x = self.relu(fc(x))
                
        # Standard Branches
        cls_score = self.fc_cls(x)
        bbox_pred = self.fc_reg(x) # (x, y, w, h, theta)
        
        # --- Innovation 1: AQE Forward ---
        aqe_pred = self.fc_aqe(x) 
        angle_mean = aqe_pred[:, 0:1]
        angle_log_var = aqe_pred[:, 1:2]
        
        return cls_score, bbox_pred, angle_mean, angle_log_var

    def loss(self,
             cls_score,
             bbox_pred,
             angle_mean,
             angle_log_var,
             rois,
             labels,
             label_weights,
             bbox_targets,
             bbox_weights,
             reduction_override=None):
        
        losses = dict()
        
        # 1. Classification Loss (Standard)
        if cls_score is not None:
            avg_factor = max(torch.sum(label_weights > 0).float().item(), 1.)
            losses['loss_cls'] = self.loss_cls(
                cls_score,
                labels,
                label_weights,
                avg_factor=avg_factor,
                reduction_override=reduction_override)

        # 2. Regression Loss & Innovation 2: Double-A Loss
        if bbox_pred is not None:
            bg_class_ind = self.num_classes
            pos_inds = (labels >= 0) & (labels < bg_class_ind)
            
            # Filter positive samples
            if pos_inds.any():
                pos_bbox_pred = bbox_pred[pos_inds]
                pos_bbox_targets = bbox_targets[pos_inds]
                pos_bbox_weights = bbox_weights[pos_inds]
                
                pos_angle_mean = angle_mean[pos_inds]
                pos_angle_log_var = angle_log_var[pos_inds]
                
                # --- Innovation 2: Double-A Loss Implementation ---
                # Calculate Aspect Ratio (AR) from targets
                target_w = pos_bbox_targets[:, 2]
                target_h = pos_bbox_targets[:, 3]
                aspect_ratios = torch.max(target_w, target_h) / (torch.min(target_w, target_h) + 1e-6)
                
                # Adaptive weight based on AR
                ar_weights = 1.0 + torch.log(aspect_ratios) 
                ar_weights = ar_weights.clamp(min=1.0, max=4.0).reshape(-1, 1)

                # Standard regression loss for x, y, w, h
                # Note: We rely on the config to provide a standard Loss (like SmoothL1) for loss_bbox
                # IMPORTANT: Config's loss_bbox should NOT be DoubleALoss, but a basic loss.
                losses['loss_bbox'] = self.loss_bbox(
                    pos_bbox_pred[:, :4],
                    pos_bbox_targets[:, :4],
                    pos_bbox_weights[:, :4],
                    avg_factor=pos_inds.sum())

                # --- AQE Loss (Gaussian Modeling) ---
                target_theta = pos_bbox_targets[:, 4:5]
                pred_theta = pos_angle_mean # Use AQE branch mean
                
                diff = torch.abs(pred_theta - target_theta)
                
                # Gaussian NLL Loss
                precision = torch.exp(-pos_angle_log_var)
                loss_angle = 0.5 * precision * (diff ** 2) + 0.5 * pos_angle_log_var
                
                # Apply Double-A Weighting
                loss_angle = loss_angle * ar_weights
                
                # Add weighted angle loss to dictionary
                losses['loss_angle_aqe'] = loss_angle.mean() * 2.0 

            else:
                losses['loss_bbox'] = bbox_pred.sum() * 0
                losses['loss_angle_aqe'] = angle_mean.sum() * 0

        return losses

    def predict_by_feat(self,
                        rois,
                        cls_score,
                        bbox_pred,
                        angle_mean,
                        angle_log_var,
                        img_meta,
                        rescale=False,
                        cfg=None):
        """
        Transformed inference method (replacing get_bboxes) for MMDet 3.x / MMRotate 1.x
        """
        
        # --- Innovation 3: NMS-AQ (Angle Quality based NMS) ---
        
        # 1. Combine predictions (x, y, w, h, theta_aqe)
        # We replace the regression theta with AQE estimated theta
        bboxes = torch.cat([bbox_pred[:, :4], angle_mean], dim=1)
        
        # 2. Decode bboxes
        img_shape = img_meta[0]['img_shape']
        scale_factor = img_meta[0].get('scale_factor', None)
        
        # Decode using the bbox_coder defined in config
        bboxes = self.bbox_coder.decode(rois[:, 1:], bboxes, max_shape=img_shape)
        
        # 3. Calculate Quality Score (AQ)
        # Higher variance = Lower quality.
        angle_sigma = torch.exp(0.5 * angle_log_var).sigmoid() 
        quality_score = 1.0 - angle_sigma.squeeze()
        
        # 4. Fuse Scores (Classification Score * Angle Quality)
        scores = torch.nn.functional.softmax(cls_score, dim=1)
        
        # Multiply classification score by angle quality for foreground classes
        if scores.shape[1] > 1: # If has background
             scores[:, :-1] *= quality_score.unsqueeze(1)
        else:
             scores *= quality_score.unsqueeze(1)

        # 5. Rescale if needed
        if rescale and scale_factor is not None:
             if isinstance(scale_factor, float):
                  bboxes[:, :4] /= scale_factor
             else:
                  bboxes[:, :4] /= torch.from_numpy(scale_factor).to(bboxes.device)

        # 6. Perform NMS
        # Prepare arguments for batched_nms
        score_thr = cfg.get('score_thr', 0.05)
        
        # Filter low scores to speed up
        if score_thr > 0:
            # Check max score among classes (excluding background if present)
            if scores.shape[1] > 1:
                max_scores, _ = scores[:, :-1].max(dim=1)
            else:
                max_scores, _ = scores.max(dim=1)
                
            valid_mask = max_scores > score_thr
            bboxes = bboxes[valid_mask]
            scores = scores[valid_mask]
            
            if bboxes.numel() == 0:
                return torch.zeros((0, 6), device=bboxes.device), torch.zeros((0,), dtype=torch.long, device=bboxes.device)

        # Standard Multiclass NMS Logic adapted for 1.x
        nms_cfg = cfg.get('nms', dict(type='nms_rotated', iou_threshold=0.1))
        
        # We handle multi-class NMS by iterating or expanding
        # For simplicity and robustness, we loop over classes (typical for RBox)
        
        dets_list = []
        labels_list = []
        
        num_classes = scores.shape[1]
        # Ignore background class (usually the last one)
        if self.custom_cls_channels:
             pass 
        else:
             num_classes = num_classes - 1 

        for i in range(num_classes):
            cls_scores = scores[:, i]
            valid_inds = cls_scores > score_thr
            if not valid_inds.any():
                continue
            
            _bboxes = bboxes[valid_inds]
            _scores = cls_scores[valid_inds]
            
            # Use batched_nms (handles rotated boxes if 'nms_rotated' is in cfg)
            # We pass class_id=0 for all to force NMS within this specific class loop
            dets, _ = batched_nms(
                _bboxes, 
                _scores, 
                torch.zeros_like(_scores), 
                nms_cfg)
            
            # Add class label
            labels = torch.full((dets.shape[0], ), i, dtype=torch.long, device=dets.device)
            dets_list.append(dets)
            labels_list.append(labels)
            
        if not dets_list:
            return torch.zeros((0, 6), device=bboxes.device), torch.zeros((0,), dtype=torch.long, device=bboxes.device)
            
        det_bboxes = torch.cat(dets_list)
        det_labels = torch.cat(labels_list)
        
        # Max per img limit
        max_per_img = cfg.get('max_per_img', 2000)
        if det_bboxes.shape[0] > max_per_img:
            _, keep = det_bboxes[:, 5].sort(descending=True)
            keep = keep[:max_per_img]
            det_bboxes = det_bboxes[keep]
            det_labels = det_labels[keep]
            
        return det_bboxes, det_labels