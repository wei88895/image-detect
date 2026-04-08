# Copyright (c) OpenMMLab. All rights reserved.
import copy
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models.detectors.base import BaseDetector
from mmdet.models.utils import unpack_gt_instances
from mmdet.structures import OptSampleList, SampleList
from mmdet.structures.bbox import get_box_tensor
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
from mmengine.logging import MMLogger, MessageHub
from mmengine.runner.checkpoint import load_checkpoint
from mmengine.structures import InstanceData
from torch import Tensor

from mmrotate.models.losses.self_distill_losses import (
    feature_l2_distill_loss, normalized_box_xywh,
    periodic_angle_embedding, sigmoid_kl_distill_loss,
    weighted_smooth_l1_distill_loss, weighted_vector_l2_loss,
    weighted_vector_smooth_l1_loss)
from mmrotate.registry import MODELS
from mmrotate.structures.bbox import (RotatedBoxes, filter_rboxes_inside,
                                      rotate_rboxes_keep_shape)


@MODELS.register_module()
class ReDetSelfDistillRE(BaseDetector):
    """ReDet wrapper with frozen teacher, trainable student, and C3 probe."""

    def __init__(self,
                 teacher_detector: Optional[ConfigType] = None,
                 student_detector: Optional[ConfigType] = None,
                 teacher_ckpt: Optional[str] = None,
                 student_ckpt: Optional[str] = None,
                 init_student_from_teacher: bool = True,
                 use_teacher_student_decouple: bool = True,
                 use_kd: bool = True,
                 use_re: bool = True,
                 probe_enabled: bool = True,
                 probe_source: str = 'neck_p3',
                 probe_detach_backbone: bool = True,
                 probe_neck: OptConfigType = None,
                 probe_head: OptConfigType = None,
                 probe_sup_weight: float = 1.0,
                 kd_cfg: Optional[dict] = None,
                 ratio_cfg: Optional[dict] = None,
                 re_consistency_cfg: Optional[dict] = None,
                 use_coupling: bool = False,
                 coupling_cfg: Optional[dict] = None,
                 teacher_stability_cfg: Optional[dict] = None,
                 algorithm_chain_cfg: Optional[dict] = None,
                 early_exit_cfg: Optional[dict] = None,
                 inference_branch: str = 'teacher',
                 ratio_gate_mode: str = 'gaussian',
                 re_target_branch: str = 'probe',
                 strict_re_semantics: bool = False,
                 re_zero_warn_patience: int = 3,
                 re_zero_warn_threshold: float = 1e-8,
                 enable_grad_diagnostics: bool = False,
                 enable_gate_diagnostics: bool = False,
                 enable_teacher_student_diagnostics: bool = False,
                 diagnostics_interval: int = 50,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None) -> None:
        if teacher_detector is None and student_detector is None:
            raise ValueError('At least one detector config must be provided.')
        super().__init__(
            data_preprocessor=data_preprocessor or
            copy.deepcopy((teacher_detector or student_detector).get(
                'data_preprocessor', None)),
            init_cfg=init_cfg)

        teacher_cfg = copy.deepcopy(
            teacher_detector if teacher_detector is not None else
            student_detector)
        student_cfg = copy.deepcopy(student_detector
                                    if student_detector is not None else
                                    teacher_detector)
        self._teacher_detector_cfg = copy.deepcopy(
            teacher_cfg) if use_teacher_student_decouple else None
        self.use_teacher_student_decouple = use_teacher_student_decouple
        self.use_kd = use_kd
        self.use_re = use_re
        self.teacher = MODELS.build(
            teacher_cfg) if self.use_teacher_student_decouple else None
        self.student = MODELS.build(student_cfg)

        self.teacher_ckpt = teacher_ckpt
        self.student_ckpt = student_ckpt
        self.init_student_from_teacher = init_student_from_teacher
        self.ratio_gate_mode = ratio_gate_mode.lower()
        self.probe_enabled = probe_enabled
        self.probe_source = probe_source
        self.probe_detach_backbone = probe_detach_backbone
        self.probe_sup_weight = probe_sup_weight
        self.inference_branch = inference_branch
        self.enable_grad_diagnostics = enable_grad_diagnostics
        self.enable_gate_diagnostics = enable_gate_diagnostics
        self.enable_teacher_student_diagnostics = \
            enable_teacher_student_diagnostics
        self.diagnostics_interval = max(int(diagnostics_interval), 1)
        self.re_target_branch = str(re_target_branch).lower()
        self.strict_re_semantics = bool(strict_re_semantics)
        self.re_zero_warn_patience = max(int(re_zero_warn_patience), 1)
        self.re_zero_warn_threshold = float(re_zero_warn_threshold)
        self._pending_diagnostics: Dict[str, Dict[str, Any]] = {}
        self._diagnostics_last_iter = -1
        self._re_zero_diag_streak = 0
        self._re_zero_warn_emitted = False
        if self.re_target_branch not in ('probe', 'student'):
            raise ValueError(
                f'Unsupported re_target_branch: {self.re_target_branch}')
        self.kd_cfg = self._merge_cfg(
            dict(
                temperature=2.0,
                gamma_cls=0.5,
                gamma_bbox=0.5,
                gamma_feat=0.1,
                reg_conf_thr=0.2,
                beta=1.0,
                feat_level=0,
                start_epoch=5,
                warmup_epochs=5), kd_cfg)
        self.ratio_cfg = self._merge_cfg(
            dict(
                ema_m=0.1,
                tau=0.5,
                margin=0.5,
                rho=0.2,
                eps=1e-6,
                gaussian_mu=0.0,
                gaussian_sigma=1.0), ratio_cfg)
        self.re_consistency_cfg = self._merge_cfg(
            dict(
                enabled=True,
                conf_thr=0.6,
                topM=20,
                kappa=0.25,
                eta=0.5,
                use_sym=False,
                min_bbox_size=2.0,
                loss_normalizer='none',
                scale_min=None,
                scale_max=None,
                start_epoch=10,
                warmup_epochs=5), re_consistency_cfg)
        self.use_coupling = bool(use_coupling)
        self.coupling_cfg = self._merge_cfg(
            dict(
                enabled=False,
                roi_stage=-1,
                hidden_dim=128,
                max_instances=128,
                min_aspect_ratio=1.0,
                aspect_ratio_kappa=1.0,
                aspect_ratio_a=4.0,
                aspect_ratio_r0=3.0,
                gate_tau=2.0,
                gate_floor=0.2,
                smooth_l1_beta=0.25,
                gamma_pa=1.0,
                gamma_ap=1.0,
                gamma_cons=0.5,
                start_epoch=10,
                warmup_epochs=5,
                scale_min=None,
                scale_max=None), coupling_cfg)
        self.use_coupling = bool(
            self.use_coupling or self.coupling_cfg.get('enabled', False))
        self.early_exit_cfg = self._merge_cfg(dict(enabled=False),
                                              early_exit_cfg)
        self.teacher_stability_cfg = self._merge_cfg(
            dict(
                enabled=False,
                bootstrap_mode='frozen_teacher',
                min_anchor_iter=0,
                proxy_ema_m=0.05,
                alignment_ema_m=0.1,
                alignment_no_aux_value=0.0,
                proxy_alignment_weight=0.25,
                proxy_gap_weight=0.25,
                proxy_drift_weight=0.25,
                proxy_volatility_weight=0.25,
                proxy_release_weight=0.0,
                downturn_margin=0.01,
                downturn_patience=10,
                release_enabled=True,
                release_base_momentum=0.999,
                release_alignment_weight=2.0,
                release_drift_weight=2.0,
                release_instability_weight=2.0,
                release_bias=0.0,
                release_gate_min=0.0,
                release_gate_max=1.0,
                release_gate_threshold=0.5,
                hybrid_kd=True,
                momentum_for_re=True,
                force_release_zero_on_anchor_iter=True,
                eps=1e-6), teacher_stability_cfg)
        self.algorithm_chain_cfg = self._merge_cfg(
            dict(
                enabled=False,
                strict=False,
                require_anchor_release_before_kd=True,
                require_kd_before_re=True,
                require_re_before_probe=True,
                require_probe_before_coupling=True),
            algorithm_chain_cfg)

        if self.teacher is not None and self.teacher_ckpt:
            load_checkpoint(
                self.teacher,
                self.teacher_ckpt,
                map_location='cpu',
                strict=False)
        if self.student_ckpt:
            load_checkpoint(
                self.student,
                self.student_ckpt,
                map_location='cpu',
                strict=False)
        elif self.teacher_ckpt and self.init_student_from_teacher:
            load_checkpoint(
                self.student,
                self.teacher_ckpt,
                map_location='cpu',
                strict=False)

        if self.teacher is not None:
            for param in self.teacher.parameters():
                param.requires_grad_(False)
            self.teacher.eval()
        self.teacher_stability_enabled = bool(
            self.teacher is not None and
            self.teacher_stability_cfg.get('enabled', False))
        self.teacher_release_enabled = bool(
            self.teacher_stability_enabled and
            self.teacher_stability_cfg.get('release_enabled', True))
        self._validate_algorithm_chain()
        self.teacher_momentum = None
        if self.teacher_stability_enabled:
            self.teacher_momentum = MODELS.build(
                copy.deepcopy(self._teacher_detector_cfg))
            self.teacher_momentum.load_state_dict(
                self.teacher.state_dict(), strict=False)
            for param in self.teacher_momentum.parameters():
                param.requires_grad_(False)
            self.teacher_momentum.eval()
        self._teacher_anchor_source: Optional[str] = \
            'bootstrap_teacher' if self.teacher is not None else None
        self._teacher_anchor_reason: Optional[str] = None
        self._teacher_anchor_pending_reason: Optional[str] = None

        self.register_buffer(
            'teacher_anchor_active',
            torch.tensor(False, dtype=torch.bool),
            persistent=True)
        self.register_buffer(
            'teacher_anchor_iter',
            torch.tensor(0, dtype=torch.long),
            persistent=True)
        self.register_buffer(
            'teacher_anchor_epoch',
            torch.tensor(0, dtype=torch.long),
            persistent=True)
        self.register_buffer(
            'teacher_anchor_triggered_last',
            torch.tensor(False, dtype=torch.bool),
            persistent=True)
        self.register_buffer(
            'teacher_anchor_pending',
            torch.tensor(False, dtype=torch.bool),
            persistent=True)
        self.register_buffer(
            'teacher_proxy_initialized',
            torch.tensor(False, dtype=torch.bool),
            persistent=True)
        self.register_buffer(
            'teacher_sup_loss_ema',
            torch.tensor(0.0),
            persistent=True)
        self.register_buffer(
            'teacher_quality_proxy',
            torch.tensor(0.0),
            persistent=True)
        self.register_buffer(
            'teacher_quality_proxy_ema',
            torch.tensor(0.0),
            persistent=True)
        self.register_buffer(
            'teacher_quality_proxy_best',
            torch.tensor(float('-inf')),
            persistent=True)
        self.register_buffer(
            'teacher_downturn_count',
            torch.tensor(0, dtype=torch.long),
            persistent=True)
        self.register_buffer(
            'teacher_release_gate',
            torch.tensor(0.0),
            persistent=True)
        self.register_buffer(
            'teacher_alignment_surrogate',
            torch.tensor(0.0),
            persistent=True)
        self.register_buffer(
            'teacher_alignment_observed',
            torch.tensor(0.0),
            persistent=True)
        self.register_buffer(
            'teacher_alignment_ema',
            torch.tensor(0.0),
            persistent=True)
        self.register_buffer(
            'teacher_alignment_initialized',
            torch.tensor(False, dtype=torch.bool),
            persistent=True)
        self.register_buffer(
            'teacher_alignment_sup_grad_norm',
            torch.tensor(0.0),
            persistent=True)
        self.register_buffer(
            'teacher_alignment_aux_grad_norm',
            torch.tensor(0.0),
            persistent=True)
        self.register_buffer(
            'teacher_instability',
            torch.tensor(0.0),
            persistent=True)
        self.register_buffer(
            'teacher_loss_volatility',
            torch.tensor(0.0),
            persistent=True)
        self.register_buffer(
            'teacher_drift',
            torch.tensor(0.0),
            persistent=True)
        self.register_buffer(
            'teacher_student_gap',
            torch.tensor(0.0),
            persistent=True)
        if not self.teacher_stability_enabled:
            self.teacher_quality_proxy_best.zero_()

        if self.probe_enabled:
            probe_neck_cfg = copy.deepcopy(probe_neck)
            probe_head_cfg = copy.deepcopy(probe_head)
            self.probe_neck = MODELS.build(probe_neck_cfg)
            self.probe_head = MODELS.build(probe_head_cfg)
            self.feat_align = nn.Identity()

        self.coupling_roi_pool = nn.AdaptiveAvgPool2d(1)
        self.coupling_pa_head = None
        self.coupling_ap_head = None
        self.coupling_feature_dim = 0
        if self.use_coupling:
            coupling_roi_head = getattr(self.student, 'roi_head', None)
            if coupling_roi_head is None or not hasattr(coupling_roi_head,
                                                        'bbox_roi_extractor'):
                raise ValueError(
                    'Coupling requires a student detector with bbox_roi_extractor.')
            roi_extractors = coupling_roi_head.bbox_roi_extractor
            if isinstance(roi_extractors, (list, tuple, nn.ModuleList)):
                roi_stage = int(self.coupling_cfg.get('roi_stage', -1))
                coupling_extractor = roi_extractors[roi_stage]
            else:
                coupling_extractor = roi_extractors
            self.coupling_feature_dim = int(
                getattr(coupling_extractor, 'out_channels', 256))
            hidden_dim = int(self.coupling_cfg.get('hidden_dim', 128))
            self.coupling_pa_head = nn.Sequential(
                nn.Linear(self.coupling_feature_dim + 4, hidden_dim),
                nn.ReLU(inplace=True), nn.Linear(hidden_dim, 2))
            self.coupling_ap_head = nn.Sequential(
                nn.Linear(self.coupling_feature_dim + 2, hidden_dim),
                nn.ReLU(inplace=True), nn.Linear(hidden_dim, 4))

        self.register_buffer(
            'ratio_mu',
            torch.tensor(float(self.ratio_cfg['gaussian_mu'])),
            persistent=True)
        self.register_buffer(
            'ratio_var',
            torch.tensor(float(self.ratio_cfg['gaussian_sigma'])**2),
            persistent=True)
        if self.use_re and self.re_target_branch == 'probe' and \
                not self.probe_enabled:
            self._handle_re_semantics_issue(
                "RE requested with re_target_branch='probe' but "
                'probe_enabled=False; RE will stay inactive.',
                fail=self.strict_re_semantics)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.teacher is not None:
            self.teacher.eval()
            for param in self.teacher.parameters():
                param.requires_grad_(False)
        if self.teacher_momentum is not None:
            self.teacher_momentum.eval()
            for param in self.teacher_momentum.parameters():
                param.requires_grad_(False)
        return self

    @staticmethod
    def _merge_cfg(default_cfg: dict, custom_cfg: Optional[dict]) -> dict:
        merged = copy.deepcopy(default_cfg)
        if custom_cfg is not None:
            merged.update(custom_cfg)
        return merged

    @staticmethod
    def _freeze_module(module: Optional[nn.Module]) -> None:
        if module is None:
            return
        module.eval()
        for param in module.parameters():
            param.requires_grad_(False)

    def _validate_algorithm_chain(self) -> None:
        issues = []
        if self.teacher_stability_enabled and \
                not self.use_teacher_student_decouple:
            issues.append(
                'anchor-release teacher stabilization requires '
                'use_teacher_student_decouple=True.')
        if self.use_kd and self.teacher is None:
            issues.append(
                'KD requires an explicit teacher; enable '
                'use_teacher_student_decouple and provide a teacher path.')
        if not self.algorithm_chain_cfg.get('enabled', False):
            if issues:
                raise ValueError(' '.join(issues))
            return

        if self.algorithm_chain_cfg.get(
                'require_anchor_release_before_kd', True) and self.use_kd and \
                not self.teacher_stability_enabled:
            issues.append(
                'Additive algorithm chain requires anchor-release before KD.')
        if self.algorithm_chain_cfg.get(
                'require_kd_before_re', True) and self.use_re and \
                not self.use_kd:
            issues.append(
                'Additive algorithm chain requires KD before RE.')
        if self.algorithm_chain_cfg.get(
                'require_re_before_probe', True) and self.probe_enabled and \
                not self.use_re:
            issues.append(
                'Additive algorithm chain requires RE before probe.')
        if self.algorithm_chain_cfg.get(
                'require_probe_before_coupling', True) and self.use_coupling \
                and not self.probe_enabled:
            issues.append(
                'Additive algorithm chain requires probe before coupling.')
        if issues and self.algorithm_chain_cfg.get('strict', False):
            raise ValueError(' '.join(issues))
        if issues:
            logger = MMLogger.get_current_instance()
            for issue in issues:
                logger.warning(issue)

    @staticmethod
    def _ema_update_module(target: nn.Module, source: nn.Module,
                           momentum: float) -> None:
        with torch.no_grad():
            target_params = dict(target.named_parameters())
            source_params = dict(source.named_parameters())
            for name, target_param in target_params.items():
                source_param = source_params.get(name, None)
                if source_param is None or target_param.shape != \
                        source_param.shape:
                    continue
                target_param.data.mul_(momentum).add_(
                    source_param.data, alpha=(1.0 - momentum))
            target_buffers = dict(target.named_buffers())
            source_buffers = dict(source.named_buffers())
            for name, target_buffer in target_buffers.items():
                source_buffer = source_buffers.get(name, None)
                if source_buffer is None or target_buffer.shape != \
                        source_buffer.shape:
                    continue
                if not target_buffer.dtype.is_floating_point:
                    target_buffer.data.copy_(source_buffer.data)
                    continue
                target_buffer.data.mul_(momentum).add_(
                    source_buffer.data, alpha=(1.0 - momentum))

    @staticmethod
    def _zero_loss(reference: Tensor) -> Tensor:
        return reference.new_zeros(())

    @staticmethod
    def _bool_to_int(value: bool) -> int:
        return 1 if value else 0

    @staticmethod
    def _prefix_losses(losses: Dict[str, Union[Tensor, List[Tensor]]],
                       prefix: str) -> Dict[str, Union[Tensor, List[Tensor]]]:
        prefixed = {}
        for key, value in losses.items():
            if key.startswith('loss_'):
                prefixed[f'loss_{prefix}_{key[5:]}'] = value
            else:
                prefixed[f'{prefix}_{key}'] = value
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
            total = next(self.student.parameters()).new_zeros(())
        return total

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

    @staticmethod
    def _current_logger() -> Optional[MMLogger]:
        try:
            return MMLogger.get_current_instance()
        except Exception:
            return None

    def _handle_re_semantics_issue(self,
                                   message: str,
                                   fail: bool = False) -> None:
        full_message = f'[RE semantics] {message}'
        logger = self._current_logger()
        if logger is not None:
            logger.warning(full_message)
        if fail:
            raise RuntimeError(full_message)
        warnings.warn(full_message, stacklevel=2)

    @staticmethod
    def _resolve_stop_epoch(stage_cfg: dict) -> Optional[int]:
        stop_epoch = stage_cfg.get('stop_epoch',
                                   stage_cfg.get('end_epoch', None))
        if stop_epoch is None:
            return None
        return int(stop_epoch)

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

        stop_epoch = self._resolve_stop_epoch(stage_cfg)
        if stop_epoch is None or current_epoch <= stop_epoch:
            return scale

        cooldown_epochs = max(int(stage_cfg.get('cooldown_epochs', 1)), 1)
        if cooldown_epochs == 1:
            return self.ratio_mu.new_zeros(())

        cooldown_progress = (current_epoch - stop_epoch) / cooldown_epochs
        cooldown_progress = min(max(cooldown_progress, 0.0), 1.0)
        return scale * (1.0 - cooldown_progress)

    def _apply_stage_scale_bounds(self, scale: Tensor, stage_cfg: dict) -> Tensor:
        min_scale = stage_cfg.get('scale_min', None)
        max_scale = stage_cfg.get('scale_max', None)
        if min_scale is None and max_scale is None:
            return scale
        lower = float(min_scale) if min_scale is not None else None
        upper = float(max_scale) if max_scale is not None else None
        if lower is not None and upper is not None:
            return scale.clamp(lower, upper)
        if lower is not None:
            return scale.clamp_min(lower)
        return scale.clamp_max(upper)

    def get_ablation_metadata(self) -> Dict[str, Union[bool, int, float, str,
                                                       None]]:
        """Expose key switches so hooks/scripts can export experiment metadata.

        Defaults preserve the original behavior. New ablation configs only
        toggle these switches instead of patching the training loop.
        """
        re_requested = bool(self.use_re)
        re_active, re_inactive_reason = self._runtime_re_status(
            has_aux_view=False)
        return dict(
            use_teacher_student_decouple=self.use_teacher_student_decouple,
            use_kd=self.use_kd,
            use_re=self.use_re,
            use_coupling=self.use_coupling,
            algorithm_chain_enabled=bool(
                self.algorithm_chain_cfg.get('enabled', False)),
            algorithm_chain_strict=bool(
                self.algorithm_chain_cfg.get('strict', False)),
            teacher_stability_enabled=self.teacher_stability_enabled,
            teacher_release_enabled=self.teacher_release_enabled,
            teacher_drift_control_mode='release_gate_only',
            teacher_explicit_drift_loss=False,
            teacher_anchor_active=bool(self.teacher_anchor_active.item()),
            teacher_anchor_iter=int(self.teacher_anchor_iter.item()),
            teacher_anchor_epoch=int(self.teacher_anchor_epoch.item()),
            teacher_anchor_source=self._teacher_anchor_source,
            teacher_anchor_reason=self._teacher_anchor_reason,
            teacher_release_gate=float(self.teacher_release_gate.item()),
            teacher_alignment_observed=float(
                self.teacher_alignment_observed.item()),
            teacher_alignment_ema=float(self.teacher_alignment_ema.item()),
            teacher_stability_bootstrap_mode=self.teacher_stability_cfg.get(
                'bootstrap_mode', 'frozen_teacher'),
            teacher_stability_min_anchor_iter=int(
                self.teacher_stability_cfg.get('min_anchor_iter', 0)),
            teacher_stability_downturn_margin=float(
                self.teacher_stability_cfg.get('downturn_margin', 0.01)),
            teacher_stability_downturn_patience=int(
                self.teacher_stability_cfg.get('downturn_patience', 10)),
            teacher_stability_release_base_momentum=float(
                self.teacher_stability_cfg.get(
                    'release_base_momentum', 0.999)),
            probe_enabled=self.probe_enabled,
            use_probe=self.probe_enabled,
            re_target_branch=self.re_target_branch,
            re_requested=re_requested,
            re_active=re_active,
            re_inactive_reason=re_inactive_reason,
            strict_re_semantics=self.strict_re_semantics,
            re_zero_warn_patience=self.re_zero_warn_patience,
            re_zero_warn_threshold=self.re_zero_warn_threshold,
            probe_source=self.probe_source,
            probe_detach_backbone=self.probe_detach_backbone,
            ratio_gate_mode=self.ratio_gate_mode,
            kd_start_epoch=int(self.kd_cfg.get('start_epoch', 1)),
            kd_stop_epoch=self._resolve_stop_epoch(self.kd_cfg),
            re_start_epoch=int(self.re_consistency_cfg.get('start_epoch', 1)),
            re_stop_epoch=self._resolve_stop_epoch(self.re_consistency_cfg),
            coupling_start_epoch=int(self.coupling_cfg.get('start_epoch', 1)),
            coupling_stop_epoch=self._resolve_stop_epoch(self.coupling_cfg),
            inference_branch=self.inference_branch,
            enable_grad_diagnostics=self.enable_grad_diagnostics,
            enable_gate_diagnostics=self.enable_gate_diagnostics,
            enable_teacher_student_diagnostics=
            self.enable_teacher_student_diagnostics,
            diagnostics_interval=self.diagnostics_interval)

    @staticmethod
    def _message_hub_iter() -> int:
        try:
            message_hub = MessageHub.get_current_instance()
            iteration = message_hub.get_info('iter')
        except Exception:
            iteration = 0
        if iteration is None:
            iteration = 0
        return int(iteration) + 1

    def diagnostics_enabled(self) -> bool:
        return any([
            self.enable_grad_diagnostics,
            self.enable_gate_diagnostics,
            self.enable_teacher_student_diagnostics,
        ])

    def get_diagnostics_metadata(self) -> Dict[str, Any]:
        recorded_objects = ['student']
        if self.teacher is not None:
            recorded_objects.append('teacher')
        if self.probe_enabled:
            recorded_objects.append('probe')
        if self.use_coupling:
            recorded_objects.extend(['coupling_pa', 'coupling_ap'])
        if self.enable_grad_diagnostics:
            recorded_objects.extend(
                ['g_sup', 'g_kd', 'g_re', 'g_coupling', 're_path'])
        if self.enable_gate_diagnostics:
            recorded_objects.append('ratio_gate')
        if self.enable_teacher_student_diagnostics:
            recorded_objects.extend(
                ['teacher_student_cls', 'teacher_student_bbox'])
        if self.teacher_stability_enabled:
            recorded_objects.extend(['teacher_anchor', 'teacher_momentum',
                                     'teacher_release'])
        re_requested = bool(self.use_re)
        re_active, re_inactive_reason = self._runtime_re_status(
            has_aux_view=False)
        return dict(
            enabled=self.diagnostics_enabled(),
            enable_grad_diagnostics=self.enable_grad_diagnostics,
            enable_gate_diagnostics=self.enable_gate_diagnostics,
            enable_teacher_student_diagnostics=
            self.enable_teacher_student_diagnostics,
            algorithm_chain_enabled=bool(
                self.algorithm_chain_cfg.get('enabled', False)),
            algorithm_chain_strict=bool(
                self.algorithm_chain_cfg.get('strict', False)),
            teacher_stability_enabled=self.teacher_stability_enabled,
            teacher_release_enabled=self.teacher_release_enabled,
            teacher_drift_control_mode='release_gate_only',
            diagnostics_interval=self.diagnostics_interval,
            use_re=self.use_re,
            probe_enabled=self.probe_enabled,
            re_target_branch=self.re_target_branch,
            re_requested=re_requested,
            re_active=re_active,
            re_inactive_reason=re_inactive_reason,
            strict_re_semantics=self.strict_re_semantics,
            re_zero_warn_patience=self.re_zero_warn_patience,
            re_zero_warn_threshold=self.re_zero_warn_threshold,
            teacher_anchor_source=self._teacher_anchor_source,
            recorded_objects=recorded_objects)

    def pop_diagnostics_rows(self) -> Dict[str, Dict[str, Any]]:
        payload = self._pending_diagnostics
        self._pending_diagnostics = {}
        return payload

    def _should_collect_diagnostics(self) -> bool:
        if not self.training or not self.diagnostics_enabled():
            return False
        iteration = self._message_hub_iter()
        if iteration <= 0:
            return False
        if self._diagnostics_last_iter == iteration:
            return False
        if (iteration - 1) % self.diagnostics_interval != 0:
            return False
        self._diagnostics_last_iter = iteration
        return True

    def _queue_diagnostic_row(self, name: str, payload: Dict[str, Any]) -> None:
        self._pending_diagnostics[name] = payload

    def _diagnostic_parameters(self) -> List[Tensor]:
        return [param for _, param in self._diagnostic_named_parameters()]

    def _diagnostic_named_parameters(self) -> List[Tuple[str, Tensor]]:
        named_params: List[Tuple[str, Tensor]] = [
            (f'student.{name}', param)
            for name, param in self.student.named_parameters()
            if param.requires_grad
        ]
        params = [
            (f'probe_neck.{name}', param)
            for name, param in getattr(self, 'probe_neck', nn.Identity()).named_parameters()
            if param.requires_grad
        ]
        if self.probe_enabled:
            named_params.extend(params)
            named_params.extend(
                (f'probe_head.{name}', param)
                for name, param in self.probe_head.named_parameters()
                if param.requires_grad)
        if self.use_coupling:
            named_params.extend(
                (f'coupling_pa_head.{name}', param)
                for name, param in self.coupling_pa_head.named_parameters()
                if param.requires_grad)
            named_params.extend(
                (f'coupling_ap_head.{name}', param)
                for name, param in self.coupling_ap_head.named_parameters()
                if param.requires_grad)
        return named_params

    def _teacher_alignment_named_parameters(self) -> List[Tuple[str, Tensor]]:
        named_params = [
            (f'student.{name}', param)
            for name, param in self.student.named_parameters()
            if param.requires_grad
        ]
        if self.use_coupling:
            named_params.extend(
                (f'coupling_pa_head.{name}', param)
                for name, param in self.coupling_pa_head.named_parameters()
                if param.requires_grad)
            named_params.extend(
                (f'coupling_ap_head.{name}', param)
                for name, param in self.coupling_ap_head.named_parameters()
                if param.requires_grad)
        return named_params

    @staticmethod
    def _grad_list(target: Tensor, params: List[Tensor]) -> Optional[List[Tensor]]:
        if not params or target is None or not target.requires_grad:
            return None
        grads = torch.autograd.grad(
            target,
            params,
            retain_graph=True,
            allow_unused=True)
        if not any(grad is not None for grad in grads):
            return None
        return list(grads)

    @staticmethod
    def _grad_norm(grads: Optional[List[Tensor]]) -> Optional[float]:
        if grads is None:
            return None
        norm_sq = None
        for grad in grads:
            if grad is None:
                continue
            current = grad.detach().pow(2).sum()
            norm_sq = current if norm_sq is None else norm_sq + current
        if norm_sq is None:
            return None
        return float(torch.sqrt(norm_sq).item())

    @staticmethod
    def _grad_cosine(grads_a: Optional[List[Tensor]],
                     grads_b: Optional[List[Tensor]]) -> Optional[float]:
        if grads_a is None or grads_b is None:
            return None
        dot = None
        norm_a_sq = None
        norm_b_sq = None
        for grad_a, grad_b in zip(grads_a, grads_b):
            if grad_a is not None:
                current_a = grad_a.detach().pow(2).sum()
                norm_a_sq = current_a if norm_a_sq is None else \
                    norm_a_sq + current_a
            if grad_b is not None:
                current_b = grad_b.detach().pow(2).sum()
                norm_b_sq = current_b if norm_b_sq is None else \
                    norm_b_sq + current_b
            if grad_a is None or grad_b is None:
                continue
            current_dot = (grad_a.detach() * grad_b.detach()).sum()
            dot = current_dot if dot is None else dot + current_dot
        if dot is None or norm_a_sq is None or norm_b_sq is None:
            return None
        denom = torch.sqrt(norm_a_sq) * torch.sqrt(norm_b_sq)
        if float(denom.item()) <= 0:
            return None
        return float((dot / denom).item())

    @staticmethod
    def _parameter_group_name(param_name: str) -> str:
        if param_name.startswith('student.backbone.'):
            return 'student_backbone'
        if param_name.startswith('student.neck.'):
            return 'student_neck'
        if param_name.startswith('student.rpn_head.'):
            return 'student_rpn'
        if param_name.startswith('student.roi_head.'):
            return 'student_roi'
        if param_name.startswith('coupling_pa_head.'):
            return 'coupling_pa_head'
        if param_name.startswith('coupling_ap_head.'):
            return 'coupling_ap_head'
        if param_name.startswith('probe_neck.'):
            return 'probe_neck'
        if param_name.startswith('probe_head.'):
            return 'probe_head'
        return 'student_other'

    def _grad_group_summary(self,
                            grads: Optional[List[Tensor]],
                            named_params: List[Tuple[str, Tensor]],
                            prefix: str) -> Dict[str, Any]:
        groups = (
            'student_backbone',
            'student_neck',
            'student_rpn',
            'student_roi',
            'coupling_pa_head',
            'coupling_ap_head',
            'student_other',
            'probe_neck',
            'probe_head',
        )
        payload: Dict[str, Any] = {}
        for group_name in groups:
            payload[f'{prefix}_{group_name}_norm'] = None
            payload[f'{prefix}_{group_name}_share'] = None
        payload[f'{prefix}_param_count'] = 0
        payload[f'{prefix}_module_count'] = 0
        payload[f'{prefix}_modules'] = ''
        if grads is None:
            if prefix == 'g_re':
                payload.update(
                    re_grad_student_backbone_norm=None,
                    re_grad_student_neck_norm=None,
                    re_grad_student_rpn_norm=None,
                    re_grad_student_roi_norm=None,
                    re_grad_probe_neck_norm=None,
                    re_grad_probe_head_norm=None,
                    re_grad_student_other_norm=None,
                    re_grad_param_count=0,
                    re_grad_module_count=0,
                    re_grad_modules='')
            return payload

        group_norm_sq: Dict[str, Tensor] = {}
        active_groups = set()
        active_param_count = 0
        for (name, _), grad in zip(named_params, grads):
            if grad is None:
                continue
            active_param_count += 1
            group_name = self._parameter_group_name(name)
            active_groups.add(group_name)
            current = grad.detach().pow(2).sum()
            group_norm_sq[group_name] = current if group_name not in group_norm_sq \
                else group_norm_sq[group_name] + current

        total_norm_sq = None
        for tensor in group_norm_sq.values():
            total_norm_sq = tensor if total_norm_sq is None else total_norm_sq + tensor
        for group_name in groups:
            tensor = group_norm_sq.get(group_name)
            norm_key = f'{prefix}_{group_name}_norm'
            share_key = f'{prefix}_{group_name}_share'
            if tensor is None:
                payload[norm_key] = 0.0 if total_norm_sq is not None else None
                payload[share_key] = 0.0 if total_norm_sq is not None else None
                continue
            group_norm = float(torch.sqrt(tensor).item())
            payload[norm_key] = group_norm
            if total_norm_sq is None or float(total_norm_sq.item()) <= 0:
                payload[share_key] = 0.0
            else:
                payload[share_key] = float((tensor / total_norm_sq).item())

        payload[f'{prefix}_param_count'] = active_param_count
        payload[f'{prefix}_module_count'] = len(active_groups)
        payload[f'{prefix}_modules'] = '|'.join(sorted(active_groups))
        if prefix == 'g_re':
            payload.update(
                re_grad_student_backbone_norm=payload['g_re_student_backbone_norm'],
                re_grad_student_neck_norm=payload['g_re_student_neck_norm'],
                re_grad_student_rpn_norm=payload['g_re_student_rpn_norm'],
                re_grad_student_roi_norm=payload['g_re_student_roi_norm'],
                re_grad_probe_neck_norm=payload['g_re_probe_neck_norm'],
                re_grad_probe_head_norm=payload['g_re_probe_head_norm'],
                re_grad_student_other_norm=payload['g_re_student_other_norm'],
                re_grad_param_count=payload['g_re_param_count'],
                re_grad_module_count=payload['g_re_module_count'],
                re_grad_modules=payload['g_re_modules'])
        return payload

    def _update_teacher_alignment_state(self, sup_total: Tensor,
                                        aux_total: Tensor) -> Optional[float]:
        if not self._teacher_stability_active():
            return None
        named_params = self._teacher_alignment_named_parameters()
        params = [param for _, param in named_params]
        no_aux_value = float(
            self.teacher_stability_cfg.get('alignment_no_aux_value', 0.0))
        observed = no_aux_value
        sup_norm = None
        aux_norm = None
        if params and sup_total is not None and sup_total.requires_grad:
            g_sup = self._grad_list(sup_total, params)
            g_aux = self._grad_list(aux_total, params) if (
                aux_total is not None and aux_total.requires_grad) else None
            sup_norm = self._grad_norm(g_sup)
            aux_norm = self._grad_norm(g_aux)
            cosine = self._grad_cosine(g_sup, g_aux)
            if cosine is not None:
                observed = cosine
        ema_m = float(
            self.teacher_stability_cfg.get(
                'alignment_ema_m',
                self.teacher_stability_cfg.get('proxy_ema_m', 0.05)))
        if not bool(self.teacher_alignment_initialized.item()):
            self.teacher_alignment_initialized.fill_(True)
            alignment_ema = observed
        else:
            alignment_ema = (1.0 - ema_m) * float(
                self.teacher_alignment_ema.item()) + ema_m * observed
        self.teacher_alignment_observed.fill_(float(observed))
        self.teacher_alignment_ema.fill_(float(alignment_ema))
        self.teacher_alignment_surrogate.fill_(float(alignment_ema))
        self.teacher_alignment_sup_grad_norm.fill_(float(sup_norm or 0.0))
        self.teacher_alignment_aux_grad_norm.fill_(float(aux_norm or 0.0))
        return float(observed)

    @staticmethod
    def _tensor_stats(value: Tensor) -> Dict[str, float]:
        flat = value.detach().reshape(-1).float()
        if flat.numel() == 0:
            return dict(gate_mean=0.0, gate_std=0.0, gate_min=0.0, gate_max=0.0)
        return dict(
            gate_mean=float(flat.mean().item()),
            gate_std=float(flat.std(unbiased=False).item())
            if flat.numel() > 1 else 0.0,
            gate_min=float(flat.min().item()),
            gate_max=float(flat.max().item()))

    @staticmethod
    def _mean_abs_gap(tensors_a, tensors_b,
                      apply_sigmoid: bool = False,
                      angle_only: bool = False) -> Optional[float]:
        values = []
        for tensor_a, tensor_b in zip(tensors_a, tensors_b):
            if tensor_a is None or tensor_b is None:
                continue
            current_a = tensor_a.detach()
            current_b = tensor_b.detach()
            if apply_sigmoid:
                current_a = torch.sigmoid(current_a)
                current_b = torch.sigmoid(current_b)
            if angle_only:
                if current_a.dim() < 2 or current_a.size(1) < 5 or \
                        current_a.size(1) % 5 != 0:
                    continue
                current_a = current_a[:, 4::5, ...]
                current_b = current_b[:, 4::5, ...]
            values.append((current_a - current_b).abs().mean())
        if not values:
            return None
        return float(torch.stack(values).mean().item())

    def _feature_discrepancy(self, teacher_feats: Optional[Tuple[Tensor, ...]],
                             student_feats: Optional[Tuple[Tensor, ...]]
                             ) -> Optional[float]:
        if teacher_feats is None or student_feats is None:
            return None
        feat_level = min(self.kd_cfg['feat_level'],
                         len(student_feats) - 1, len(teacher_feats) - 1)
        teacher_feat = teacher_feats[feat_level].detach()
        student_feat = student_feats[feat_level].detach()
        return float((student_feat - teacher_feat).pow(2).mean().sqrt().item())

    def _teacher_stability_active(self) -> bool:
        return bool(self.teacher_stability_enabled and self.teacher is not None)

    def _sync_teacher_release_before_loss(self) -> None:
        if not self._teacher_stability_active():
            return
        if self.teacher_momentum is None or not bool(
                self.teacher_anchor_active.item()):
            return
        if not self.teacher_release_enabled:
            return
        gate_value = float(self.teacher_release_gate.item())
        if gate_value <= 0:
            return
        base_momentum = float(
            self.teacher_stability_cfg.get('release_base_momentum', 0.999))
        effective_momentum = 1.0 - gate_value * (1.0 - base_momentum)
        self._ema_update_module(self.teacher_momentum, self.student,
                                effective_momentum)
        self._freeze_module(self.teacher_momentum)

    def _apply_pending_anchor_teacher(self) -> bool:
        if not self._teacher_stability_active():
            return False
        if not bool(self.teacher_anchor_pending.item()):
            return False
        reason = self._teacher_anchor_pending_reason or 'reliable_downturn'
        self.teacher_anchor_pending.fill_(False)
        self._teacher_anchor_pending_reason = None
        return self._snapshot_anchor_teacher(reason)

    def _snapshot_anchor_teacher(self, reason: str) -> bool:
        if not self._teacher_stability_active():
            return False
        if bool(self.teacher_anchor_active.item()):
            return False
        self.teacher.load_state_dict(self.student.state_dict(), strict=False)
        self._freeze_module(self.teacher)
        if self.teacher_momentum is not None:
            self.teacher_momentum.load_state_dict(
                self.teacher.state_dict(), strict=False)
            self._freeze_module(self.teacher_momentum)
        self.teacher_anchor_active.fill_(True)
        self.teacher_anchor_iter.fill_(self._message_hub_iter())
        self.teacher_anchor_epoch.fill_(self._message_hub_epoch())
        self.teacher_anchor_triggered_last.fill_(True)
        self.teacher_release_gate.zero_()
        self._teacher_anchor_source = 'student_snapshot'
        self._teacher_anchor_reason = reason
        return True

    def _update_teacher_quality_proxy(self, sup_total: Tensor,
                                      teacher_student_gap: Optional[float],
                                      teacher_drift: Optional[float] = None
                                      ) -> bool:
        if not self._teacher_stability_active():
            return False
        gap_value = float(teacher_student_gap or 0.0)
        drift_value = float(teacher_drift or 0.0)
        alignment_value = float(self.teacher_alignment_ema.item())
        eps = float(self.teacher_stability_cfg.get('eps', 1e-6))
        ema_m = float(self.teacher_stability_cfg.get('proxy_ema_m', 0.05))
        sup_value = float(sup_total.detach().item())
        if not bool(self.teacher_proxy_initialized.item()):
            self.teacher_proxy_initialized.fill_(True)
            self.teacher_sup_loss_ema.fill_(sup_value)
            proxy = (
                -sup_value
                + float(
                    self.teacher_stability_cfg.get(
                        'proxy_alignment_weight', 0.25)) * alignment_value
                - float(self.teacher_stability_cfg.get('proxy_gap_weight', 0.25))
                * gap_value
                - float(
                    self.teacher_stability_cfg.get('proxy_drift_weight', 0.25))
                * drift_value
            )
            self.teacher_quality_proxy.fill_(proxy)
            self.teacher_quality_proxy_ema.fill_(proxy)
            self.teacher_quality_proxy_best.fill_(proxy)
            self.teacher_downturn_count.zero_()
            return False

        previous_sup_ema = float(self.teacher_sup_loss_ema.item())
        sup_ema = (1.0 - ema_m) * previous_sup_ema + ema_m * sup_value
        volatility = abs(sup_value - sup_ema) / max(abs(sup_ema), eps)
        release_value = float(self.teacher_release_gate.item())
        proxy = (
            -sup_value
            + float(
                self.teacher_stability_cfg.get('proxy_alignment_weight', 0.25))
            * alignment_value
            - float(self.teacher_stability_cfg.get('proxy_gap_weight', 0.25))
            * gap_value
            - float(
                self.teacher_stability_cfg.get('proxy_drift_weight', 0.25))
            * drift_value
            - float(
                self.teacher_stability_cfg.get('proxy_volatility_weight', 0.25))
            * volatility
            + float(
                self.teacher_stability_cfg.get('proxy_release_weight', 0.0))
            * release_value)
        proxy_ema = (1.0 - ema_m) * float(
            self.teacher_quality_proxy_ema.item()) + ema_m * proxy

        self.teacher_sup_loss_ema.fill_(sup_ema)
        self.teacher_loss_volatility.fill_(volatility)
        self.teacher_quality_proxy.fill_(proxy)
        self.teacher_quality_proxy_ema.fill_(proxy_ema)

        if bool(self.teacher_anchor_active.item()):
            return False

        current_iter = self._message_hub_iter()
        min_anchor_iter = max(
            int(self.teacher_stability_cfg.get('min_anchor_iter', 0)), 0)
        if current_iter < min_anchor_iter:
            return False

        best_value = float(self.teacher_quality_proxy_best.item())
        downturn_margin = float(
            self.teacher_stability_cfg.get('downturn_margin', 0.01))
        if proxy_ema > best_value:
            self.teacher_quality_proxy_best.fill_(proxy_ema)
            self.teacher_downturn_count.zero_()
            return False
        if proxy_ema < best_value - downturn_margin:
            self.teacher_downturn_count.add_(1)
        else:
            self.teacher_downturn_count.zero_()

        downturn_patience = max(
            int(self.teacher_stability_cfg.get('downturn_patience', 10)), 1)
        if int(self.teacher_downturn_count.item()) < downturn_patience:
            return False
        self.teacher_anchor_pending.fill_(True)
        self.teacher_anchor_triggered_last.fill_(True)
        self._teacher_anchor_pending_reason = 'reliable_downturn'
        return True

    def _compute_teacher_release_gate(self, sup_total: Tensor,
                                      teacher_student_gap: Optional[float],
                                      teacher_drift: Optional[float],
                                      anchor_triggered: bool = False) -> Tensor:
        gate = sup_total.detach().new_zeros(())
        if not self._teacher_stability_active():
            self.teacher_release_gate.zero_()
            return gate

        gap_value = float(teacher_student_gap or 0.0)
        drift_value = float(teacher_drift or 0.0)
        self.teacher_student_gap.fill_(gap_value)
        self.teacher_drift.fill_(drift_value)

        if not bool(self.teacher_anchor_active.item()) or \
                self.teacher_momentum is None or not self.teacher_release_enabled:
            self.teacher_release_gate.zero_()
            self.teacher_instability.zero_()
            return gate

        if anchor_triggered and bool(
                self.teacher_stability_cfg.get(
                    'force_release_zero_on_anchor_iter', True)):
            self.teacher_release_gate.zero_()
            self.teacher_instability.zero_()
            return gate

        eps = float(self.teacher_stability_cfg.get('eps', 1e-6))
        sup_value = float(sup_total.detach().item())
        sup_ema = float(self.teacher_sup_loss_ema.item())
        volatility = abs(sup_value - sup_ema) / max(abs(sup_ema), eps)
        alignment = float(self.teacher_alignment_ema.item())
        instability = volatility + gap_value
        logits = (
            float(self.teacher_stability_cfg.get(
                'release_alignment_weight', 2.0)) * alignment
            - float(self.teacher_stability_cfg.get(
                'release_drift_weight', 2.0)) * drift_value
            - float(self.teacher_stability_cfg.get(
                'release_instability_weight', 2.0)) * instability
            + float(self.teacher_stability_cfg.get('release_bias', 0.0)))
        gate = torch.sigmoid(sup_total.detach().new_tensor(logits))
        gate = gate.clamp(
            min=float(self.teacher_stability_cfg.get('release_gate_min', 0.0)),
            max=float(self.teacher_stability_cfg.get('release_gate_max', 1.0)))
        self.teacher_alignment_surrogate.fill_(alignment)
        self.teacher_instability.fill_(instability)
        self.teacher_loss_volatility.fill_(volatility)
        self.teacher_release_gate.copy_(gate.detach())
        return gate

    def _kd_teacher_mix_weights(self, release_gate: Tensor) -> Tuple[float, float]:
        if not self._teacher_stability_active():
            return 1.0, 0.0
        if self.teacher_momentum is None or not bool(
                self.teacher_anchor_active.item()):
            return 1.0, 0.0
        if not bool(self.teacher_stability_cfg.get('hybrid_kd', True)):
            return 1.0, 0.0
        gate_value = float(release_gate.detach().item())
        return max(0.0, 1.0 - gate_value), max(0.0, gate_value)

    def _select_re_teacher(self, release_gate: Tensor) -> Optional[nn.Module]:
        if self.teacher is None:
            return None
        if not self._teacher_stability_active():
            return self.teacher
        if self.teacher_momentum is None or not bool(
                self.teacher_anchor_active.item()):
            return self.teacher
        if not bool(self.teacher_stability_cfg.get('momentum_for_re', True)):
            return self.teacher
        threshold = float(
            self.teacher_stability_cfg.get('release_gate_threshold', 0.5))
        if float(release_gate.detach().item()) >= threshold:
            return self.teacher_momentum
        return self.teacher

    def _runtime_re_status(self,
                           has_aux_view: bool) -> Tuple[bool, Optional[str]]:
        if not self.use_re:
            return False, 'not_requested'
        if not self.re_consistency_cfg['enabled']:
            return False, 're_cfg_disabled'
        if self.re_target_branch == 'probe' and not self.probe_enabled:
            return False, 'probe_disabled'
        if has_aux_view is False:
            return True, None
        if not has_aux_view:
            return False, 'missing_aux_view'
        return True, None

    def _collect_gradient_diagnostics(self, sup_total: Tensor,
                                      kd_pre_gate: Tensor,
                                      kd_effective: Tensor,
                                      re_pre_gate: Tensor,
                                      re_effective: Tensor,
                                      coupling_pre_gate: Tensor,
                                      coupling_effective: Tensor,
                                      re_payload: Dict[str, Any]) -> None:
        named_params = self._diagnostic_named_parameters()
        params = [param for _, param in named_params]
        g_sup = self._grad_list(sup_total, params)
        g_kd = self._grad_list(kd_effective, params)
        g_re = self._grad_list(re_effective, params)
        g_coupling = self._grad_list(coupling_effective, params)
        g_kd_pre = self._grad_list(kd_pre_gate, params)
        g_re_pre = self._grad_list(re_pre_gate, params)
        g_coupling_pre = self._grad_list(coupling_pre_gate, params)
        g_aux_pre = self._grad_list(
            kd_pre_gate + re_pre_gate + coupling_pre_gate, params)
        g_aux_post = self._grad_list(
            kd_effective + re_effective + coupling_effective, params)
        payload = dict(
            g_sup_norm=self._grad_norm(g_sup),
            g_kd_norm=self._grad_norm(g_kd),
            g_re_norm=self._grad_norm(g_re),
            g_coupling_norm=self._grad_norm(g_coupling),
            cos_g_sup_g_kd=self._grad_cosine(g_sup, g_kd),
            cos_g_sup_g_re=self._grad_cosine(g_sup, g_re),
            cos_g_sup_g_coupling=self._grad_cosine(g_sup, g_coupling),
            cos_g_kd_g_re=self._grad_cosine(g_kd, g_re),
            cos_g_kd_g_coupling=self._grad_cosine(g_kd, g_coupling),
            cos_g_re_g_coupling=self._grad_cosine(g_re, g_coupling),
            g_kd_pre_gate_norm=self._grad_norm(g_kd_pre),
            g_re_pre_gate_norm=self._grad_norm(g_re_pre),
            g_coupling_pre_gate_norm=self._grad_norm(g_coupling_pre),
            g_kd_post_gate_norm=self._grad_norm(g_kd),
            g_re_post_gate_norm=self._grad_norm(g_re),
            g_coupling_post_gate_norm=self._grad_norm(g_coupling),
            g_aux_pre_gate_norm=self._grad_norm(g_aux_pre),
            g_aux_post_gate_norm=self._grad_norm(g_aux_post))
        payload.update(re_payload)
        payload.update(self._grad_group_summary(g_sup, named_params, 'g_sup'))
        payload.update(self._grad_group_summary(g_kd, named_params, 'g_kd'))
        payload.update(self._grad_group_summary(g_re, named_params, 'g_re'))
        payload.update(
            self._grad_group_summary(g_coupling, named_params, 'g_coupling'))
        self._queue_diagnostic_row('gradient', payload)

    def _collect_gate_diagnostics(self, ratio_weight: Tensor, ratio_raw: Tensor,
                                  ratio_z: Tensor, kd_scale: Tensor,
                                  re_scale: Tensor,
                                  coupling_scale: Tensor,
                                  ratio_active: bool,
                                  aux_pre_gate_value: float,
                                  aux_post_gate_value: float) -> None:
        payload = self._tensor_stats(ratio_weight)
        payload.update(
            ratio_raw=float(ratio_raw.detach().item()),
            ratio_z=float(ratio_z.detach().item()),
            kd_scale=float(kd_scale.detach().item()),
            re_scale=float(re_scale.detach().item()),
            coupling_scale=float(coupling_scale.detach().item()),
            aux_pre_gate_value=aux_pre_gate_value,
            aux_post_gate_value=aux_post_gate_value,
            gate_active=bool(ratio_active),
            gate_mode=self.ratio_gate_mode)
        self._queue_diagnostic_row('gate', payload)

    def _collect_teacher_student_diagnostics(
            self,
            batch_inputs: Tensor,
            batch_data_samples: SampleList,
            teacher_rpn_outs,
            student_rpn_outs,
            teacher_neck_feats: Optional[Tuple[Tensor, ...]],
            student_neck_feats: Optional[Tuple[Tensor, ...]]) -> None:
        cls_discrepancy = None
        bbox_discrepancy = None
        angle_discrepancy = None
        rotated_view_discrepancy = None

        if teacher_rpn_outs is not None and student_rpn_outs is not None:
            cls_discrepancy = self._mean_abs_gap(
                teacher_rpn_outs[0], student_rpn_outs[0], apply_sigmoid=True)
            bbox_discrepancy = self._mean_abs_gap(
                teacher_rpn_outs[1], student_rpn_outs[1])
            angle_discrepancy = self._mean_abs_gap(
                teacher_rpn_outs[1], student_rpn_outs[1], angle_only=True)

        if self.teacher is not None and all(
                hasattr(sample, 'img_phi') for sample in batch_data_samples):
            with torch.no_grad():
                batch_inputs_phi = self._prepare_auxiliary_inputs(
                    batch_inputs, batch_data_samples)
                _, teacher_neck_phi = self._extract_detector_feats(
                    self.teacher, batch_inputs_phi)
                _, student_neck_phi = self._extract_detector_feats(
                    self.student, batch_inputs_phi)
                teacher_rpn_phi = self.teacher.rpn_head(teacher_neck_phi)
                student_rpn_phi = self.student.rpn_head(student_neck_phi)
            phi_cls_gap = self._mean_abs_gap(
                teacher_rpn_phi[0], student_rpn_phi[0], apply_sigmoid=True)
            phi_bbox_gap = self._mean_abs_gap(
                teacher_rpn_phi[1], student_rpn_phi[1])
            phi_terms = [
                value for value in (phi_cls_gap, phi_bbox_gap)
                if value is not None
            ]
            if phi_terms:
                rotated_view_discrepancy = float(
                    sum(phi_terms) / len(phi_terms))

        self._queue_diagnostic_row(
            'teacher_student',
            dict(
                cls_discrepancy=cls_discrepancy,
                bbox_discrepancy=bbox_discrepancy,
                angle_discrepancy=angle_discrepancy,
                feature_discrepancy=self._feature_discrepancy(
                    teacher_neck_feats, student_neck_feats),
                rotated_view_discrepancy=rotated_view_discrepancy))

    def _collect_teacher_stability_diagnostics(self,
                                               release_gate: Tensor,
                                               anchor_triggered: bool,
                                               anchor_pending_applied: bool,
                                               re_teacher_role: str,
                                               kd_anchor_weight: float,
                                               kd_momentum_weight: float) -> None:
        if not self._teacher_stability_active():
            return
        self._queue_diagnostic_row(
            'teacher_stability',
            dict(
                teacher_anchor_active=bool(self.teacher_anchor_active.item()),
                teacher_anchor_pending_applied=bool(anchor_pending_applied),
                teacher_anchor_triggered=bool(anchor_triggered),
                teacher_anchor_iter=int(self.teacher_anchor_iter.item()),
                teacher_anchor_epoch=int(self.teacher_anchor_epoch.item()),
                teacher_anchor_source=self._teacher_anchor_source,
                teacher_anchor_reason=self._teacher_anchor_reason,
                teacher_quality_proxy=float(self.teacher_quality_proxy.item()),
                teacher_quality_proxy_ema=float(
                    self.teacher_quality_proxy_ema.item()),
                teacher_quality_proxy_best=float(
                    self.teacher_quality_proxy_best.item()),
                teacher_downturn_count=int(self.teacher_downturn_count.item()),
                teacher_release_enabled=bool(self.teacher_release_enabled),
                teacher_release_gate=float(release_gate.detach().item()),
                teacher_alignment_observed=float(
                    self.teacher_alignment_observed.item()),
                teacher_alignment_ema=float(self.teacher_alignment_ema.item()),
                teacher_alignment_surrogate=float(
                    self.teacher_alignment_surrogate.item()),
                teacher_alignment_sup_grad_norm=float(
                    self.teacher_alignment_sup_grad_norm.item()),
                teacher_alignment_aux_grad_norm=float(
                    self.teacher_alignment_aux_grad_norm.item()),
                teacher_instability=float(self.teacher_instability.item()),
                teacher_loss_volatility=float(
                    self.teacher_loss_volatility.item()),
                teacher_student_gap=float(self.teacher_student_gap.item()),
                teacher_drift=float(self.teacher_drift.item()),
                teacher_kd_anchor_weight=float(kd_anchor_weight),
                teacher_kd_momentum_weight=float(kd_momentum_weight),
                teacher_kd_momentum_active=bool(kd_momentum_weight > 1e-12),
                teacher_re_teacher_role=re_teacher_role))

    @staticmethod
    def _maybe_tensor(feat) -> Tensor:
        return feat.tensor if hasattr(feat, 'tensor') else feat

    def _extract_detector_feats(self, detector,
                                batch_inputs: Tensor) -> Tuple[Tuple, Tuple]:
        backbone_feats = detector.backbone(batch_inputs)
        neck_feats = detector.neck(backbone_feats) if detector.with_neck \
            else backbone_feats
        return backbone_feats, neck_feats

    def extract_feat(self, batch_inputs: Tensor) -> Tuple[Tensor, ...]:
        return self.student.extract_feat(batch_inputs)

    def _extract_probe_feats(self, backbone_feats: Tuple,
                             neck_feats: Tuple[Tensor, ...]) -> Tuple[Tensor]:
        if self.probe_source == 'neck_p3':
            source = neck_feats[0]
        elif self.probe_source == 'backbone_c3':
            source = self._maybe_tensor(backbone_feats[2])
        else:
            raise ValueError(f'Unsupported probe_source: {self.probe_source}')
        if self.probe_detach_backbone:
            source = source.detach()
        return self.probe_neck(source)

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

    def _compute_rpn_kd_losses(self,
                               teacher_outs,
                               student_outs,
                               batch_img_metas: List[dict],
                               batch_inputs: Tensor) -> Dict[str, Tensor]:
        cls_scores_t, bbox_preds_t = teacher_outs
        cls_scores_s, bbox_preds_s = student_outs
        temperature = self.kd_cfg['temperature']
        reg_conf_thr = self.kd_cfg['reg_conf_thr']
        beta = self.kd_cfg['beta']

        cls_losses = []
        bbox_losses = []
        featmap_sizes = [feat.shape[-2:] for feat in cls_scores_s]
        mlvl_anchors = self.student.rpn_head.prior_generator.grid_priors(
            featmap_sizes,
            dtype=bbox_preds_s[0].dtype,
            device=bbox_preds_s[0].device)

        for level_idx, (t_cls, s_cls, t_bbox,
                        s_bbox) in enumerate(zip(cls_scores_t, cls_scores_s,
                                                 bbox_preds_t, bbox_preds_s)):
            t_cls = t_cls.detach().permute(0, 2, 3, 1).reshape(
                t_cls.size(0), -1, self.student.rpn_head.cls_out_channels)
            s_cls = s_cls.permute(0, 2, 3, 1).reshape(
                s_cls.size(0), -1, self.student.rpn_head.cls_out_channels)
            teacher_prob = torch.sigmoid(t_cls / temperature)
            cls_weight = teacher_prob.max(dim=-1).values.detach().reshape(-1)
            cls_losses.append(
                sigmoid_kl_distill_loss(
                    s_cls.reshape(-1, s_cls.size(-1)),
                    t_cls.reshape(-1, t_cls.size(-1)),
                    temperature=temperature,
                    weight=cls_weight))

            priors = get_box_tensor(mlvl_anchors[level_idx]).reshape(-1, 4)
            t_bbox = t_bbox.detach().permute(0, 2, 3, 1).reshape(
                t_bbox.size(0), -1, self.student.rpn_head.bbox_coder.encode_size)
            s_bbox = s_bbox.permute(0, 2, 3, 1).reshape(
                s_bbox.size(0), -1, self.student.rpn_head.bbox_coder.encode_size)

            for img_id in range(t_bbox.size(0)):
                anchor_weight = teacher_prob[img_id].max(dim=-1).values.detach()
                reg_mask = anchor_weight > reg_conf_thr
                if not reg_mask.any():
                    continue
                max_shape = batch_img_metas[img_id]['img_shape']
                teacher_boxes = get_box_tensor(
                    self.teacher.rpn_head.bbox_coder.decode(
                        priors, t_bbox[img_id], max_shape=max_shape))
                student_boxes = get_box_tensor(
                    self.student.rpn_head.bbox_coder.decode(
                        priors, s_bbox[img_id], max_shape=max_shape))
                bbox_losses.append(
                    weighted_smooth_l1_distill_loss(
                        student_boxes[reg_mask],
                        teacher_boxes[reg_mask],
                        weight=anchor_weight[reg_mask],
                        beta=beta))

        zero = self._zero_loss(batch_inputs)
        return dict(
            kd_cls=torch.stack(cls_losses).mean() if cls_losses else zero,
            kd_bbox=torch.stack(bbox_losses).mean() if bbox_losses else zero)

    def _compute_feature_kd_loss(self, teacher_feats: Tuple[Tensor, ...],
                                 student_feats: Tuple[Tensor, ...],
                                 batch_inputs: Tensor) -> Tensor:
        if self.kd_cfg['gamma_feat'] <= 0:
            return self._zero_loss(batch_inputs)
        feat_level = min(self.kd_cfg['feat_level'],
                         len(student_feats) - 1, len(teacher_feats) - 1)
        return feature_l2_distill_loss(student_feats[feat_level],
                                       teacher_feats[feat_level].detach())

    def _coupling_roi_components(self):
        if not self.use_coupling:
            return None, None
        roi_head = getattr(self.student, 'roi_head', None)
        if roi_head is None:
            return None, None
        roi_stage = int(self.coupling_cfg.get('roi_stage', -1))
        roi_extractors = roi_head.bbox_roi_extractor
        bbox_heads = roi_head.bbox_head
        if isinstance(roi_extractors, (list, tuple, nn.ModuleList)):
            roi_extractor = roi_extractors[roi_stage]
        else:
            roi_extractor = roi_extractors
        if isinstance(bbox_heads, (list, tuple, nn.ModuleList)):
            bbox_head = bbox_heads[roi_stage]
        else:
            bbox_head = bbox_heads
        return roi_extractor, bbox_head

    def _flatten_coupling_targets(self, batch_gt_instances: List[InstanceData],
                                  device: torch.device) -> Tuple[Tensor, Tensor]:
        roi_rows: List[Tensor] = []
        gt_rows: List[Tensor] = []
        ratio_rows: List[Tensor] = []
        min_ratio = float(self.coupling_cfg.get('min_aspect_ratio', 1.0))
        eps = 1e-6

        for img_idx, gt_instances in enumerate(batch_gt_instances):
            boxes = get_box_tensor(gt_instances.bboxes).to(device)
            if boxes.numel() == 0:
                continue
            widths = boxes[:, 2].clamp_min(eps)
            heights = boxes[:, 3].clamp_min(eps)
            aspect_ratio = torch.maximum(widths, heights) / \
                torch.minimum(widths, heights)
            keep = aspect_ratio >= min_ratio
            if not keep.any():
                continue
            boxes = boxes[keep]
            aspect_ratio = aspect_ratio[keep]
            batch_inds = boxes.new_full((boxes.size(0), 1), float(img_idx))
            roi_rows.append(torch.cat([batch_inds, boxes], dim=1))
            gt_rows.append(boxes)
            ratio_rows.append(aspect_ratio)

        if not roi_rows:
            empty = torch.zeros((0, 6), device=device)
            return empty, empty[:, 1:]

        rois = torch.cat(roi_rows, dim=0)
        gt_boxes = torch.cat(gt_rows, dim=0)
        aspect_ratio = torch.cat(ratio_rows, dim=0)
        max_instances = max(int(self.coupling_cfg.get('max_instances', 128)), 1)
        if rois.size(0) > max_instances:
            topk = torch.topk(aspect_ratio, k=max_instances, sorted=False).indices
            rois = rois[topk]
            gt_boxes = gt_boxes[topk]
        return rois, gt_boxes

    @staticmethod
    def _image_wh_by_rois(rois: Tensor, batch_img_metas: List[dict]) -> Tensor:
        image_wh = rois.new_tensor([[
            float(meta['img_shape'][1]),
            float(meta['img_shape'][0])
        ] for meta in batch_img_metas])
        batch_inds = rois[:, 0].long().clamp_(0, max(len(batch_img_metas) - 1, 0))
        return image_wh[batch_inds]

    def _bounded_aspect_ratio_weight(self, gt_boxes: Tensor) -> Tensor:
        eps = 1e-6
        widths = gt_boxes[:, 2].clamp_min(eps)
        heights = gt_boxes[:, 3].clamp_min(eps)
        ratio = torch.maximum(widths, heights) / torch.minimum(widths, heights)
        ratio = ratio.clamp_min(1.0 + eps)
        kappa = float(self.coupling_cfg.get('aspect_ratio_kappa', 1.0))
        slope = float(self.coupling_cfg.get('aspect_ratio_a', 4.0))
        ratio_ref = max(float(self.coupling_cfg.get('aspect_ratio_r0', 3.0)),
                        1.0 + eps)
        return 1.0 + kappa * torch.sigmoid(
            slope * (torch.log(ratio) - torch.log(ratio.new_tensor(ratio_ref))))

    def _compute_position_angle_coupling_losses(
            self, student_neck_feats: Tuple[Tensor, ...],
            batch_gt_instances: List[InstanceData],
            batch_img_metas: List[dict],
            batch_inputs: Tensor) -> Dict[str, Union[Tensor, int, float]]:
        zero = self._zero_loss(batch_inputs)
        default_payload: Dict[str, Union[Tensor, int, float]] = dict(
            coupling_pa=zero,
            coupling_ap=zero,
            coupling_cons=zero,
            coupling_samples=0,
            coupling_gate_mean=0.0,
            coupling_gate_min=0.0,
            coupling_omega_mean=0.0,
            coupling_aspect_ratio_mean=0.0)
        if not self.use_coupling:
            return default_payload

        roi_extractor, bbox_head = self._coupling_roi_components()
        if roi_extractor is None or bbox_head is None:
            return default_payload

        rois, gt_boxes = self._flatten_coupling_targets(batch_gt_instances,
                                                        batch_inputs.device)
        if rois.numel() == 0 or gt_boxes.numel() == 0:
            return default_payload

        feat_count = int(getattr(roi_extractor, 'num_inputs',
                                 len(student_neck_feats)))
        roi_feats = roi_extractor(student_neck_feats[:feat_count], rois)
        _, bbox_pred = bbox_head(roi_feats)
        coarse_boxes = bbox_head.bbox_coder.decode(RotatedBoxes(rois[:, 1:]),
                                                   bbox_pred)
        coarse_boxes = get_box_tensor(coarse_boxes).detach()

        img_wh = self._image_wh_by_rois(rois, batch_img_metas)
        coarse_xi = normalized_box_xywh(coarse_boxes, img_wh)
        gt_xi = normalized_box_xywh(gt_boxes, img_wh)

        angle_version = getattr(bbox_head.bbox_coder, 'angle_version', 'le90')
        coarse_angle_vec = periodic_angle_embedding(
            coarse_boxes[:, 4], angle_version=angle_version).detach()
        gt_angle_vec = periodic_angle_embedding(
            gt_boxes[:, 4], angle_version=angle_version)

        pooled_feats = self.coupling_roi_pool(roi_feats).flatten(1)
        pa_input = torch.cat([pooled_feats, coarse_xi], dim=1)
        ap_input = torch.cat([pooled_feats, coarse_angle_vec], dim=1)
        delta_angle = self.coupling_pa_head(pa_input)
        refined_angle_vec = F.normalize(
            coarse_angle_vec + delta_angle, dim=-1, eps=1e-6)
        delta_xi = self.coupling_ap_head(ap_input)
        refined_xi = coarse_xi + delta_xi

        beta = float(self.coupling_cfg.get('smooth_l1_beta', 0.25))
        cons_pos = F.smooth_l1_loss(
            refined_xi, coarse_xi, beta=beta, reduction='none').mean(dim=-1)
        cons_ang = (refined_angle_vec - coarse_angle_vec).pow(2).mean(dim=-1)
        cons_total = cons_pos + cons_ang

        omega = self._bounded_aspect_ratio_weight(gt_boxes)
        gate_tau = max(float(self.coupling_cfg.get('gate_tau', 2.0)), 1e-6)
        gate_floor = float(self.coupling_cfg.get('gate_floor', 0.2))
        gate_floor = min(max(gate_floor, 0.0), 1.0)
        confidence = torch.exp(-gate_tau * cons_total.detach())
        gate = gate_floor + (1.0 - gate_floor) * confidence

        pa_weight = omega * gate
        ap_weight = gate
        cons_weight = omega * gate

        loss_pa = weighted_vector_l2_loss(
            refined_angle_vec, gt_angle_vec, weight=pa_weight)
        loss_ap = weighted_vector_smooth_l1_loss(
            refined_xi, gt_xi, weight=ap_weight, beta=beta)
        loss_cons = weighted_vector_smooth_l1_loss(
            refined_xi, coarse_xi, weight=cons_weight, beta=beta) + \
            weighted_vector_l2_loss(
                refined_angle_vec, coarse_angle_vec, weight=cons_weight)

        return dict(
            coupling_pa=loss_pa,
            coupling_ap=loss_ap,
            coupling_cons=loss_cons,
            coupling_samples=int(rois.size(0)),
            coupling_gate_mean=float(gate.detach().mean().item()),
            coupling_gate_min=float(gate.detach().min().item()),
            coupling_omega_mean=float(omega.detach().mean().item()),
            coupling_aspect_ratio_mean=float(
                (torch.maximum(gt_boxes[:, 2], gt_boxes[:, 3]) /
                 torch.minimum(gt_boxes[:, 2].clamp_min(1e-6),
                               gt_boxes[:, 3].clamp_min(1e-6))).detach().mean().item()))

    def _build_pseudo_instances(self, predictions, batch_data_samples,
                                inverse: bool = False) -> List[InstanceData]:
        pseudo_instances = []
        conf_thr = self.re_consistency_cfg['conf_thr']
        top_m = self.re_consistency_cfg['topM']
        min_bbox_size = self.re_consistency_cfg['min_bbox_size']

        for pred_sample, data_sample in zip(predictions, batch_data_samples):
            pred_instances = pred_sample.pred_instances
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
                    bboxes, data_sample.metainfo['img_shape'], angle, 'le90')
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

    def _head_loss_by_feat(self, outs, batch_gt_instances, batch_img_metas,
                           batch_gt_instances_ignore=None):
        return self.probe_head.loss_by_feat(*outs, batch_gt_instances,
                                            batch_img_metas,
                                            batch_gt_instances_ignore)

    def _compute_re_losses(self, batch_inputs: Tensor,
                           batch_data_samples: SampleList,
                           batch_img_metas: List[dict],
                           pseudo_model: Optional[nn.Module] = None
                           ) -> Dict[str, Tensor]:
        zero = self._zero_loss(batch_inputs)
        default_payload = dict(
            eq_cls=zero,
            eq_bbox=zero,
            re_loss_normalizer=str(
                self.re_consistency_cfg.get('loss_normalizer', 'none')).lower(),
            re_loss_normalizer_value=1.0,
            re_pseudo_instances_total=0,
            re_pseudo_instances_mean=0.0,
            re_pseudo_positive_images=0,
            re_pseudo_max_instances=0)
        if not self.use_re or not self.re_consistency_cfg['enabled']:
            return default_payload
        if not all(hasattr(sample, 'img_phi') for sample in batch_data_samples):
            return default_payload

        with torch.no_grad():
            pseudo_model = pseudo_model if pseudo_model is not None else (
                self.teacher if self.teacher is not None else self.student)
            teacher_predictions = pseudo_model.predict(
                batch_inputs, copy.deepcopy(batch_data_samples), rescale=False)
        pseudo_phi = self._build_pseudo_instances(teacher_predictions,
                                                  batch_data_samples)
        pseudo_stats = self._summarize_pseudo_instances(pseudo_phi)
        loss_normalizer = self._resolve_re_loss_normalizer(pseudo_stats)

        batch_inputs_phi = self._prepare_auxiliary_inputs(batch_inputs,
                                                          batch_data_samples)
        if self.re_target_branch == 'student':
            losses_payload = self._compute_student_re_losses(
                batch_inputs_phi,
                batch_data_samples,
                pseudo_phi)
            losses_payload.update(
                re_loss_normalizer=str(
                    self.re_consistency_cfg.get('loss_normalizer', 'none')).lower(),
                re_loss_normalizer_value=loss_normalizer)
            losses_payload.update(pseudo_stats)
            return losses_payload

        student_backbone_phi, student_neck_phi = self._extract_detector_feats(
            self.student, batch_inputs_phi)
        probe_feats_phi = self._extract_probe_feats(student_backbone_phi,
                                                    student_neck_phi)
        probe_outs_phi = self.probe_head(probe_feats_phi)
        losses_phi = self._head_loss_by_feat(probe_outs_phi, pseudo_phi,
                                             batch_img_metas)
        eq_cls = sum(losses_phi['loss_cls'])
        eq_bbox = sum(losses_phi['loss_bbox'])

        if self.re_consistency_cfg['use_sym']:
            with torch.no_grad():
                pseudo_model = pseudo_model if pseudo_model is not None else (
                    self.teacher if self.teacher is not None else self.student)
                teacher_predictions_phi = pseudo_model.predict(
                    batch_inputs_phi,
                    copy.deepcopy(batch_data_samples),
                    rescale=False)
            pseudo_x = self._build_pseudo_instances(
                teacher_predictions_phi, batch_data_samples, inverse=True)
            student_backbone_x, student_neck_x = self._extract_detector_feats(
                self.student, batch_inputs)
            probe_feats_x = self._extract_probe_feats(student_backbone_x,
                                                      student_neck_x)
            probe_outs_x = self.probe_head(probe_feats_x)
            losses_x = self._head_loss_by_feat(probe_outs_x, pseudo_x,
                                               batch_img_metas)
            eq_cls = 0.5 * (eq_cls + sum(losses_x['loss_cls']))
            eq_bbox = 0.5 * (eq_bbox + sum(losses_x['loss_bbox']))
        if loss_normalizer > 1.0:
            eq_cls = eq_cls / loss_normalizer
            eq_bbox = eq_bbox / loss_normalizer
        return dict(
            eq_cls=eq_cls,
            eq_bbox=eq_bbox,
            re_loss_normalizer=str(
                self.re_consistency_cfg.get('loss_normalizer', 'none')).lower(),
            re_loss_normalizer_value=loss_normalizer,
            **pseudo_stats)

    @staticmethod
    def _sum_selected_losses(losses: Dict[str, Union[Tensor, List[Tensor]]],
                             tokens: Tuple[str, ...],
                             reference: Tensor) -> Tensor:
        selected = []
        for key, value in losses.items():
            if 'loss' not in key:
                continue
            if not any(token in key for token in tokens):
                continue
            selected.append(sum(value) if isinstance(value, list) else value)
        if not selected:
            return reference.new_zeros(())
        total = selected[0]
        for value in selected[1:]:
            total = total + value
        return total

    def _build_re_pseudo_samples(self, batch_data_samples: SampleList,
                                 pseudo_instances: List[InstanceData]) -> SampleList:
        pseudo_samples = copy.deepcopy(batch_data_samples)
        for sample, pseudo in zip(pseudo_samples, pseudo_instances):
            sample.set_field(pseudo, 'gt_instances', dtype=InstanceData)
            ignored = InstanceData()
            empty_boxes = get_box_tensor(pseudo.bboxes).new_zeros((0, 5))
            ignored.bboxes = RotatedBoxes(empty_boxes)
            ignored.labels = empty_boxes.new_zeros((0, ), dtype=torch.long)
            sample.set_field(ignored, 'ignored_instances', dtype=InstanceData)
        return pseudo_samples

    def _compute_student_re_losses(self,
                                   batch_inputs_phi: Tensor,
                                   batch_data_samples: SampleList,
                                   pseudo_phi: List[InstanceData]) -> Dict[str, Tensor]:
        pseudo_samples_phi = self._build_re_pseudo_samples(
            batch_data_samples, pseudo_phi)
        losses_phi = self.student.loss(batch_inputs_phi, pseudo_samples_phi)
        eq_cls = self._sum_selected_losses(
            losses_phi, ('loss_cls', ), batch_inputs_phi)
        eq_bbox = self._sum_selected_losses(
            losses_phi, ('loss_bbox', 'loss_reg'), batch_inputs_phi)
        return dict(eq_cls=eq_cls, eq_bbox=eq_bbox)

    def _summarize_pseudo_instances(self,
                                    pseudo_instances: List[InstanceData]) -> Dict[str, Any]:
        counts = []
        for pseudo in pseudo_instances:
            bboxes = get_box_tensor(pseudo.bboxes)
            counts.append(int(bboxes.shape[0]))
        total = int(sum(counts))
        positive_images = int(sum(count > 0 for count in counts))
        return dict(
            re_pseudo_instances_total=total,
            re_pseudo_instances_mean=float(total / len(counts)) if counts else 0.0,
            re_pseudo_positive_images=positive_images,
            re_pseudo_max_instances=max(counts) if counts else 0)

    def _resolve_re_loss_normalizer(self, pseudo_stats: Dict[str, Any]) -> float:
        mode = str(self.re_consistency_cfg.get('loss_normalizer', 'none')).lower()
        if mode == 'none':
            return 1.0
        if mode == 'pseudo_count':
            return float(max(int(pseudo_stats.get('re_pseudo_instances_total', 0)), 1))
        self._handle_re_semantics_issue(
            f'Unsupported re_loss_normalizer={mode}; fallback to none.',
            fail=self.strict_re_semantics)
        return 1.0

    @staticmethod
    def _inactive_re_path_status(re_inactive_reason: Optional[str]) -> str:
        reason_to_status = {
            'probe_disabled': 'skipped_probe_disabled',
            'missing_aux_view': 'skipped_missing_aux_view',
            're_cfg_disabled': 'disabled_re_cfg',
            'not_requested': 'disabled_use_re_false',
        }
        return reason_to_status.get(re_inactive_reason, 'skipped_re_inactive')

    def _finalize_re_path_status(self,
                                 re_active: bool,
                                 re_inactive_reason: Optional[str],
                                 re_scale: Tensor,
                                 re_effective_value: float) -> str:
        if not self.use_re:
            return 'disabled_use_re_false'
        if not self.re_consistency_cfg['enabled']:
            return 'disabled_re_cfg'
        if not re_active:
            return self._inactive_re_path_status(re_inactive_reason)

        branch = self.re_target_branch
        if float(re_scale.detach().item()) <= 0:
            return f'selected_{branch}_schedule_inactive'
        if abs(re_effective_value) <= self.re_zero_warn_threshold:
            return f'computed_{branch}_not_in_loss'
        return f'computed_{branch}_in_loss'

    def _check_re_zero_streak(self,
                              re_active: bool,
                              re_path_status: str,
                              re_scale: Tensor,
                              re_loss_weighted: float) -> None:
        if not re_active or not re_path_status.startswith('computed_'):
            self._re_zero_diag_streak = 0
            self._re_zero_warn_emitted = False
            return
        if float(re_scale.detach().item()) <= 0:
            self._re_zero_diag_streak = 0
            self._re_zero_warn_emitted = False
            return
        if abs(re_loss_weighted) > self.re_zero_warn_threshold:
            self._re_zero_diag_streak = 0
            self._re_zero_warn_emitted = False
            return
        self._re_zero_diag_streak += 1
        if self._re_zero_diag_streak < self.re_zero_warn_patience or \
                self._re_zero_warn_emitted:
            return
        self._re_zero_warn_emitted = True
        self._handle_re_semantics_issue(
            'RE is configured active but re_loss_weighted stayed near zero for '
            f'{self._re_zero_diag_streak} diagnostics windows '
            f'(threshold={self.re_zero_warn_threshold:.3e}, '
            f'branch={self.re_target_branch}, status={re_path_status}).',
            fail=self.strict_re_semantics)

    def _compute_ratio_weight(self,
                              ratio_raw: Tensor,
                              enabled: bool = True) -> Tuple[Tensor, Tensor]:
        if not enabled:
            zero = ratio_raw.new_zeros(())
            return zero, zero

        ratio_detached = ratio_raw.detach()
        if self.ratio_gate_mode == 'off':
            return ratio_raw.new_ones(()), ratio_detached

        if self.ratio_gate_mode == 'simple':
            tau = max(float(self.ratio_cfg.get('tau', 1.0)),
                      float(self.ratio_cfg.get('eps', 1e-6)))
            margin = float(self.ratio_cfg.get('margin', 0.0))
            excess = torch.relu(ratio_detached - margin)
            weight = (1.0 - excess / tau).clamp(0.0, 1.0)
            return weight, excess

        if self.ratio_gate_mode != 'gaussian':
            raise ValueError(f'Unsupported ratio_gate_mode: '
                             f'{self.ratio_gate_mode}')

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

        pending_anchor_applied = self._apply_pending_anchor_teacher()
        self._sync_teacher_release_before_loss()
        collect_diagnostics = self._should_collect_diagnostics()
        student_sup = self.student.loss(batch_inputs, batch_data_samples)
        losses = self._prefix_losses(student_sup, 'student')

        student_backbone_feats, student_neck_feats = self._extract_detector_feats(
            self.student, batch_inputs)
        zero = self._zero_loss(batch_inputs)
        sup_total_detached = self._sum_loss_dict(student_sup).detach()
        self.teacher_anchor_triggered_last.fill_(False)
        kd_losses = dict(kd_cls=zero, kd_bbox=zero)
        kd_feat = zero
        coupling_losses: Dict[str, Union[Tensor, int, float]] = dict(
            coupling_pa=zero,
            coupling_ap=zero,
            coupling_cons=zero,
            coupling_samples=0,
            coupling_gate_mean=0.0,
            coupling_gate_min=0.0,
            coupling_omega_mean=0.0,
            coupling_aspect_ratio_mean=0.0)
        student_rpn_outs = None
        teacher_backbone_feats = None
        teacher_neck_feats = None
        teacher_rpn_outs = None
        teacher_backbone_feats_m = None
        teacher_neck_feats_m = None
        teacher_rpn_outs_m = None
        teacher_student_gap = None
        teacher_drift = None
        anchor_triggered = False
        release_gate = zero
        kd_anchor_weight = 1.0
        kd_momentum_weight = 0.0
        need_student_rpn = self.use_kd or self.enable_teacher_student_diagnostics
        need_teacher = self.teacher is not None and (
            self.use_kd or self.enable_teacher_student_diagnostics or
            self.teacher_stability_enabled)
        if need_student_rpn:
            student_rpn_outs = self.student.rpn_head(student_neck_feats)
        if need_teacher:
            with torch.no_grad():
                teacher_backbone_feats, teacher_neck_feats = \
                    self._extract_detector_feats(self.teacher, batch_inputs)
                teacher_rpn_outs = self.teacher.rpn_head(teacher_neck_feats)
            teacher_student_gap = self._feature_discrepancy(
                teacher_neck_feats, student_neck_feats)
            if self.teacher_momentum is not None and bool(
                    self.teacher_anchor_active.item()):
                with torch.no_grad():
                    teacher_backbone_feats_m, teacher_neck_feats_m = \
                        self._extract_detector_feats(self.teacher_momentum,
                                                     batch_inputs)
                    teacher_rpn_outs_m = self.teacher_momentum.rpn_head(
                        teacher_neck_feats_m)
                teacher_drift = self._feature_discrepancy(
                    teacher_neck_feats, teacher_neck_feats_m)
            release_gate = self._compute_teacher_release_gate(
                sup_total_detached,
                teacher_student_gap,
                teacher_drift,
                anchor_triggered=anchor_triggered)
        if self.use_kd and self.teacher is not None:
            anchor_kd_losses = self._compute_rpn_kd_losses(teacher_rpn_outs,
                                                           student_rpn_outs,
                                                           batch_img_metas,
                                                           batch_inputs)
            anchor_kd_feat = self._compute_feature_kd_loss(teacher_neck_feats,
                                                           student_neck_feats,
                                                           batch_inputs)
            anchor_weight, momentum_weight = self._kd_teacher_mix_weights(
                release_gate)
            kd_anchor_weight = float(anchor_weight)
            kd_momentum_weight = float(momentum_weight)
            kd_losses = dict(
                kd_cls=anchor_weight * anchor_kd_losses['kd_cls'],
                kd_bbox=anchor_weight * anchor_kd_losses['kd_bbox'])
            kd_feat = anchor_weight * anchor_kd_feat
            if teacher_rpn_outs_m is not None and momentum_weight > 0:
                momentum_kd_losses = self._compute_rpn_kd_losses(
                    teacher_rpn_outs_m,
                    student_rpn_outs,
                    batch_img_metas,
                    batch_inputs)
                momentum_kd_feat = self._compute_feature_kd_loss(
                    teacher_neck_feats_m,
                    student_neck_feats,
                    batch_inputs)
                kd_losses['kd_cls'] = kd_losses['kd_cls'] + \
                    momentum_weight * momentum_kd_losses['kd_cls']
                kd_losses['kd_bbox'] = kd_losses['kd_bbox'] + \
                    momentum_weight * momentum_kd_losses['kd_bbox']
                kd_feat = kd_feat + momentum_weight * momentum_kd_feat

        if self.probe_enabled:
            probe_feats = self._extract_probe_feats(student_backbone_feats,
                                                    student_neck_feats)
            probe_outs = self.probe_head.forward(probe_feats)
            probe_sup = self._head_loss_by_feat(probe_outs, batch_gt_instances,
                                                batch_img_metas,
                                                batch_gt_instances_ignore)
            probe_sup = self._scale_losses(probe_sup, self.probe_sup_weight)
            losses.update(self._prefix_losses(probe_sup, 'probe'))
        else:
            probe_sup = {}

        if self.use_coupling:
            coupling_losses = self._compute_position_angle_coupling_losses(
                student_neck_feats,
                batch_gt_instances,
                batch_img_metas,
                batch_inputs)

        has_aux_view = all(
            hasattr(sample, 'img_phi') for sample in batch_data_samples)
        re_teacher_model = self._select_re_teacher(release_gate)
        if re_teacher_model is self.teacher_momentum:
            re_teacher_role = 'momentum'
        elif re_teacher_model is self.teacher:
            re_teacher_role = 'anchor'
        elif re_teacher_model is self.student:
            re_teacher_role = 'student'
        else:
            re_teacher_role = 'none'
        re_active, re_inactive_reason = self._runtime_re_status(has_aux_view)
        if not self.use_re:
            re_path_status = 'disabled_use_re_false'
            re_losses = dict(eq_cls=zero, eq_bbox=zero)
        elif not self.re_consistency_cfg['enabled']:
            re_path_status = 'disabled_re_cfg'
            re_losses = dict(eq_cls=zero, eq_bbox=zero)
        elif not re_active:
            re_path_status = self._inactive_re_path_status(re_inactive_reason)
            re_losses = dict(eq_cls=zero, eq_bbox=zero)
        else:
            re_path_status = f'selected_{self.re_target_branch}'
            re_losses = self._compute_re_losses(
                batch_inputs,
                batch_data_samples,
                batch_img_metas,
                pseudo_model=re_teacher_model)

        kd_scale = self._epoch_scale(self.kd_cfg) if self.use_kd else zero
        re_scale_unclamped = self._epoch_scale(
            self.re_consistency_cfg) if self.use_re else zero
        re_scale = self._apply_stage_scale_bounds(
            re_scale_unclamped, self.re_consistency_cfg) if self.use_re else zero
        coupling_scale_unclamped = self._epoch_scale(
            self.coupling_cfg) if self.use_coupling else zero
        coupling_scale = self._apply_stage_scale_bounds(
            coupling_scale_unclamped,
            self.coupling_cfg) if self.use_coupling else zero
        kd_total = (
            self.kd_cfg['gamma_cls'] * kd_losses['kd_cls'] +
            self.kd_cfg['gamma_bbox'] * kd_losses['kd_bbox'] +
            self.kd_cfg['gamma_feat'] * kd_feat)
        re_raw = (
            self.re_consistency_cfg['kappa'] * re_losses['eq_cls'] +
            self.re_consistency_cfg['kappa'] *
            self.re_consistency_cfg['eta'] * re_losses['eq_bbox'])
        coupling_raw = (
            float(self.coupling_cfg.get('gamma_pa', 1.0)) *
            coupling_losses['coupling_pa'] +
            float(self.coupling_cfg.get('gamma_ap', 1.0)) *
            coupling_losses['coupling_ap'] +
            float(self.coupling_cfg.get('gamma_cons', 0.5)) *
            coupling_losses['coupling_cons'])
        kd_pre_gate = kd_scale * kd_total
        re_pre_gate = re_scale * re_raw
        coupling_pre_gate = coupling_scale * coupling_raw
        distill_total = kd_pre_gate + re_pre_gate + coupling_pre_gate

        student_ref = self._sum_loss_dict(student_sup).detach()
        ratio_active = bool((kd_scale > 0).item() or (re_scale > 0).item() or
                            (coupling_scale > 0).item())
        if ratio_active:
            ratio_raw = torch.log((distill_total + self.ratio_cfg['eps']) /
                                  (student_ref + self.ratio_cfg['eps']))
        else:
            ratio_raw = self._zero_loss(batch_inputs)
        ratio_weight, ratio_z = self._compute_ratio_weight(
            ratio_raw, enabled=ratio_active)

        losses['loss_kd_rpn_cls'] = ratio_weight * kd_scale * \
            self.kd_cfg['gamma_cls'] * kd_losses['kd_cls']
        losses['loss_kd_rpn_bbox'] = ratio_weight * kd_scale * \
            self.kd_cfg['gamma_bbox'] * kd_losses['kd_bbox']
        losses['loss_kd_feat'] = ratio_weight * kd_scale * \
            self.kd_cfg['gamma_feat'] * kd_feat
        losses['loss_re_cls'] = ratio_weight * re_scale * \
            self.re_consistency_cfg['kappa'] * re_losses['eq_cls']
        losses['loss_re_bbox'] = ratio_weight * re_scale * \
            self.re_consistency_cfg['kappa'] * \
            self.re_consistency_cfg['eta'] * re_losses['eq_bbox']
        losses['loss_coupling_pa'] = ratio_weight * coupling_scale * \
            float(self.coupling_cfg.get('gamma_pa', 1.0)) * \
            coupling_losses['coupling_pa']
        losses['loss_coupling_ap'] = ratio_weight * coupling_scale * \
            float(self.coupling_cfg.get('gamma_ap', 1.0)) * \
            coupling_losses['coupling_ap']
        losses['loss_coupling_cons'] = ratio_weight * coupling_scale * \
            float(self.coupling_cfg.get('gamma_cons', 0.5)) * \
            coupling_losses['coupling_cons']
        probe_aux_total = self._sum_loss_dict(probe_sup) if probe_sup else zero
        kd_effective = losses['loss_kd_rpn_cls'] + \
            losses['loss_kd_rpn_bbox'] + losses['loss_kd_feat']
        re_effective = losses['loss_re_cls'] + losses['loss_re_bbox']
        coupling_effective = losses['loss_coupling_pa'] + \
            losses['loss_coupling_ap'] + losses['loss_coupling_cons']
        teacher_aux_total = kd_effective + re_effective + \
            coupling_effective + probe_aux_total
        teacher_alignment_observed = self._update_teacher_alignment_state(
            self._sum_loss_dict(student_sup), teacher_aux_total)
        if teacher_alignment_observed is not None and need_teacher:
            teacher_student_gap = self._feature_discrepancy(
                teacher_neck_feats, student_neck_feats)
            anchor_triggered = self._update_teacher_quality_proxy(
                sup_total_detached,
                teacher_student_gap,
                teacher_drift)
            release_gate = self._compute_teacher_release_gate(
                sup_total_detached,
                teacher_student_gap,
                teacher_drift,
                anchor_triggered=anchor_triggered)
        ratio_pen = zero
        if ratio_active and self.ratio_gate_mode != 'off':
            ratio_pen = self.ratio_cfg['rho'] * \
                torch.relu(ratio_raw - self.ratio_cfg['margin']).pow(2)
        losses['loss_ratio_pen'] = ratio_pen
        losses['ratio_weight'] = ratio_weight.detach()
        losses['ratio_z'] = ratio_z.detach()
        losses['distill_ratio'] = ratio_raw.detach()
        losses['kd_scale'] = kd_scale.detach()
        losses['re_scale'] = re_scale.detach()
        losses['re_scale_unclamped'] = re_scale_unclamped.detach()
        losses['re_loss_raw'] = re_raw.detach()
        losses['re_loss_pre_gate'] = re_pre_gate.detach()
        losses['re_loss_weighted'] = (
            losses['loss_re_cls'] + losses['loss_re_bbox']).detach()
        losses['coupling_scale'] = coupling_scale.detach()
        losses['coupling_scale_unclamped'] = coupling_scale_unclamped.detach()
        losses['coupling_loss_raw'] = coupling_raw.detach()
        losses['coupling_loss_pre_gate'] = coupling_pre_gate.detach()
        losses['coupling_loss_weighted'] = coupling_effective.detach()
        losses['coupling_samples'] = zero.new_tensor(
            float(coupling_losses.get('coupling_samples', 0)))
        losses['coupling_gate_mean'] = zero.new_tensor(
            float(coupling_losses.get('coupling_gate_mean', 0.0)))
        losses['coupling_gate_min'] = zero.new_tensor(
            float(coupling_losses.get('coupling_gate_min', 0.0)))
        losses['coupling_omega_mean'] = zero.new_tensor(
            float(coupling_losses.get('coupling_omega_mean', 0.0)))
        losses['coupling_aspect_ratio_mean'] = zero.new_tensor(
            float(coupling_losses.get('coupling_aspect_ratio_mean', 0.0)))
        losses['re_loss_normalizer_value'] = zero.new_tensor(
            float(re_losses.get('re_loss_normalizer_value', 1.0)))
        losses['re_pseudo_instances_total'] = zero.new_tensor(
            float(re_losses.get('re_pseudo_instances_total', 0)))
        losses['re_pseudo_positive_images'] = zero.new_tensor(
            float(re_losses.get('re_pseudo_positive_images', 0)))
        losses['teacher_stability_enabled'] = zero.new_tensor(
            float(self.teacher_stability_enabled))
        losses['teacher_anchor_active'] = zero.new_tensor(
            float(bool(self.teacher_anchor_active.item())))
        losses['teacher_anchor_pending_applied'] = zero.new_tensor(
            float(bool(pending_anchor_applied)))
        losses['teacher_anchor_triggered'] = zero.new_tensor(
            float(bool(anchor_triggered)))
        losses['teacher_anchor_iter'] = zero.new_tensor(
            float(int(self.teacher_anchor_iter.item())))
        losses['teacher_anchor_epoch'] = zero.new_tensor(
            float(int(self.teacher_anchor_epoch.item())))
        losses['teacher_release_gate'] = release_gate.detach()
        losses['teacher_kd_anchor_weight'] = zero.new_tensor(
            float(kd_anchor_weight))
        losses['teacher_kd_momentum_weight'] = zero.new_tensor(
            float(kd_momentum_weight))
        losses['teacher_quality_proxy'] = zero.new_tensor(
            float(self.teacher_quality_proxy.item()))
        losses['teacher_quality_proxy_ema'] = zero.new_tensor(
            float(self.teacher_quality_proxy_ema.item()))
        losses['teacher_quality_proxy_best'] = zero.new_tensor(
            float(self.teacher_quality_proxy_best.item()))
        losses['teacher_downturn_count'] = zero.new_tensor(
            float(int(self.teacher_downturn_count.item())))
        losses['teacher_student_gap'] = zero.new_tensor(
            float(self.teacher_student_gap.item()))
        losses['teacher_drift'] = zero.new_tensor(
            float(self.teacher_drift.item()))
        losses['teacher_alignment_observed'] = zero.new_tensor(
            float(self.teacher_alignment_observed.item()))
        losses['teacher_alignment_ema'] = zero.new_tensor(
            float(self.teacher_alignment_ema.item()))
        losses['teacher_alignment_surrogate'] = zero.new_tensor(
            float(self.teacher_alignment_surrogate.item()))
        losses['teacher_alignment_sup_grad_norm'] = zero.new_tensor(
            float(self.teacher_alignment_sup_grad_norm.item()))
        losses['teacher_alignment_aux_grad_norm'] = zero.new_tensor(
            float(self.teacher_alignment_aux_grad_norm.item()))
        losses['teacher_instability'] = zero.new_tensor(
            float(self.teacher_instability.item()))
        losses['teacher_loss_volatility'] = zero.new_tensor(
            float(self.teacher_loss_volatility.item()))

        if collect_diagnostics:
            sup_total = self._sum_loss_dict(student_sup)
            if probe_sup:
                sup_total = sup_total + self._sum_loss_dict(probe_sup)
            total_loss = self._sum_loss_dict(losses)
            re_raw_value = float(re_raw.detach().item())
            re_pre_gate_value = float(re_pre_gate.detach().item())
            re_effective_value = float(re_effective.detach().item())
            total_loss_value = float(total_loss.detach().item())
            re_path_status = self._finalize_re_path_status(
                re_active=re_active,
                re_inactive_reason=re_inactive_reason,
                re_scale=re_scale,
                re_effective_value=re_effective_value)
            re_in_total_loss = bool(
                abs(re_effective_value) > self.re_zero_warn_threshold)
            self._check_re_zero_streak(
                re_active=re_active,
                re_path_status=re_path_status,
                re_scale=re_scale,
                re_loss_weighted=re_effective_value)
            re_payload = dict(
                re_path_status=re_path_status,
                re_target_branch=self.re_target_branch,
                re_requested=bool(self.use_re),
                re_active=bool(re_active),
                re_inactive_reason=re_inactive_reason,
                strict_re_semantics=self.strict_re_semantics,
                re_cfg_enabled=bool(self.re_consistency_cfg['enabled']),
                re_probe_enabled=bool(self.probe_enabled),
                re_has_aux_view=bool(has_aux_view),
                re_schedule_active=bool(float(re_scale.detach().item()) > 0),
                re_eq_cls_value=float(re_losses['eq_cls'].detach().item()),
                re_eq_bbox_value=float(re_losses['eq_bbox'].detach().item()),
                re_loss_raw=re_raw_value,
                re_loss_pre_gate=re_pre_gate_value,
                re_loss_weighted=re_effective_value,
                re_loss_value=re_effective_value,
                re_in_total_loss=re_in_total_loss,
                re_requires_grad=bool(re_effective.requires_grad),
                re_scale_value=float(re_scale.detach().item()),
                re_scale_unclamped_value=float(
                    re_scale_unclamped.detach().item()),
                re_loss_normalizer=str(
                    re_losses.get('re_loss_normalizer', 'none')),
                re_loss_normalizer_value=float(
                    re_losses.get('re_loss_normalizer_value', 1.0)),
                re_pseudo_instances_total=int(
                    re_losses.get('re_pseudo_instances_total', 0)),
                re_pseudo_instances_mean=float(
                    re_losses.get('re_pseudo_instances_mean', 0.0)),
                re_pseudo_positive_images=int(
                    re_losses.get('re_pseudo_positive_images', 0)),
                re_pseudo_max_instances=int(
                    re_losses.get('re_pseudo_max_instances', 0)),
                total_loss_value=total_loss_value,
                re_fraction_of_total=float(re_effective_value / total_loss_value)
                if abs(total_loss_value) > 1e-12 else None)
            if self.enable_grad_diagnostics:
                self._collect_gradient_diagnostics(
                    sup_total, kd_pre_gate, kd_effective, re_pre_gate,
                    re_effective, coupling_pre_gate, coupling_effective,
                    re_payload)
            if self.enable_gate_diagnostics:
                self._collect_gate_diagnostics(
                    ratio_weight, ratio_raw, ratio_z, kd_scale, re_scale,
                    coupling_scale,
                    ratio_active, float(distill_total.detach().item()),
                    float((kd_effective + re_effective +
                           coupling_effective).detach().item()))
            if self.enable_teacher_student_diagnostics and \
                    self.teacher is not None:
                self._collect_teacher_student_diagnostics(
                    batch_inputs,
                    batch_data_samples,
                    teacher_rpn_outs,
                    student_rpn_outs,
                    teacher_neck_feats,
                    student_neck_feats)
            if self.teacher_stability_enabled:
                self._collect_teacher_stability_diagnostics(
                    release_gate=release_gate,
                    anchor_triggered=anchor_triggered,
                    anchor_pending_applied=pending_anchor_applied,
                    re_teacher_role=re_teacher_role,
                    kd_anchor_weight=kd_anchor_weight,
                    kd_momentum_weight=kd_momentum_weight)

        return losses

    def _get_inference_branch(self) -> str:
        if isinstance(self.student.test_cfg, dict):
            if self.student.test_cfg.get('use_probe', False):
                return 'probe'
            if self.student.test_cfg.get('use_student', False):
                return 'student'
            if 'inference_branch' in self.student.test_cfg:
                return self.student.test_cfg['inference_branch']
        if self.early_exit_cfg.get('enabled', False):
            return 'probe'
        if self.inference_branch == 'teacher' and self.teacher is None:
            return 'student'
        return self.inference_branch

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        branch = self._get_inference_branch()
        if branch == 'teacher':
            if self.teacher is None:
                branch = 'student'
            else:
                with torch.no_grad():
                    return self.teacher.predict(
                        batch_inputs, batch_data_samples, rescale=rescale)
        if branch == 'student':
            return self.student.predict(
                batch_inputs, batch_data_samples, rescale=rescale)
        if branch == 'probe':
            student_backbone_feats, student_neck_feats = \
                self._extract_detector_feats(self.student, batch_inputs)
            probe_feats = self._extract_probe_feats(student_backbone_feats,
                                                    student_neck_feats)
            results_list = self.probe_head.predict(
                probe_feats, batch_data_samples, rescale=rescale)
            return self.add_pred_to_datasample(batch_data_samples, results_list)
        raise ValueError(f'Unsupported inference branch: {branch}')

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        branch = self._get_inference_branch()
        if branch == 'teacher':
            if self.teacher is None:
                branch = 'student'
            else:
                with torch.no_grad():
                    return self.teacher._forward(batch_inputs,
                                                 batch_data_samples)
        if branch == 'student':
            return self.student._forward(batch_inputs, batch_data_samples)
        if branch == 'probe':
            student_backbone_feats, student_neck_feats = \
                self._extract_detector_feats(self.student, batch_inputs)
            probe_feats = self._extract_probe_feats(student_backbone_feats,
                                                    student_neck_feats)
            return self.probe_head.forward(probe_feats)
        raise ValueError(f'Unsupported inference branch: {branch}')
