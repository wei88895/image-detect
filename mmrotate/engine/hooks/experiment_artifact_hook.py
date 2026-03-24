# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

from mmengine.hooks import Hook
from mmengine.logging import MMLogger

from mmrotate.analysis import export_experiment_artifacts
from mmrotate.registry import HOOKS


@HOOKS.register_module()
class ExperimentArtifactHook(Hook):
    """Dump lightweight experiment artifacts without altering training logic.

    The hook only reads from the existing runner/config/message hub outputs.
    This keeps old commands compatible while making new ablation runs emit
    structured metadata, gradient topology summaries and final summaries.
    """

    priority = 'LOW'

    def __init__(self, export_before_train: bool = True) -> None:
        self.export_before_train = export_before_train
        self._re_semantics_logged = False

    @staticmethod
    def _unwrap_model(model):
        return model.module if hasattr(model, 'module') else model

    def _log_re_semantics(self, runner, metadata=None) -> None:
        if self._re_semantics_logged:
            return
        model = self._unwrap_model(runner.model)
        if not hasattr(model, 'get_ablation_metadata'):
            return
        meta = model.get_ablation_metadata()
        logger = getattr(runner, 'logger', None) or MMLogger.get_current_instance()
        if logger is None:
            return
        logger.info(
            '[RE semantics] use_re=%s probe_enabled=%s re_requested=%s '
            're_active=%s re_target_branch=%s re_inactive_reason=%s '
            'strict_re_semantics=%s',
            meta.get('use_re'),
            meta.get('probe_enabled', meta.get('use_probe')),
            meta.get('re_requested'),
            meta.get('re_active'),
            meta.get('re_target_branch'),
            meta.get('re_inactive_reason'),
            meta.get('strict_re_semantics'))
        if meta.get('re_requested') and not meta.get('re_active'):
            logger.warning(
                '[RE semantics] requested RE is inactive at startup; reason=%s',
                meta.get('re_inactive_reason'))
        dataset_warnings = []
        if metadata is not None:
            dataset_warnings = metadata.get('dataset_sanity_warnings', [])
        for message in dataset_warnings:
            logger.warning('[Dataset sanity] %s', message)
        self._re_semantics_logged = True

    def before_train(self, runner) -> None:
        if not self.export_before_train:
            self._log_re_semantics(runner)
            return
        payload = export_experiment_artifacts(
            runner.work_dir, cfg=runner.cfg, model=runner.model)
        self._log_re_semantics(runner, payload.get('metadata'))

    def after_val_epoch(self, runner, metrics=None) -> None:
        export_experiment_artifacts(runner.work_dir, cfg=runner.cfg)

    def after_train(self, runner) -> None:
        export_experiment_artifacts(
            runner.work_dir, cfg=runner.cfg, model=runner.model)
