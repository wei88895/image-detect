"""Build a paper-style comparison figure for HRSC2016.

CLI example:
    python tools/analysis/make_hrsc2016_paperfig.py ^
      --hrsc-root <HRSC_ROOT> ^
      --out-dir <WORK_DIR_ROOT>/hrsc_paperfig ^
      --layout 3x4 ^
      --num-images 12 ^
      --score-thr 0.05 ^
      --pairs ^
        "RRet,configs/rotated_retinanet/rotated-retinanet-rbox-le90_r50_fpn_rr-6x_hrsc.py,<ckpt>" ^
        "RRet+AQE,configs/aqe/rotated_retinanet_aqe_hrsc2016.py,<ckpt>" ^
      --draw-quality 1 ^
      --ellipse-json optional_annotations.json ^
      --auto-ellipse 1

Outputs are saved to --out-dir:
  - grid_montage.png (layout grid of per-image comparison panels)
  - subfigs/<method>/*.png (per-method overlays for each selected image)
  - subfigs/combined/*.png (optional per-image multi-method strip)
  - selected_images.json (selection reasoning and per-image stats)
  - detections_dump.json (filtered detections used for drawing)
  - ellipse_annotations_auto.json (auto generated ellipses when enabled)

Notes:
  - The script will reuse existing detections.json sitting next to the ckpt
    if available; otherwise it runs a light test loop to produce detections
    for the full test split.
  - Score filtering is applied at visualization time with --score-thr.
"""
import argparse
import json
import math
import os
import os.path as osp
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from mmengine.config import Config
from mmengine.fileio import dump, load
from mmengine.registry import RUNNERS
from mmengine.runner import Runner

# ensure project root on sys.path
ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# mmrotate imports are guarded because we only touch them when inference is required
from mmrotate.utils import register_all_modules


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Make HRSC2016 paper-style figure')
    parser.add_argument('--hrsc-root', required=True, help='HRSC2016 root directory')
    parser.add_argument('--out-dir', required=True, help='output directory')
    parser.add_argument(
        '--layout',
        default='auto',
        help='grid layout rowsxcols or auto (default: auto, cols=#methods)')
    parser.add_argument('--num-images', type=int, default=12, help='number of images to visualize')
    parser.add_argument('--score-thr', type=float, default=0.05, help='score threshold for drawing')
    parser.add_argument(
        '--pairs',
        nargs='+',
        required=True,
        help='method triples "Name,config,ckpt" (at least baseline + AQE)')
    parser.add_argument('--draw-quality', type=int, default=0, help='draw quality if provided')
    parser.add_argument(
        '--ellipse-json',
        help='optional ellipse annotation json with entries '
        '[{"img_name":..., "ellipses":[{"center":[x,y],"axes":[a,b],"angle":deg}]}]')
    parser.add_argument(
        '--auto-ellipse',
        type=int,
        default=0,
        help='auto-generate dashed ellipses for largest method differences')
    parser.add_argument(
        '--image-list',
        help='optional txt/comma list of image names to force visualization')
    parser.add_argument(
        '--panel-height', type=int, default=420, help='target height for each combined panel')
    return parser.parse_args()


def parse_layout(layout: str) -> Tuple[int, int]:
    if layout.lower() == 'auto':
        return 0, 0
    try:
        row_s, col_s = layout.lower().split('x')
        return max(1, int(row_s)), max(1, int(col_s))
    except Exception:
        return 0, 0


def safe_name(name: str) -> str:
    return ''.join(c if c.isalnum() or c in ('-', '_') else '_' for c in name)


def parse_pairs(pair_strs: List[str]) -> List[Dict]:
    parsed = []
    for raw in pair_strs:
        parts = [p.strip() for p in raw.split(',') if p.strip()]
        if len(parts) < 3:
            raise ValueError(f'Pair should be "name,config,ckpt", got: {raw}')
        name, cfg, ckpt = parts[:3]
        parsed.append(
            dict(
                name=name,
                config=cfg,
                ckpt=ckpt,
                work_dir=osp.dirname(osp.abspath(ckpt)) if ckpt else None))
    return parsed


def override_data_root(cfg: Config, data_root: str) -> None:
    for split in ['train_dataloader', 'val_dataloader', 'test_dataloader']:
        if split not in cfg:
            continue
        dataset_cfg = cfg[split].get('dataset')
        if isinstance(dataset_cfg, dict):
            dataset_cfg['data_root'] = data_root


def ensure_ann_pipeline(cfg: Config) -> None:
    """Ensure annotation loading exists for val/test pipelines."""

    def _patch_pipeline(dataloader_key: str):
        if dataloader_key not in cfg:
            return
        ds_cfg = cfg[dataloader_key].get('dataset', {})
        pipeline = ds_cfg.get('pipeline', None)
        if not isinstance(pipeline, list):
            return
        has_ann = any(
            step.get('type') == 'mmdet.LoadAnnotations'
            for step in pipeline
            if isinstance(step, dict))
        if has_ann:
            return
        new_pipe = []
        for step in pipeline:
            new_pipe.append(step.copy())
            if step.get('type') == 'mmdet.LoadImageFromFile':
                new_pipe.append(
                    dict(
                        type='mmdet.LoadAnnotations',
                        with_bbox=True,
                        box_type='qbox'))
                new_pipe.append(
                    dict(
                        type='ConvertBoxType',
                        box_type_mapping=dict(gt_bboxes='rbox')))
        ds_cfg['pipeline'] = new_pipe

    _patch_pipeline('val_dataloader')
    _patch_pipeline('test_dataloader')


def build_classes(cfg: Config) -> Optional[List[str]]:
    if 'test_dataloader' not in cfg:
        return None
    try:
        from mmengine.registry import DATASETS
        test_dataset = DATASETS.build(cfg.test_dataloader.dataset)
        meta = getattr(test_dataset, 'metainfo', None)
        classes = meta.get('classes') if meta else None
        if isinstance(classes, tuple):
            classes = list(classes)
        return classes
    except Exception:
        return None


def load_or_run_detections(pair: Dict, data_root: str,
                           score_thr: float) -> Dict:
    """Load detections.json if present; otherwise run a full test loop."""
    work_dir = pair.get('work_dir') or osp.join('./work_dirs',
                                                safe_name(pair['name']))
    det_path = osp.join(work_dir, 'detections.json')
    if osp.exists(det_path):
        data = load(det_path)
        if isinstance(data, dict) and data.get('results'):
            return data

    # fall back to running inference
    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(pair['config'])
    cfg.load_from = pair['ckpt']
    override_data_root(cfg, data_root)
    ensure_ann_pipeline(cfg)
    cfg.launcher = 'none'
    cfg.work_dir = work_dir
    os.makedirs(work_dir, exist_ok=True)

    out_pkl = osp.join(work_dir, f"{safe_name(pair['name'])}_results.pkl")
    from mmengine.evaluator import DumpResults
    runner = Runner.from_cfg(cfg) if 'runner_type' not in cfg else RUNNERS.build(
        cfg)
    runner.test_evaluator.metrics.append(DumpResults(out_file_path=out_pkl))
    metrics = runner.test()
    classes = build_classes(cfg)

    preds = load(out_pkl)
    xi = None
    try:
        xi = cfg.model.get('bbox_head', {}).get('nms_aqe_xi', None)
    except Exception:
        xi = None
    det_results = []
    for data_sample in preds:
        meta = getattr(data_sample, 'metainfo', {}) or {}
        pred = getattr(data_sample, 'pred_instances', None)
        if pred is None and isinstance(data_sample, dict):
            pred = data_sample.get('pred_instances', None)
            if not meta:
                meta = {k: v for k, v in data_sample.items() if k != 'pred_instances'}
        if pred is None:
            continue

        if isinstance(pred, dict):
            bboxes = pred.get('bboxes', None)
            scores = pred.get('scores', None)
            labels = pred.get('labels', None)
            fused = pred.get('fused_scores', pred.get('nms_scores', None))
        else:
            bboxes = getattr(pred, 'bboxes', None)
            scores = getattr(pred, 'scores', None)
            labels = getattr(pred, 'labels', None)
            fused = getattr(pred, 'fused_scores',
                            getattr(pred, 'nms_scores', None))

        if bboxes is None or scores is None or labels is None:
            continue

        img_path = meta.get('img_path') or meta.get('img_filename') or ''
        img_name = osp.basename(img_path) if img_path else str(
            meta.get('img_id', ''))

        records = []
        for i in range(len(bboxes)):
            score_val = float(scores[i])
            if score_val < score_thr:
                continue
            record = {
                'bbox': [float(x) for x in bboxes[i].tolist()],
                'score': score_val,
                'label': int(labels[i])
            }
            if classes:
                record['label_name'] = classes[int(labels[i])]
            if fused is not None:
                fused_score = float(fused[i])
                record['fused_score'] = fused_score
                if xi:
                    quality = max(0.0, (fused_score - score_val) / float(xi))
                    record['quality'] = quality
            records.append(record)

        det_results.append(
            dict(
                img_id=meta.get('img_id', None),
                img_name=img_name,
                img_path=img_path,
                preds=records))

    det_json = dict(
        config=pair['config'],
        checkpoint=pair['ckpt'],
        data_root=data_root,
        classes=classes,
        score_thr=score_thr,
        results=det_results,
        metrics=metrics)
    dump(det_json, det_path)
    return det_json


def resolve_img_path(img_name: str, img_path: str, hrsc_root: str) -> str:
    if img_path and osp.exists(img_path):
        return img_path
    candidates = []
    if img_path:
        candidates.append(img_path)
    candidates.append(osp.join(hrsc_root, 'FullDataSet', 'AllImages', img_name))
    candidates.append(osp.join(hrsc_root, 'AllImages', img_name))
    if '.' not in img_name:
        candidates.append(
            osp.join(hrsc_root, 'FullDataSet', 'AllImages', img_name + '.jpg'))
    for cand in candidates:
        if osp.exists(cand):
            return cand
    return candidates[0]


def rbox_to_poly(rbox: List[float]) -> np.ndarray:
    cx, cy, w, h, theta = rbox
    theta_rad = math.radians(theta)
    cos_t, sin_t = math.cos(theta_rad), math.sin(theta_rad)
    dx, dy = w * 0.5, h * 0.5
    corners = [(-dx, -dy), (-dx, dy), (dx, dy), (dx, -dy)]
    pts = []
    for x, y in corners:
        rx = cx + x * cos_t - y * sin_t
        ry = cy + x * sin_t + y * cos_t
        pts.append([rx, ry])
    return np.array(pts, dtype=np.float32)


def draw_dashed_ellipse(img: np.ndarray,
                        center: Tuple[float, float],
                        axes: Tuple[float, float],
                        angle: float = 0.0,
                        color=(0, 255, 0),
                        thickness: int = 2,
                        dash: int = 12,
                        gap: int = 8):
    # approximate dashed ellipse by small arcs
    num_pts = 360
    pts = []
    ang_rad = math.radians(angle)
    cos_a, sin_a = math.cos(ang_rad), math.sin(ang_rad)
    for t in np.linspace(0, 2 * math.pi, num_pts):
        x = axes[0] * math.cos(t)
        y = axes[1] * math.sin(t)
        rx = x * cos_a - y * sin_a + center[0]
        ry = x * sin_a + y * cos_a + center[1]
        pts.append((int(rx), int(ry)))
    for i in range(0, len(pts), dash + gap):
        p1 = pts[i]
        p2 = pts[(i + dash) % len(pts)]
        cv2.line(img, p1, p2, color, thickness, lineType=cv2.LINE_AA)


def draw_preds(base_img: np.ndarray,
               preds: List[Dict],
               color: Tuple[int, int, int],
               draw_quality: bool) -> np.ndarray:
    img = base_img.copy()
    for pred in preds:
        bbox = pred.get('bbox')
        if not bbox:
            continue
        poly = rbox_to_poly(bbox).astype(np.int32)
        cv2.polylines(img, [poly], True, color, thickness=2, lineType=cv2.LINE_AA)
        text = f"{pred.get('label_name','ship')} {pred.get('score',0):.2f}"
        if draw_quality and 'quality' in pred:
            text += f" q={pred['quality']:.2f}"
        pos = (int(poly[0][0]), int(poly[0][1]))
        cv2.putText(
            img,
            text,
            pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            thickness=1,
            lineType=cv2.LINE_AA)
    return img


def compute_diff_score(preds_a: List[Dict], preds_b: List[Dict]) -> float:
    n_a, n_b = len(preds_a), len(preds_b)
    diff_count = abs(n_a - n_b)
    area_a = sum(max(0.0, p['bbox'][2] * p['bbox'][3]) for p in preds_a)
    area_b = sum(max(0.0, p['bbox'][2] * p['bbox'][3]) for p in preds_b)
    area_diff = 0.0
    denom = max(area_a, area_b, 1e-6)
    area_diff = abs(area_a - area_b) / denom
    high_a = sum(1 for p in preds_a if p.get('score', 0) > 0.4)
    high_b = sum(1 for p in preds_b if p.get('score', 0) > 0.4)
    return diff_count + 0.5 * abs(high_a - high_b) + area_diff


def load_ellipse_json(path: Optional[str]) -> Dict[str, List[Dict]]:
    if not path or not osp.exists(path):
        return {}
    data = load(path)
    ell_map = defaultdict(list)
    if isinstance(data, list):
        entries = data
    else:
        entries = data.get('ellipses', [])
    for item in entries:
        name = item.get('img_name') or item.get('image') or ''
        if not name:
            continue
        for ell in item.get('ellipses', []):
            ell_map[name].append(ell)
    return ell_map


def auto_ellipses(preds_a: List[Dict], preds_b: List[Dict]) -> List[Dict]:
    if not preds_a and not preds_b:
        return []
    source = preds_b if len(preds_b) >= len(preds_a) else preds_a
    if not source:
        source = preds_a or preds_b
    top = sorted(source, key=lambda p: p.get('score', 0), reverse=True)[:1]
    ellipses = []
    for p in top:
        cx, cy, w, h, theta = p['bbox']
        ellipses.append(
            dict(
                center=[cx, cy],
                axes=[w * 0.6, h * 0.6],
                angle=theta,
                source='auto'))
    return ellipses


def main():
    args = parse_args()
    pairs = parse_pairs(args.pairs)
    os.makedirs(args.out_dir, exist_ok=True)
    subfig_root = osp.join(args.out_dir, 'subfigs')
    os.makedirs(subfig_root, exist_ok=True)

    # load detections
    method_results = {}
    for pair in pairs:
        det_json = load_or_run_detections(pair, args.hrsc_root, args.score_thr)
        method_results[pair['name']] = det_json

    # merge detections per image
    img_records = defaultdict(dict)  # img_name -> method -> preds
    img_paths = {}
    for method_name, det_data in method_results.items():
        for item in det_data.get('results', []):
            img_name = item.get('img_name') or osp.basename(
                item.get('img_path', ''))
            preds = [
                p for p in item.get('preds', [])
                if p.get('score', 0) >= args.score_thr
            ]
            img_records[img_name][method_name] = preds
            if img_name not in img_paths:
                img_paths[img_name] = item.get('img_path', '')

    # image list override
    selected_images: List[str] = []
    if args.image_list:
        if osp.exists(args.image_list):
            with open(args.image_list, 'r') as f:
                selected_images = [l.strip() for l in f.readlines() if l.strip()]
        else:
            selected_images = [p.strip() for p in args.image_list.split(',') if p.strip()]

    selection_reason = {}
    method_names = list(method_results.keys())
    rows, cols = parse_layout(args.layout)
    if rows == 0 or cols == 0:
        cols = max(1, len(method_names))
        rows = max(1, math.ceil(args.num_images / cols))

    if not selected_images:
        base = method_names[0]
        cmp_m = method_names[1] if len(method_names) > 1 else method_names[0]
        scores = []
        for img_name, preds_dict in img_records.items():
            diff = compute_diff_score(preds_dict.get(base, []),
                                      preds_dict.get(cmp_m, []))
            scores.append((diff, img_name, preds_dict))
        scores.sort(reverse=True, key=lambda x: x[0])
        selected_images = [img for _, img, _ in scores[:args.num_images]]
        for diff, img, preds_dict in scores[:args.num_images]:
            selection_reason[img] = dict(
                diff_score=diff,
                counts={
                    m: len(preds_dict.get(m, []))
                    for m in method_names
                })

    selected_images = selected_images[:rows * cols]

    ellipse_overrides = load_ellipse_json(args.ellipse_json)
    auto_ellipse_map = {}

    colors = [
        (255, 99, 71),  # tomato
        (65, 105, 225),  # royal blue
        (60, 179, 113),  # medium sea green
        (255, 165, 0),  # orange
        (186, 85, 211),  # medium orchid
    ]

    combined_panels = []
    combined_paths = []
    method_dirs = {
        name: osp.join(subfig_root, safe_name(name))
        for name in method_names
    }
    for d in method_dirs.values():
        os.makedirs(d, exist_ok=True)
    combined_dir = osp.join(subfig_root, 'combined')
    os.makedirs(combined_dir, exist_ok=True)

    for img_name in selected_images:
        resolved_path = resolve_img_path(img_name, img_paths.get(img_name, ''),
                                         args.hrsc_root)
        base_img = cv2.imread(resolved_path)
        if base_img is None:
            continue

        ellipses = list(ellipse_overrides.get(img_name, []))
        if args.auto_ellipse and len(method_names) >= 2:
            auto_ell = auto_ellipses(
                img_records.get(img_name, {}).get(method_names[0], []),
                img_records.get(img_name, {}).get(method_names[1], []))
            if auto_ell:
                auto_ellipse_map[img_name] = auto_ell
                ellipses.extend(auto_ell)

        per_method_imgs = []
        for idx, method_name in enumerate(method_names):
            preds = img_records.get(img_name, {}).get(method_name, [])
            colored = draw_preds(base_img, preds, colors[idx % len(colors)],
                                 bool(args.draw_quality))
            # draw ellipses
            for ell in ellipses:
                center = ell.get('center', [0, 0])
                axes = ell.get('axes', [20, 10])
                angle = ell.get('angle', 0.0)
                draw_dashed_ellipse(
                    colored,
                    (center[0], center[1]),
                    (axes[0], axes[1]),
                    angle=angle,
                    color=(0, 255, 0),
                    thickness=2)
            cv2.putText(
                colored,
                method_name,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                thickness=2,
                lineType=cv2.LINE_AA)
            out_path = osp.join(method_dirs[method_name],
                                f'{osp.splitext(img_name)[0]}.png')
            cv2.imwrite(out_path, colored)
            per_method_imgs.append(colored)

        # stack horizontally for the panel
        if not per_method_imgs:
            continue
        # resize to consistent height
        resized = []
        for pm in per_method_imgs:
            h, w = pm.shape[:2]
            scale = args.panel_height / max(h, 1)
            new_w, new_h = int(w * scale), int(h * scale)
            resized.append(cv2.resize(pm, (new_w, new_h)))
        panel = np.concatenate(resized, axis=1)
        panel_path = osp.join(combined_dir, f'{osp.splitext(img_name)[0]}.png')
        cv2.imwrite(panel_path, panel)
        combined_panels.append(panel)
        combined_paths.append(panel_path)

    if not combined_panels:
        raise RuntimeError('No panels were generated; check detections or image paths.')

    # normalize panel sizes for montage
    target_h = args.panel_height
    target_w = max(p.shape[1] for p in combined_panels)
    normalized = []
    for p in combined_panels:
        h, w = p.shape[:2]
        scale = target_h / max(h, 1)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(p, (new_w, new_h))
        canvas = np.ones((target_h, target_w, 3), dtype=np.uint8) * 255
        canvas[0:new_h, 0:new_w] = resized
        normalized.append(canvas)

    # build grid
    montage_h = rows * target_h
    montage_w = cols * target_w
    montage = np.ones((montage_h, montage_w, 3), dtype=np.uint8) * 255
    for idx, panel in enumerate(normalized[:rows * cols]):
        r = idx // cols
        c = idx % cols
        y0, y1 = r * target_h, (r + 1) * target_h
        x0, x1 = c * target_w, (c + 1) * target_w
        montage[y0:y1, x0:x1] = panel
    montage_path = osp.join(args.out_dir, 'grid_montage.png')
    cv2.imwrite(montage_path, montage)

    # dump metadata
    detections_dump = dict(methods=method_names, images=[])
    for img_name in selected_images:
        detections_dump['images'].append(
            dict(
                img_name=img_name,
                img_path=resolve_img_path(img_name, img_paths.get(img_name, ''),
                                          args.hrsc_root),
                preds=img_records.get(img_name, {})))
    dump_path = osp.join(args.out_dir, 'detections_dump.json')
    dump(detections_dump, dump_path)

    selected_info = dict(
        layout=args.layout,
        methods=method_names,
        selected=[
            dict(img_name=img, reason=selection_reason.get(img, {}))
            for img in selected_images
        ])
    dump(selected_info, osp.join(args.out_dir, 'selected_images.json'))

    if auto_ellipse_map:
        dump(auto_ellipse_map, osp.join(args.out_dir, 'ellipse_annotations_auto.json'))

    print(f'Montage saved to {montage_path}')
    print(f'Sub-figures under {subfig_root}')
    print(f'Detections dump saved to {dump_path}')


if __name__ == '__main__':
    main()
