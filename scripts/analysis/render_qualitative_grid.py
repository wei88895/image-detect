from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont, ImageOps

from common import WarningCollector, load_summary_rows, parse_bool, parse_float


TILE_SIZE = (420, 300)
HEADER_HEIGHT = 34
MARGIN = 16


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Render qualitative comparison grids from existing vis outputs.')
    parser.add_argument('--summary', required=True, help='plot_ready_summary.csv or json')
    parser.add_argument('--out-dir', required=True, help='Directory for qualitative figures')
    parser.add_argument('--cases', nargs='*', default=None, help='Optional case ids to render')
    parser.add_argument('--num-cases', type=int, default=4, help='Number of cases when auto-selecting')
    parser.add_argument(
        '--data-root',
        default='data/hrsc2016',
        help='HRSC2016 root. The script will look under FullDataSet/AllImages and Annotations.')
    parser.add_argument(
        '--experiment-names',
        nargs='*',
        default=None,
        help='Optional experiment names to force into the comparison columns.')
    parser.add_argument(
        '--custom-column',
        action='append',
        default=[],
        help='Extra LABEL=VIS_DIR column, e.g. img_phi=output_tmp/vis')
    parser.add_argument(
        '--warnings-path',
        default=None,
        help='Optional warnings file. Defaults to <out-dir>/plotting_warnings.txt')
    return parser.parse_args()


def ensure_hrsc_paths(data_root: Path) -> Tuple[Path, Path]:
    if (data_root / 'AllImages').is_dir() and (data_root / 'Annotations').is_dir():
        return data_root / 'AllImages', data_root / 'Annotations'
    return data_root / 'FullDataSet' / 'AllImages', data_root / 'FullDataSet' / 'Annotations'


def box_to_polygon(cx: float, cy: float, width: float, height: float, angle: float):
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    dx = width / 2.0
    dy = height / 2.0
    corners = [(-dx, -dy), (dx, -dy), (dx, dy), (-dx, dy)]
    points = []
    for x_value, y_value in corners:
        points.append((
            cx + x_value * cos_a - y_value * sin_a,
            cy + x_value * sin_a + y_value * cos_a,
        ))
    return points


def load_gt_image(case_id: str, data_root: Path, warnings: WarningCollector) -> Optional[Image.Image]:
    image_root, annotation_root = ensure_hrsc_paths(data_root)
    image_path = next(iter(sorted(image_root.glob(f'{case_id}.*'))), None)
    annotation_path = annotation_root / f'{case_id}.xml'
    if image_path is None or not annotation_path.is_file():
        warnings.add('fig07', f'missing GT source for case {case_id}')
        return None

    image = Image.open(image_path).convert('RGB')
    draw = ImageDraw.Draw(image)
    tree = ET.parse(annotation_path)
    root = tree.getroot()
    for obj in root.findall('.//HRSC_Object'):
        cx = float(obj.findtext('mbox_cx', '0'))
        cy = float(obj.findtext('mbox_cy', '0'))
        width = float(obj.findtext('mbox_w', '0'))
        height = float(obj.findtext('mbox_h', '0'))
        angle = float(obj.findtext('mbox_ang', '0'))
        polygon = box_to_polygon(cx, cy, width, height, angle)
        draw.line(polygon + [polygon[0]], fill=(255, 80, 80), width=3)
    return image


def find_case_image(vis_dir: str, case_id: str) -> Optional[Path]:
    candidates = sorted(Path(vis_dir).glob(f'*_{case_id}.png'))
    return candidates[0] if candidates else None


def fit_tile(image: Image.Image, title: str, font: ImageFont.ImageFont) -> Image.Image:
    canvas = Image.new('RGB', (TILE_SIZE[0], TILE_SIZE[1] + HEADER_HEIGHT), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, TILE_SIZE[0], HEADER_HEIGHT], fill='#f3f3f3')
    draw.text((10, 9), title, fill='black', font=font)
    fitted = ImageOps.contain(image, TILE_SIZE)
    offset_x = (TILE_SIZE[0] - fitted.width) // 2
    offset_y = HEADER_HEIGHT + (TILE_SIZE[1] - fitted.height) // 2
    canvas.paste(fitted, (offset_x, offset_y))
    return canvas


def choose_auto_columns(rows: Sequence[Dict[str, object]],
                        warnings: WarningCollector) -> List[Tuple[str, str]]:
    columns: List[Tuple[str, str]] = []
    retinanet = [
        row for row in rows
        if row.get('model_family') == 'retinanet' and row.get('best_vis_dir')
    ]
    redet_plain = [
        row for row in rows
        if row.get('model_family') == 'redet' and row.get('method_group') == 'plain'
        and row.get('best_vis_dir')
    ]
    redet_best = [
        row for row in rows
        if row.get('model_family') == 'redet' and row.get('method_group') == 'kd+re'
        and row.get('best_vis_dir')
    ]
    if retinanet:
        best = max(retinanet, key=lambda item: parse_float(item.get('best_mAP')) or -1.0)
        columns.append((str(best.get('short_label')), str(best.get('best_vis_dir'))))
    if redet_plain:
        best = max(redet_plain, key=lambda item: parse_float(item.get('best_mAP')) or -1.0)
        columns.append((str(best.get('short_label')), str(best.get('best_vis_dir'))))
    else:
        warnings.add('fig07', 'ReDet plain vis not found; qualitative grid will skip that column')
    if redet_best:
        best = max(redet_best, key=lambda item: parse_float(item.get('best_mAP')) or -1.0)
        columns.append((str(best.get('short_label')), str(best.get('best_vis_dir'))))
    return columns


def collect_columns(rows: Sequence[Dict[str, object]],
                    args: argparse.Namespace,
                    warnings: WarningCollector) -> List[Tuple[str, Optional[str]]]:
    columns: List[Tuple[str, Optional[str]]] = [('GT', None)]
    if args.experiment_names:
        index = {str(row.get('experiment_name')): row for row in rows}
        for name in args.experiment_names:
            row = index.get(name)
            if row is None or not row.get('best_vis_dir'):
                warnings.add('fig07', f'custom experiment column missing vis: {name}')
                continue
            columns.append((str(row.get('short_label')), str(row.get('best_vis_dir'))))
    else:
        columns.extend(choose_auto_columns(rows, warnings))
    for item in args.custom_column:
        if '=' not in item:
            warnings.add('fig07', f'ignore malformed custom column: {item}')
            continue
        label, vis_dir = item.split('=', 1)
        columns.append((label.strip(), vis_dir.strip()))
    return columns


def select_cases(columns: Sequence[Tuple[str, Optional[str]]],
                 explicit_cases: Optional[Sequence[str]],
                 num_cases: int,
                 warnings: WarningCollector) -> List[str]:
    if explicit_cases:
        return [str(case_id) for case_id in explicit_cases]
    case_sets: List[set[str]] = []
    for _, vis_dir in columns:
        if not vis_dir:
            continue
        case_ids = set()
        for image_path in Path(vis_dir).glob('*.png'):
            parts = image_path.stem.split('_')
            if parts:
                case_ids.add(parts[-1])
        if case_ids:
            case_sets.append(case_ids)
    if not case_sets:
        warnings.add('fig07', 'no qualitative vis directories found')
        return []
    common_cases = sorted(set.intersection(*case_sets))
    if not common_cases:
        warnings.add('fig07', 'no common case ids across qualitative columns')
        common_cases = sorted(set.union(*case_sets))
    return common_cases[:max(1, num_cases)]


def save_image(image: Image.Image, base_path: Path) -> List[str]:
    outputs = []
    png_path = base_path.with_suffix('.png')
    pdf_path = base_path.with_suffix('.pdf')
    image.save(png_path)
    image.save(pdf_path, resolution=300.0)
    outputs.extend([str(png_path.resolve()), str(pdf_path.resolve())])
    return outputs


def render_case(case_id: str,
                columns: Sequence[Tuple[str, Optional[str]]],
                data_root: Path,
                out_dir: Path,
                font: ImageFont.ImageFont,
                warnings: WarningCollector) -> List[str]:
    tiles: List[Image.Image] = []
    gt_image = load_gt_image(case_id, data_root, warnings)
    if gt_image is None:
        return []
    tiles.append(fit_tile(gt_image, 'GT', font))
    for label, vis_dir in columns[1:]:
        if vis_dir is None:
            continue
        image_path = find_case_image(vis_dir, case_id)
        if image_path is None:
            warnings.add('fig07', f'missing qualitative image for case {case_id} in {vis_dir}')
            continue
        tiles.append(fit_tile(Image.open(image_path).convert('RGB'), label, font))
    if len(tiles) < 2:
        warnings.add('fig07', f'not enough columns for case {case_id}')
        return []
    canvas = Image.new('RGB', (
        len(tiles) * TILE_SIZE[0] + (len(tiles) + 1) * MARGIN,
        TILE_SIZE[1] + HEADER_HEIGHT + 2 * MARGIN,
    ), 'white')
    for index, tile in enumerate(tiles):
        canvas.paste(tile, (MARGIN + index * (TILE_SIZE[0] + MARGIN), MARGIN))
    return save_image(canvas, out_dir / f'fig07_qualitative_comparison_{case_id}')


def render_grid(case_ids: Sequence[str],
                columns: Sequence[Tuple[str, Optional[str]]],
                data_root: Path,
                out_dir: Path,
                font: ImageFont.ImageFont,
                warnings: WarningCollector) -> List[str]:
    rows: List[List[Image.Image]] = []
    for case_id in case_ids:
        row_tiles: List[Image.Image] = []
        gt_image = load_gt_image(case_id, data_root, warnings)
        if gt_image is None:
            continue
        row_tiles.append(fit_tile(gt_image, f'GT | {case_id}', font))
        for label, vis_dir in columns[1:]:
            if vis_dir is None:
                continue
            image_path = find_case_image(vis_dir, case_id)
            if image_path is None:
                warnings.add('fig07', f'missing grid image for case {case_id} in {vis_dir}')
                continue
            row_tiles.append(fit_tile(Image.open(image_path).convert('RGB'), f'{label} | {case_id}', font))
        if len(row_tiles) >= 2:
            rows.append(row_tiles)
    if not rows:
        warnings.add('fig07', 'no qualitative rows rendered; skip grid')
        return []
    num_cols = max(len(row_tiles) for row_tiles in rows)
    num_rows = len(rows)
    canvas = Image.new('RGB', (
        num_cols * TILE_SIZE[0] + (num_cols + 1) * MARGIN,
        num_rows * (TILE_SIZE[1] + HEADER_HEIGHT) + (num_rows + 1) * MARGIN,
    ), 'white')
    for row_index, row_tiles in enumerate(rows):
        for col_index, tile in enumerate(row_tiles):
            x_value = MARGIN + col_index * (TILE_SIZE[0] + MARGIN)
            y_value = MARGIN + row_index * (TILE_SIZE[1] + HEADER_HEIGHT + MARGIN)
            canvas.paste(tile, (x_value, y_value))
    return save_image(canvas, out_dir / 'fig07_qualitative_grid')


def main() -> None:
    args = parse_args()
    rows = load_summary_rows(args.summary)
    warnings = WarningCollector()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings_path = Path(args.warnings_path) if args.warnings_path else Path(args.summary).resolve().parent / 'plotting_warnings.txt'
    font = ImageFont.load_default()
    columns = collect_columns(rows, args, warnings)
    case_ids = select_cases(columns, args.cases, args.num_cases, warnings)
    outputs: List[str] = []
    data_root = Path(args.data_root)
    for case_id in case_ids:
        outputs.extend(render_case(case_id, columns, data_root, out_dir, font, warnings))
    outputs.extend(render_grid(case_ids, columns, data_root, out_dir, font, warnings))
    warnings.write(warnings_path, append=True)
    print(f'Generated {len(outputs)} qualitative files under {out_dir.resolve()}')
    print(f'Warnings appended to {warnings_path.resolve()}')


if __name__ == '__main__':
    main()
