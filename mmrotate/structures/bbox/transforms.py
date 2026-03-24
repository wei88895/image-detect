# Copyright (c) OpenMMLab. All rights reserved.
from typing import Sequence, Tuple, Union

import cv2
import numpy as np
import torch


def norm_angle(angle, angle_range):
    """Limit the range of angles.

    Args:
        angle (ndarray): shape(n, ).
        angle_range (Str): angle representations.

    Returns:
        angle (ndarray): shape(n, ).
    """
    if angle_range == 'oc':
        return angle
    elif angle_range == 'le135':
        return (angle + np.pi / 4) % np.pi - np.pi / 4
    elif angle_range == 'le90':
        return (angle + np.pi / 2) % np.pi - np.pi / 2
    elif angle_range == 'r360':
        return (angle + np.pi) % (2 * np.pi) - np.pi
    else:
        print('Not yet implemented.')


def gaussian2bbox(gmm):
    """Convert Gaussian distribution to polygons by SVD.

    Args:
        gmm (dict[str, torch.Tensor]): Dict of Gaussian distribution.

    Returns:
        torch.Tensor: Polygons.
    """
    try:
        from torch_batch_svd import svd
    except ImportError:
        svd = None
    L = 3
    var = gmm.var
    mu = gmm.mu
    assert mu.size()[1:] == (1, 2)
    assert var.size()[1:] == (1, 2, 2)
    T = mu.size()[0]
    var = var.squeeze(1)
    if svd is None:
        raise ImportError('Please install torch_batch_svd first.')
    U, s, Vt = svd(var)
    size_half = L * s.sqrt().unsqueeze(1).repeat(1, 4, 1)
    mu = mu.repeat(1, 4, 1)
    dx_dy = size_half * torch.tensor([[-1, 1], [1, 1], [1, -1], [-1, -1]],
                                     dtype=torch.float32,
                                     device=size_half.device)
    bboxes = (mu + dx_dy.matmul(Vt.transpose(1, 2))).reshape(T, 8)

    return bboxes


def gt2gaussian(target):
    """Convert polygons to Gaussian distributions.

    Args:
        target (torch.Tensor): Polygons with shape (N, 8).

    Returns:
        dict[str, torch.Tensor]: Gaussian distributions.
    """
    L = 3
    center = torch.mean(target, dim=1)
    edge_1 = target[:, 1, :] - target[:, 0, :]
    edge_2 = target[:, 2, :] - target[:, 1, :]
    w = (edge_1 * edge_1).sum(dim=-1, keepdim=True)
    w_ = w.sqrt()
    h = (edge_2 * edge_2).sum(dim=-1, keepdim=True)
    diag = torch.cat([w, h], dim=-1).diag_embed() / (4 * L * L)
    cos_sin = edge_1 / w_
    neg = torch.tensor([[1, -1]], dtype=torch.float32).to(cos_sin.device)
    R = torch.stack([cos_sin * neg, cos_sin[..., [1, 0]]], dim=-2)

    return (center, R.matmul(diag).matmul(R.transpose(-1, -2)))


def distance2obb(points: torch.Tensor,
                 distance: torch.Tensor,
                 angle_version: str = 'oc'):
    """Convert distance angle to rotated boxes.

    Args:
        points (Tensor): Shape (B, N, 2) or (N, 2).
        distance (Tensor): Distance from the given point to 4
            boundaries and angle (left, top, right, bottom, angle).
            Shape (B, N, 5) or (N, 5)
        angle_version: angle representations.
    Returns:
        dict[str, torch.Tensor]: Gaussian distributions.
    """
    distance, angle = distance.split([4, 1], dim=-1)

    cos_angle, sin_angle = torch.cos(angle), torch.sin(angle)

    rot_matrix = torch.cat([cos_angle, -sin_angle, sin_angle, cos_angle],
                           dim=-1)
    rot_matrix = rot_matrix.reshape(*rot_matrix.shape[:-1], 2, 2)

    wh = distance[..., :2] + distance[..., 2:]
    offset_t = (distance[..., 2:] - distance[..., :2]) / 2
    offset_t = offset_t.unsqueeze(-1)
    offset = torch.matmul(rot_matrix, offset_t).squeeze(-1)
    ctr = points[..., :2] + offset

    angle_regular = norm_angle(angle, angle_version)
    return torch.cat([ctr, wh, angle_regular], dim=-1)


def get_keep_shape_rotation_matrix(
        img_shape: Sequence[int],
        angle: float,
        dtype: torch.dtype = torch.float32,
        device: Union[str, torch.device, None] = None) -> torch.Tensor:
    """Build the keep-shape rotation matrix used by ``mmcv.imrotate``.

    The returned matrix rotates around ``((W - 1) / 2, (H - 1) / 2)`` and
    keeps the image shape unchanged, which matches ``auto_bound=False``.

    Args:
        img_shape (Sequence[int]): Image shape in ``(h, w)`` or ``(h, w, c)``.
        angle (float): Clockwise rotation angle in degrees.
        dtype (torch.dtype): Output dtype. Defaults to ``torch.float32``.
        device (str or torch.device, optional): Output device.

    Returns:
        Tensor: Homography matrix with shape ``(3, 3)``.
    """
    height, width = img_shape[:2]
    center = ((width - 1) * 0.5, (height - 1) * 0.5)
    rotation = cv2.getRotationMatrix2D(center, -float(angle), 1.0)
    rotation = np.concatenate(
        [rotation, np.array([[0., 0., 1.]], dtype=np.float32)], axis=0)
    return torch.tensor(rotation, dtype=dtype, device=device)


def regularize_rboxes(boxes: torch.Tensor,
                      angle_version: str = 'le90') -> torch.Tensor:
    """Regularize rotated boxes to a canonical angle representation."""
    from .rotated_boxes import RotatedBoxes

    regularized = RotatedBoxes(boxes.clone())
    regularized.regularize_boxes(angle_version)
    return regularized.tensor


def rotate_rboxes_keep_shape(boxes: Union[torch.Tensor, object],
                             img_shape: Sequence[int],
                             angle: float,
                             angle_version: str = 'le90') -> torch.Tensor:
    """Rotate rotated boxes with the same geometry as keep-shape image rotate.

    Args:
        boxes (Tensor or RotatedBoxes): Boxes with shape ``(N, 5)``.
        img_shape (Sequence[int]): Image shape in ``(h, w)`` or ``(h, w, c)``.
        angle (float): Clockwise rotation angle in degrees.
        angle_version (str): Angle regularization scheme.

    Returns:
        Tensor: Rotated boxes with shape ``(N, 5)``.
    """
    from .rotated_boxes import RotatedBoxes

    tensor = boxes.tensor if hasattr(boxes, 'tensor') else boxes
    if tensor.numel() == 0:
        return tensor.clone()
    rotation = get_keep_shape_rotation_matrix(
        img_shape, angle, dtype=tensor.dtype, device=tensor.device)
    rotated = RotatedBoxes(tensor.clone())
    rotated.project_(rotation)
    rotated.regularize_boxes(angle_version)
    return rotated.tensor


def filter_rboxes_inside(boxes: torch.Tensor,
                         img_shape: Tuple[int, int],
                         min_size: float = 1.) -> Tuple[torch.Tensor, torch.Tensor]:
    """Filter rotated boxes whose centers fall outside the image.

    Args:
        boxes (Tensor): Rotated boxes with shape ``(N, 5)``.
        img_shape (Tuple[int, int]): Image shape in ``(h, w)``.
        min_size (float): Minimum width / height to keep. Defaults to 1.

    Returns:
        tuple[Tensor, Tensor]: Filtered boxes and the boolean keep mask.
    """
    if boxes.numel() == 0:
        keep = boxes.new_zeros((0, ), dtype=torch.bool)
        return boxes, keep

    height, width = img_shape[:2]
    keep = (
        (boxes[:, 0] >= 0) & (boxes[:, 0] < width) &
        (boxes[:, 1] >= 0) & (boxes[:, 1] < height) &
        (boxes[:, 2] >= min_size) & (boxes[:, 3] >= min_size))
    return boxes[keep], keep
