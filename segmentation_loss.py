"""Memory-bounded mask loss with optional, unreduced focal classification."""
import torch
import math
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from ultralytics.utils.loss import v8SegmentationLoss
from ultralytics.utils.ops import xyxy2xywh


class FocalClassificationLoss(nn.Module):
    """Unreduced sigmoid focal BCE, retaining YOLO's quality-weighted soft targets."""
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        if not math.isfinite(gamma) or gamma < 0:
            raise ValueError('Focal gamma must be finite and nonnegative')
        values = None if alpha is None else torch.as_tensor(alpha, dtype=torch.float32).flatten()
        if values is not None and (len(values) not in (1,7) or not torch.isfinite(values).all()
                                   or (values < 0).any() or (values > 1).any()):
            raise ValueError('Focal alpha must have one or seven finite values in [0,1]')
        self.gamma = gamma
        self.register_buffer('alpha', values)

    def forward(self, logits, targets):
        loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        if self.gamma:
            probability = logits.float().sigmoid() if logits.dtype in (torch.float16,torch.bfloat16) else logits.sigmoid()
            correct_probability = targets * probability + (1-targets) * (1-probability)
            loss = loss * (1-correct_probability).clamp_min(torch.finfo(probability.dtype).eps).pow(self.gamma)
        if self.alpha is not None:
            loss = loss * (targets*self.alpha + (1-targets)*(1-self.alpha))
        return loss


class CheckpointedSegmentationLoss(v8SegmentationLoss):
    anchor_chunk_size = 8

    def __init__(self, model, *, focal_loss=False, focal_gamma=2.0, focal_alpha=None):
        super().__init__(model)
        if focal_loss:
            self.bce = FocalClassificationLoss(focal_gamma, focal_alpha).to(self.device)

    def _chunk_loss(self, proto, coefficients, indices, boxes, areas, image_masks):
        targets = ((image_masks == (indices + 1).view(-1, 1, 1)).float()
                   if self.overlap else image_masks[indices])
        return self.single_mask_loss(targets, coefficients, proto, boxes, areas)

    def calculate_segmentation_loss(self, fg_mask, masks, target_gt_idx, target_bboxes,
                                    batch_idx, proto, pred_masks, imgsz):
        _, _, height, width = proto.shape
        normalized = target_bboxes / imgsz[[1, 0, 1, 0]]
        areas = xyxy2xywh(normalized)[..., 2:].prod(2)
        boxes = normalized * torch.tensor([width, height, width, height], device=proto.device)
        loss = 0
        for index in range(len(proto)):
            foreground = fg_mask[index]
            if not foreground.any():
                loss += (proto[index] * 0).sum() + (pred_masks[index] * 0).sum()
                continue
            coefficients = pred_masks[index][foreground]
            indices = target_gt_idx[index][foreground]
            selected_boxes, selected_areas = boxes[index][foreground], areas[index][foreground]
            image_masks = masks[index] if self.overlap else masks[batch_idx.view(-1) == index]
            for start in range(0, len(indices), self.anchor_chunk_size):
                end = start + self.anchor_chunk_size
                arguments = (proto[index], coefficients[start:end], indices[start:end],
                             selected_boxes[start:end], selected_areas[start:end], image_masks)
                if torch.is_grad_enabled():
                    loss += checkpoint(self._chunk_loss, *arguments, use_reentrant=False)
                else:
                    loss += self._chunk_loss(*arguments)
        return loss / fg_mask.sum()
