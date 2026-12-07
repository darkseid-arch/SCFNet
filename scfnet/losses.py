"""EIoU regression and the paper's focal-modulated BCE terms."""
import torch
from torch.nn import functional as F
from .boxes import box_iou


def eiou(prediction, target):
    psize = (prediction[:, 2:]-prediction[:, :2]).clamp_min(1e-6)
    tsize = (target[:, 2:]-target[:, :2]).clamp_min(1e-6)
    intersection = (torch.minimum(prediction[:, 2:], target[:, 2:])-torch.maximum(prediction[:, :2], target[:, :2])).clamp_min(0).prod(-1)
    iou = intersection/(psize.prod(-1)+tsize.prod(-1)-intersection).clamp_min(1e-8)
    enclosing = (torch.maximum(prediction[:, 2:], target[:, 2:])-torch.minimum(prediction[:, :2], target[:, :2])).clamp_min(1e-6)
    center_p, center_t = (prediction[:, :2]+prediction[:, 2:])/2, (target[:, :2]+target[:, 2:])/2
    center = (center_p-center_t).square().sum(-1)/enclosing.square().sum(-1).clamp_min(1e-8)
    size = ((psize-tsize).square()/enclosing.square()).sum(-1)
    return 1-iou+center+size


def focal_bce(logits, target, gamma=2., epsilon=1e-6):
    loss = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction='none')
    return ((1+epsilon-(-loss).exp())**gamma*loss).mean() if loss.numel() else logits.sum()*0


@torch.no_grad()
def assign(anchors, target, positive_iou=.5, negative_iou=.4):
    count = len(anchors)
    matched = torch.full((count,), -1, dtype=torch.long, device=anchors.device)
    center = (anchors[:, :2]+anchors[:, 2:])/2
    rect = target['valid_rect']
    valid = ((center >= rect[:2]) & (center < rect[2:])).all(-1)
    if not target['boxes'].numel():
        return matched, valid
    valid_ids = torch.where(valid)[0]
    if len(valid_ids) < len(target['boxes']):
        raise ValueError('Too few valid anchors for objects in crop')
    overlaps = box_iou(anchors[valid], target['boxes'])
    best_iou, best_gt = overlaps.max(1)
    positive = best_iou >= positive_iou
    matched[valid_ids[positive]] = best_gt[positive]
    negative = torch.zeros(count, dtype=torch.bool, device=anchors.device)
    negative[valid_ids[best_iou < negative_iou]] = True
    # Reserve a distinct best remaining anchor for every object, including
    # targets with weak initial overlap. Existing positives are reassigned
    # where necessary; each reserved object remains represented.
    used = torch.zeros(len(valid_ids), dtype=torch.bool, device=anchors.device)
    quality = overlaps.max(0).values.argsort(descending=True)
    for gt in quality:
        candidate = overlaps[:, gt].masked_fill(used, -1).argmax()
        used[candidate] = True
        anchor = valid_ids[candidate]
        matched[anchor] = gt
        negative[anchor] = False
    return matched, negative


def detection_loss(decoded, targets, classes, options):
    if not 0 <= options.get('negative_iou', .4) < options.get('positive_iou', .5) <= 1:
        raise ValueError('Require 0<=negative_iou<positive_iou<=1')
    terms = []
    for i, target in enumerate(targets):
        matched, negative = assign(decoded['anchors'], target, options.get('positive_iou', .5), options.get('negative_iou', .4))
        positive = matched >= 0
        zero = decoded['boxes'][i].sum()*0
        gamma, epsilon = options.get('focal_gamma', 2.), options.get('focal_epsilon', 1e-6)
        if positive.any():
            selected = matched[positive]
            regression = eiou(decoded['boxes'][i, positive], target['boxes'][selected]).mean()
            labels = F.one_hot(target['labels'][selected], classes).float()
            classification = focal_bce(decoded['classes'][i, positive], labels, gamma, epsilon)
            objectness = focal_bce(decoded['objectness'][i, positive], torch.ones_like(decoded['objectness'][i, positive]), gamma, epsilon)
        else:
            regression = zero
            classification = decoded['classes'][i].sum()*0
            objectness = decoded['objectness'][i].sum()*0
        noobject = focal_bce(decoded['objectness'][i, negative], torch.zeros_like(decoded['objectness'][i, negative]), gamma, epsilon)
        terms.append(torch.stack((regression, objectness, noobject, classification)))
    averaged = torch.stack(terms).mean(0)
    weights = averaged.new_tensor(options.get('loss_weights', [1., 1., 1., 1.]))
    if weights.shape != (4,) or (weights < 0).any():
        raise ValueError('loss_weights must contain four nonnegative values')
    return (averaged*weights).sum(), dict(zip(('eiou', 'objectness', 'noobject', 'classification'), averaged.detach().cpu().tolist()))
