"""Box geometry, anchor grids, differentiable decoding and classwise NMS."""
import math
import torch


def box_iou(a, b):
    area_a = (a[:, 2:]-a[:, :2]).clamp_min(0).prod(-1)
    area_b = (b[:, 2:]-b[:, :2]).clamp_min(0).prod(-1)
    intersection = (torch.minimum(a[:, None, 2:], b[None, :, 2:])-torch.maximum(a[:, None, :2], b[None, :, :2])).clamp_min(0).prod(-1)
    return intersection/(area_a[:, None]+area_b[None]-intersection).clamp_min(1e-8)


def decode(output, config):
    boxes, anchors, objects, classes = [], [], [], []
    for i, level in enumerate(output['levels']):
        n, _, h, w = level['box'].shape
        a, k = len(config.anchor_ratios), config.num_classes
        stride = float(2**(i+1))
        y, x = torch.meshgrid(torch.arange(h, device=level['box'].device), torch.arange(w, device=level['box'].device), indexing='ij')
        grid = torch.stack((x, y), -1).float()[None, :, :, None]
        sizes = torch.tensor([[config.anchor_sizes[i]*math.sqrt(r), config.anchor_sizes[i]/math.sqrt(r)]
                              for r in config.anchor_ratios], device=grid.device)
        raw = level['box'].reshape(n, a, 4, h, w).permute(0, 3, 4, 1, 2).float()
        center = (raw[..., :2].sigmoid()*2-.5+grid)*stride
        wh = raw[..., 2:].clamp(-8, 8).exp()*sizes
        boxes.append(torch.cat((center-wh/2, center+wh/2), -1).reshape(n, -1, 4))
        ac = (grid+.5)*stride
        aw = sizes[None, None, None]
        anchors.append(torch.cat((ac-aw/2, ac+aw/2), -1).reshape(-1, 4))
        objects.append(level['objectness'].permute(0, 2, 3, 1).reshape(n, -1).float())
        classes.append(level['classes'].reshape(n, a, k, h, w).permute(0, 3, 4, 1, 2).reshape(n, -1, k).float())
    return {'boxes': torch.cat(boxes, 1), 'anchors': torch.cat(anchors),
            'objectness': torch.cat(objects, 1), 'classes': torch.cat(classes, 1)}


def nms(boxes, scores, threshold=.5):
    # Stock torchvision CPU/CUDA op, no separate custom extension build.
    # Installation errors are not silently hidden by changing the algorithm.
    from torchvision.ops import nms as torchvision_nms
    return torchvision_nms(boxes.float(), scores.float(), threshold)


def class_nms(boxes, scores, labels, threshold=.5, max_detections=300):
    keep = []
    for label in labels.unique():
        subset = torch.where(labels == label)[0]
        keep.append(subset[nms(boxes[subset], scores[subset], threshold)])
    if not keep:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
    keep = torch.cat(keep)
    return keep[scores[keep].argsort(descending=True)[:max_detections]]


@torch.no_grad()
def detections(decoded, index, shape, score_threshold=.001, nms_iou=.5, max_detections=300, pre_nms_topk=3000):
    if not 0 <= score_threshold <= 1 or not 0 <= nms_iou <= 1 or min(max_detections, pre_nms_topk) < 1:
        raise ValueError('Invalid prediction thresholds or limits')
    probabilities = decoded['objectness'][index].sigmoid()[:, None]*decoded['classes'][index].sigmoid()
    scores, labels = probabilities.max(-1)
    valid = scores >= score_threshold
    boxes, scores, labels = decoded['boxes'][index][valid].clone(), scores[valid], labels[valid]
    top = scores.argsort(descending=True)[:pre_nms_topk]
    boxes, scores, labels = boxes[top], scores[top], labels[top]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, shape[1])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, shape[0])
    valid = ((boxes[:, 2:]-boxes[:, :2]) >= 1).all(-1) & torch.isfinite(boxes).all(-1)
    boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
    keep = class_nms(boxes, scores, labels, nms_iou, max_detections)
    return {'boxes': boxes[keep], 'scores': scores[keep], 'labels': labels[keep]}
