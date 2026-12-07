"""Original-size tiled box prediction, global duplicate suppression and export."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F
from .boxes import decode, detections, class_nms


def positions(length, size, stride):
    if length <= size:
        return [0]
    values = list(range(0, length-size+1, stride))
    if values[-1] != length-size:
        values.append(length-size)
    return values


@torch.no_grad()
def predict(model, image, precision, size=512, overlap=128, mode='tile', score_threshold=.001,
            nms_iou=.5, max_detections=1000, pre_nms_topk=3000):
    if image.ndim != 3 or size < 32 or not 0 <= overlap < size:
        raise ValueError('Use CHW imagery, size>=32 and 0<=overlap<size')
    model.eval()
    device = next(model.parameters()).device
    image = image.detach().cpu()
    h, w = image.shape[-2:]
    results = []
    if mode == 'resize':
        x = F.interpolate(image[None], size=(size, size), mode='bilinear', align_corners=False).to(device)
        with precision.autocast():
            output = model(x)
        result = detections(decode(output, model.config), 0, (size, size), score_threshold,
                            nms_iou, max_detections, pre_nms_topk)
        result['boxes'] *= result['boxes'].new_tensor([w/size, h/size, w/size, h/size])
        return {key: value.cpu() for key, value in result.items()}
    if mode != 'tile':
        raise ValueError('mode must be tile or resize')
    for top in positions(h, size, size-overlap):
        for left in positions(w, size, size-overlap):
            tile = image[:, top:top+size, left:left+size]
            th, tw = tile.shape[-2:]
            x = F.pad(tile, (0, size-tw, 0, size-th))[None].to(device)
            with precision.autocast():
                output = model(x)
            decoded = decode(output, model.config)
            centers = (decoded['anchors'][:, :2]+decoded['anchors'][:, 2:])/2
            valid = (centers[:, 0] < tw) & (centers[:, 1] < th)
            decoded['objectness'][:, ~valid] = -1e4
            result = detections(decoded, 0, (th, tw), score_threshold, nms_iou,
                                max_detections, pre_nms_topk)
            result['boxes'] += result['boxes'].new_tensor([left, top, left, top])
            results.append({key: value.cpu() for key, value in result.items()})
    combined = {key: torch.cat([r[key] for r in results]) for key in ('boxes', 'scores', 'labels')}
    keep = class_nms(combined['boxes'], combined['scores'], combined['labels'], nms_iou, max_detections)
    return {key: value[keep] for key, value in combined.items()}


def save_prediction(image, result, output, class_names, display_threshold=.5):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    array = (image.detach().cpu().permute(1, 2, 0).numpy()*255).clip(0, 255).astype(np.uint8)
    preview = Image.fromarray(array)
    overlay = preview.copy()
    draw = ImageDraw.Draw(overlay)
    boxes = result['boxes'].detach().cpu().tolist()
    scores = result['scores'].detach().cpu().tolist()
    labels = result['labels'].detach().cpu().tolist()
    for box, score, label in zip(boxes, scores, labels):
        if score < display_threshold:
            continue
        draw.rectangle(box, outline=(80, 235, 180), width=2)
        draw.text((box[0]+2, box[1]+2), f'{class_names[label]} {score:.2f}', fill=(255, 230, 80))
    preview.save(output/'input.png')
    overlay.save(output/'detections.png')
    payload = {'width': image.shape[-1], 'height': image.shape[-2], 'class_names': class_names,
               'coordinate_format': 'continuous xyxy pixels in the original image',
               'boxes': boxes, 'scores': scores, 'labels': labels, 'display_threshold': display_threshold,
               'source': 'Model inference output; not publication figure boxes.'}
    (output/'detections.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    return payload
