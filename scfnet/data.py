"""Scene-group manifests and geometry-consistent detection augmentations."""
import json
from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


def load_manifest(path):
    path = Path(path).resolve()
    rows = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(rows, list) or not rows:
        raise ValueError('Manifest must be a nonempty JSON list')
    result = []
    for row in rows:
        item = dict(row)
        if not item.get('group') or 'boxes' not in item or 'labels' not in item:
            raise ValueError('Each item requires image, original-scene group, boxes and labels')
        item['image'] = str((path.parent/item['image']).resolve())
        if not Path(item['image']).is_file():
            raise FileNotFoundError(item['image'])
        if len(item['boxes']) != len(item['labels']):
            raise ValueError('Boxes/labels have different lengths')
        item['group'] = str(item['group'])
        result.append(item)
    if len({r['image'].casefold() for r in result}) != len(result):
        raise ValueError('Duplicate images in manifest')
    return result


def assert_disjoint(*splits):
    for i, left in enumerate(splits):
        for right in splits[i+1:]:
            for key in ('image', 'group'):
                overlap = {str(r[key]).casefold() for r in left} & {str(r[key]).casefold() for r in right}
                if overlap:
                    raise ValueError(f'Data leakage in {key}: {sorted(overlap)[:3]}')


def read_image(path, scale=255., channels=(0, 1, 2)):
    path = Path(path)
    if path.suffix.lower() == '.npy':
        a = np.load(path, allow_pickle=False)
    elif path.suffix.lower() in ('.tif', '.tiff'):
        import tifffile
        a = tifffile.imread(path)
    else:
        with Image.open(path) as im:
            a = np.array(im.convert('RGB')) if im.mode == 'P' else np.array(im)
    if np.iscomplexobj(a):
        raise ValueError('Convert complex SAR values to an explicit magnitude/intensity product before reading')
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=-1)
    if a.ndim != 3 or a.shape[-1] > 16 or len(channels) != 3 or min(channels) < 0 or max(channels) >= a.shape[-1] or scale <= 0:
        raise ValueError('Use HW grayscale or HWC imagery and three selected band indices')
    a = a[..., list(channels)].astype(np.float32)/scale
    if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError('Image values must normalize to [0,1]; configure image_scale')
    return torch.from_numpy(a.copy()).permute(2, 0, 1)


def annotations(row, shape, classes):
    boxes = torch.tensor(row['boxes'], dtype=torch.float32).reshape(-1, 4)
    labels = torch.tensor(row['labels'])
    if labels.numel() and (labels.is_floating_point() or (labels < 0).any() or (labels >= classes).any()):
        raise ValueError('Labels must be zero-based integer class IDs')
    labels = labels.long()
    if not torch.isfinite(boxes).all() or (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError('Boxes must be finite continuous xyxy coordinates with positive size')
    if (boxes < 0).any() or (boxes[:, [0, 2]] > shape[1]).any() or (boxes[:, [1, 3]] > shape[0]).any():
        raise ValueError('Boxes extend outside the image')
    return {'boxes': boxes, 'labels': labels,
            'valid_rect': torch.tensor([0., 0., float(shape[1]), float(shape[0])])}


def flip_boxes(boxes, dimension, length):
    result = boxes.clone()
    if dimension == -1:
        result[:, 0], result[:, 2] = length-boxes[:, 2], length-boxes[:, 0]
    else:
        result[:, 1], result[:, 3] = length-boxes[:, 3], length-boxes[:, 1]
    return result


class DetectionDataset(Dataset):
    def __init__(self, manifest, config, training=False):
        self.rows, self.config, self.training = load_manifest(manifest), config, training
        self.repeat = config.get('crops_per_image', 1) if training else 1
        if self.repeat < 1:
            raise ValueError('crops_per_image must be positive')

    def __len__(self):
        return len(self.rows)*self.repeat

    def __getitem__(self, index):
        row, c = self.rows[index//self.repeat], self.config
        image = read_image(row['image'], c.get('image_scale', 255.), c.get('channels', [0, 1, 2]))
        target = annotations(row, image.shape[-2:], c['num_classes'])
        if self.training:
            scale = random.uniform(*c.get('scale_range', [.8, 1.2]))
            if scale <= 0:
                raise ValueError('Scale must be positive')
            height, width = image.shape[-2:]
            new_h, new_w = max(1, round(height*scale)), max(1, round(width*scale))
            image = F.interpolate(image[None], size=(new_h, new_w), mode='bilinear', align_corners=False)[0]
            factor = torch.tensor([new_w/width, new_h/height]*2)
            boxes = target['boxes']*factor
            size = c.get('crop_size', 512)
            if size < 32:
                raise ValueError('crop_size must be >=32')
            image = F.pad(image, (0, max(0, size-new_w), 0, max(0, size-new_h)))
            top, left = random.randint(0, image.shape[-2]-size), random.randint(0, image.shape[-1]-size)
            image = image[:, top:top+size, left:left+size]
            boxes = boxes-torch.tensor([left, top, left, top])
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, size)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, size)
            keep = ((boxes[:, 2:]-boxes[:, :2]) >= 1).all(-1)
            labels = target['labels'][keep]
            # Real-image area is tracked so padded anchors are ignored.
            rect = torch.tensor([[0., 0., float(min(size, new_w-left)), float(min(size, new_h-top))]])
            boxes = boxes[keep]
            for dimension in (-1, -2):
                if random.random() < .5:
                    image = image.flip(dimension)
                    boxes, rect = flip_boxes(boxes, dimension, size), flip_boxes(rect, dimension, size)
            turns = random.randrange(4) if c.get('rotate90', True) else 0
            for _ in range(turns):
                image = image.rot90(1, (-2, -1))
                def rotate(value):
                    return torch.stack((value[:, 1], size-value[:, 2], value[:, 3], size-value[:, 0]), 1)
                boxes, rect = rotate(boxes), rotate(rect)
            target = {'boxes': boxes, 'labels': labels, 'valid_rect': rect[0]}
        return image.contiguous(), target, row['image']


def collate(batch):
    images, targets, names = zip(*batch)
    return torch.stack(images), list(targets), list(names)
