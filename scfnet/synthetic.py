"""Procedural aircraft-like shapes and speckle for execution exercises only."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw


def make_scene(seed, size=128):
    if size < 64:
        raise ValueError('Procedural size must be >=64')
    rng = np.random.default_rng(seed)
    base = rng.gamma(1.8, 12., (size, size)).clip(0, 100)
    canvas = Image.new('L', (size, size))
    draw, boxes = ImageDraw.Draw(canvas), []
    count = int(rng.integers(1, 5))
    polygon = np.array([[0, -1], [.12, -.15], [.8, .2], [.75, .32], [.12, .15], [.12, .7], [.4, .9], [.4, 1],
                        [0, .85], [-.4, 1], [-.4, .9], [-.12, .7], [-.12, .15], [-.75, .32], [-.8, .2], [-.12, -.15]])
    for _ in range(count):
        scale = rng.uniform(size*.07, size*.13)
        angle = rng.uniform(0, 2*np.pi)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        center = rng.uniform(size*.2, size*.8, 2)
        points = polygon@rotation.T*scale+center
        draw.polygon([tuple(p) for p in points], fill=int(rng.integers(130, 230)))
        bounds = [float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 0].max()+1), float(points[:, 1].max()+1)]
        boxes.append(bounds)
    signal = np.asarray(canvas).astype(float)*rng.gamma(2., .5, (size, size))
    gray = (base+signal).clip(0, 255).astype(np.uint8)
    return np.repeat(gray[..., None], 3, -1), boxes, [0]*len(boxes)


def write_scenes(output, size=128):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Choose a new empty directory for procedural scenes')
    output.mkdir(parents=True, exist_ok=True)
    for split, seeds in [('train', range(21, 29)), ('val', range(801, 803)), ('test', range(901, 903))]:
        rows = []
        for seed in seeds:
            image, boxes, labels = make_scene(seed, size)
            path = output/f'{seed}.png'
            Image.fromarray(image).save(path)
            rows.append({'image': path.name, 'boxes': boxes, 'labels': labels, 'group': f'procedural-{seed}'})
        (output/f'{split}.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
