"""Convert COCO/VOC/YOLO annotations and split original scene groups."""
import argparse
import json
import os
from pathlib import Path
import random
import re
import xml.etree.ElementTree as ET


def write_manifest(rows, path):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    result = []
    for row in rows:
        item = dict(row)
        item['image'] = os.path.relpath(item['image'], path.parent).replace('\\', '/')
        result.append(item)
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')


def group_for(relative, pattern):
    if pattern:
        match = re.search(pattern, relative.as_posix())
        if match is None or match.lastindex is None:
            raise ValueError('group-regex must capture the original source scene')
        return match.group(1)
    return relative.with_suffix('').as_posix()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    c = sub.add_parser('convert')
    c.add_argument('--format', choices=['coco', 'voc', 'yolo'], required=True)
    c.add_argument('--images', required=True)
    c.add_argument('--labels', required=True)
    c.add_argument('--image-glob', default='**/*.png')
    c.add_argument('--class-names', nargs='+', required=True)
    c.add_argument('--group-regex')
    c.add_argument('--image-scale', type=float, default=255.)
    c.add_argument('--channels', nargs=3, type=int, default=[0, 1, 2])
    c.add_argument('--single-class', action='store_true', help='Explicitly collapse all object categories to aircraft=0')
    c.add_argument('--output', required=True)
    s = sub.add_parser('split')
    s.add_argument('--manifest', required=True)
    s.add_argument('--counts', nargs=3, type=int, help='Source group counts in TRAIN VAL TEST order')
    s.add_argument('--seed', type=int, default=42)
    s.add_argument('--output', required=True)
    d = sub.add_parser('synthetic')
    d.add_argument('--output', default='data/synthetic')
    d.add_argument('--size', type=int, default=128)
    args = parser.parse_args()
    from scfnet.data import load_manifest, assert_disjoint, annotations, read_image
    if args.command == 'split':
        rows = load_manifest(args.manifest)
        groups = sorted({r['group'] for r in rows})
        if len(groups) < 3:
            raise ValueError('At least three source groups are needed')
        nval, ntest = max(1, round(.1*len(groups))), max(1, round(.2*len(groups)))
        counts = args.counts or [len(groups)-nval-ntest, nval, ntest]
        if min(counts) < 1 or sum(counts) != len(groups):
            raise ValueError('Positive counts must sum to the number of original scene groups')
        random.Random(args.seed).shuffle(groups)
        cursor, splits = 0, []
        for split, count in zip(('train', 'val', 'test'), counts):
            chosen = set(groups[cursor:cursor+count])
            part = [r for r in rows if r['group'] in chosen]
            write_manifest(part, Path(args.output)/f'{split}.json')
            splits.append(part)
            cursor += count
        assert_disjoint(*splits)
    elif args.command == 'convert':
        images, labels = Path(args.images).resolve(), Path(args.labels).resolve()
        names = args.class_names
        if len(set(names)) != len(names):
            raise ValueError('Class names must be unique')
        rows = []
        if args.format == 'coco':
            content = json.loads(labels.read_text(encoding='utf-8'))
            categories = {c['id']: names.index(c['name']) for c in content['categories'] if c['name'] in names}
            if len(categories) != len(content['categories']):
                raise ValueError('COCO category names must exactly match --class-names')
            records = {}
            for item in content['images']:
                relative = Path(item['file_name'])
                if item['id'] in records:
                    raise ValueError('Duplicate COCO image ID')
                records[item['id']] = {'image': str((images/relative).resolve()),
                    'group': group_for(relative, args.group_regex), 'boxes': [], 'labels': []}
            for item in content['annotations']:
                if item.get('iscrowd', 0):
                    raise ValueError('Crowd annotations need an explicit ignore-region protocol; not silently dropped')
                if item['category_id'] not in categories or item['image_id'] not in records:
                    raise ValueError('Unknown COCO category/image ID')
                x, y, w, h = item['bbox']
                records[item['image_id']]['boxes'].append([x, y, x+w, y+h])
                records[item['image_id']]['labels'].append(0 if args.single_class else categories[item['category_id']])
            rows = list(records.values())
        else:
            from PIL import Image
            for image in sorted(images.glob(args.image_glob)):
                if not image.is_file():
                    continue
                relative = image.relative_to(images)
                annotation = labels/relative.with_suffix('.xml' if args.format == 'voc' else '.txt')
                if not annotation.is_file():
                    raise FileNotFoundError(annotation)
                row = {'image': str(image), 'group': group_for(relative, args.group_regex), 'boxes': [], 'labels': []}
                if args.format == 'voc':
                    tree = ET.parse(annotation).getroot()
                    for item in tree.findall('object'):
                        label = item.findtext('name')
                        if label not in names:
                            raise ValueError('Unmapped VOC class: '+str(label))
                        box = item.find('bndbox')
                        # VOC: one-based inclusive extrema -> continuous xyxy.
                        row['boxes'].append([float(box.findtext('xmin'))-1, float(box.findtext('ymin'))-1,
                                             float(box.findtext('xmax')), float(box.findtext('ymax'))])
                        row['labels'].append(0 if args.single_class else names.index(label))
                else:
                    with Image.open(image) as im:
                        width, height = im.size
                    for line in annotation.read_text(encoding='utf-8').splitlines():
                        if not line.strip():
                            continue
                        values = line.split()
                        if len(values) != 5:
                            raise ValueError('YOLO labels must have class cx cy width height')
                        label, cx, cy, w, h = map(float, values)
                        if not label.is_integer() or not 0 <= label < len(names) or not all(0 <= v <= 1 for v in (cx, cy, w, h)) or min(w, h) <= 0:
                            raise ValueError('Invalid normalized YOLO annotation')
                        row['boxes'].append([(cx-w/2)*width, (cy-h/2)*height, (cx+w/2)*width, (cy+h/2)*height])
                        row['labels'].append(0 if args.single_class else int(label))
                rows.append(row)
        if not rows:
            raise ValueError('No images found')
        for row in rows:
            if not Path(row['image']).is_relative_to(images):
                raise ValueError('Image path escapes --images root')
            image = read_image(row['image'], args.image_scale, args.channels)
            annotations(row, image.shape[-2:], 1 if args.single_class else len(names))
        write_manifest(rows, args.output)
        load_manifest(args.output)
    else:
        from scfnet.synthetic import write_scenes
        write_scenes(args.output, args.size)
    print('Written: '+str(args.output))


if __name__ == '__main__':
    main()
