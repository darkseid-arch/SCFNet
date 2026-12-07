"""Training, bounded semantic retries, full checkpoints and held-out detection AP."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from gpu_runtime import Precision, require_device
from .data import DetectionDataset, collate, load_manifest, assert_disjoint, read_image, annotations
from .model import SCFNet
from .boxes import decode, detections
from .losses import detection_loss
from .constraints import check_constraints
from .metrics import DetectionMetrics
from .inference import predict


def load_config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding='utf-8'))
    for key in ('train', 'val', 'test'):
        if cfg['data'].get(key):
            cfg['data'][key] = str((path.parent/cfg['data'][key]).resolve())
    for key in ('output', 'pretrained'):
        if cfg['training'].get(key):
            cfg['training'][key] = str((path.parent/cfg['training'][key]).resolve())
    if cfg['model']['num_classes'] != cfg['data']['num_classes'] or len(cfg['data']['class_names']) != cfg['data']['num_classes']:
        raise ValueError('Model/data class counts differ')
    if cfg['training'].get('max_scc_steps', 2) < 1:
        raise ValueError('max_scc_steps must be >=1')
    return cfg


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def read_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def make_model(saved, device):
    model = SCFNet(saved['model_config']).to(device)
    model.load_state_dict(saved['model'], strict=True)
    return model


def load_pretrained(model, path, output):
    if model.config.backbone != 'resnet50':
        raise ValueError('ImageNet initialization requires backbone=resnet50')
    saved = read_checkpoint(path)
    state = saved.get('state_dict', saved.get('model', saved))
    own, compatible, skipped = model.backbone.net.state_dict(), {}, []
    for key, value in state.items():
        name = key.removeprefix('module.').removeprefix('backbone.net.')
        if name in own and hasattr(value, 'shape') and value.shape == own[name].shape:
            compatible[name] = value
        else:
            skipped.append(key)
    if set(compatible) != set(own):
        raise ValueError('Supply the complete compatible Torchvision ResNet50 backbone state')
    model.backbone.net.load_state_dict(compatible, strict=True)
    (output/'pretrained_loading.json').write_text(json.dumps({'source': str(path), 'loaded': sorted(compatible),
        'skipped': skipped, 'other_layers': 'Random initialization; no pretrained detector weights loaded.'}, indent=2), encoding='utf-8')


def atomic_save(state, path):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def evaluate(model, manifest, data, precision, options=None):
    options = options or {}
    meter = DetectionMetrics(data['num_classes'], options.get('confidence', .5))
    for row in load_manifest(manifest):
        image = read_image(row['image'], data.get('image_scale', 255), data.get('channels', [0, 1, 2]))
        target = annotations(row, image.shape[-2:], data['num_classes'])
        result = predict(model, image, precision, options.get('size', 512), options.get('overlap', 128),
            options.get('mode', 'tile'), options.get('score_threshold', .001), options.get('nms_iou', .5),
            options.get('max_detections', 1000), options.get('pre_nms_topk', 3000))
        meter.update(row['image'], result, target)
    report = meter.results()
    report.update({'manifest': str(manifest), 'class_names': data['class_names'],
                   'prediction_options': options, 'semantic_constraints_at_inference': False})
    return report


def train(config, device_name='cuda:0', resume=None, precision_override=None, epochs=None, batch_size=None, output_override=None):
    cfg = load_config(config)
    data, options = cfg['data'], cfg['training']
    if epochs is not None:
        options['epochs'] = epochs
    if batch_size is not None:
        options['batch_size'] = batch_size
    if precision_override:
        options['precision'] = precision_override
    if min(options['epochs'], options['batch_size']) < 1 or options.get('workers', 0) < 0:
        raise ValueError('Use positive epoch/batch counts and nonnegative workers')
    splits = [load_manifest(data['train']), load_manifest(data['val'])]
    if data.get('test'):
        splits.append(load_manifest(data['test']))
    assert_disjoint(*splits)
    seed = options.get('seed', 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = require_device(device_name)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    output = Path(output_override or options['output']).resolve()
    output.mkdir(parents=True, exist_ok=True)
    precision = Precision(device, options.get('precision', 'fp32'))
    model = SCFNet(cfg['model']).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=options.get('lr', .001),
        momentum=options.get('momentum', .9), weight_decay=options.get('weight_decay', .0005))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=options.get('lr_step', 50), gamma=options.get('lr_gamma', .1))
    generator = torch.Generator().manual_seed(seed)
    start, best = 0, -1.
    if options.get('pretrained') and not resume:
        load_pretrained(model, options['pretrained'], output)
    if resume:
        saved = read_checkpoint(resume)
        if json.dumps(saved['model_config'], sort_keys=True) != json.dumps(asdict(model.config), sort_keys=True):
            raise ValueError('Resume architecture differs')
        if saved['split_entries'] != splits:
            raise ValueError('Resume requires unchanged resolved manifest entries and source groups')
        for key in ('num_classes', 'class_names', 'image_scale', 'channels', 'crop_size', 'scale_range', 'rotate90', 'crops_per_image'):
            if data.get(key) != saved['config']['data'].get(key):
                raise ValueError('Resume data setting changed: '+key)
        for key in ('epochs', 'batch_size', 'workers', 'seed', 'lr', 'momentum', 'weight_decay', 'lr_step', 'lr_gamma',
                    'positive_iou', 'negative_iou', 'focal_gamma', 'focal_epsilon', 'loss_weights', 'use_scc',
                    'max_scc_steps', 'scc_score', 'scc_nms', 'scc_position_tolerance', 'scc_match_iou', 'clip_grad'):
            if options.get(key) != saved['config']['training'].get(key):
                raise ValueError('Resume training setting changed: '+key)
        if precision.mode != saved['precision']:
            raise ValueError('Resume requires the saved precision')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        precision.restore(saved)
        start, best = saved['epoch']+1, saved['best_ap50']
        random.setstate(saved['rng']['python'])
        ns = saved['rng']['numpy']
        np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
        torch.set_rng_state(saved['rng']['torch'])
        generator.set_state(saved['rng']['loader'])
        if device.type == 'cuda' and saved['rng']['cuda']:
            if len(saved['rng']['cuda']) != torch.cuda.device_count():
                raise ValueError('Resume requires the same visible CUDA device count')
            torch.cuda.set_rng_state_all(saved['rng']['cuda'])
    dataset = DetectionDataset(data['train'], data, training=True)
    loader = DataLoader(dataset, batch_size=options['batch_size'], shuffle=True, collate_fn=collate,
        num_workers=options.get('workers', 0), pin_memory=device.type == 'cuda', generator=generator,
        worker_init_fn=seed_worker, persistent_workers=False)
    (output/'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    for epoch in range(start, options['epochs']):
        beginning, total, samples, steps, satisfied, checked = time.monotonic(), 0., 0, 0, 0, 0
        terms = dict.fromkeys(('eiou', 'objectness', 'noobject', 'classification'), 0.)
        for images, targets, names in loader:
            images = images.to(device, non_blocking=True)
            targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
            attempts = options.get('max_scc_steps', 2) if options.get('use_scc', True) else 1
            for attempt in range(attempts):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                with precision.autocast():
                    outputs = model(images)
                decoded = decode(outputs, model.config)
                loss, values = detection_loss(decoded, targets, data['num_classes'], options)
                precision.backward_step(loss, optimizer, model.parameters(), options.get('clip_grad', 1.))
                total += float(loss.detach())*len(images)
                samples += len(images)
                steps += 1
                for key, value in values.items():
                    terms[key] += value*len(images)
                if not options.get('use_scc', True):
                    break
                # The publication leaves retraining execution unspecified.
                # Check updated weights under no_grad; retry this batch at most
                # max_scc_steps times. No validation/test labels enter this path.
                model.eval()
                with torch.no_grad(), precision.autocast():
                    post_update = model(images)
                post_update = decode(post_update, model.config)
                constraints = []
                for i, target in enumerate(targets):
                    centers = (post_update['anchors'][:, :2]+post_update['anchors'][:, 2:])/2
                    real = ((centers >= target['valid_rect'][:2]) & (centers < target['valid_rect'][2:])).all(-1)
                    post_update['objectness'][i, ~real] = -1e4
                    found = detections(post_update, i, images.shape[-2:], options.get('scc_score', .5),
                        options.get('scc_nms', .5), 300, 1000)
                    constraints.append(check_constraints(found, target, data['num_classes'], images.shape[-2:],
                        options.get('scc_position_tolerance', .1), options.get('scc_match_iou', .3)))
                if all(item['satisfied'] for item in constraints):
                    break
            if options.get('use_scc', True):
                checked += len(targets)
                satisfied += sum(item['satisfied'] for item in constraints)
        report = evaluate(model, data['val'], data, precision, cfg.get('validation'))
        if report['ap50'] is None:
            raise ValueError('Validation contains no annotated objects; checkpoint selection requires a valid AP50')
        improved = report['ap50'] > best
        best = max(best, report['ap50'])
        used_lr = optimizer.param_groups[0]['lr']
        scheduler.step()
        ns = np.random.get_state()
        state = {'model': model.state_dict(), 'model_config': asdict(model.config), 'config': cfg,
            'split_entries': splits, 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'epoch': epoch, 'best_ap50': best, **precision.state(),
            'rng': {'python': random.getstate(), 'numpy': (ns[0], ns[1].tolist(), ns[2], ns[3], ns[4]),
                    'torch': torch.get_rng_state(), 'loader': generator.get_state(),
                    'cuda': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []}}
        atomic_save(state, output/'last.pt')
        if improved:
            atomic_save(state, output/'best.pt')
        log = {'epoch': epoch+1, 'loss': total/max(1, samples), 'loss_components': {k: v/max(1, samples) for k, v in terms.items()},
               'optimizer_steps': steps, 'scc_satisfied': satisfied, 'scc_checked': checked,
               'lr': used_lr, 'seconds': time.monotonic()-beginning, **report}
        with (output/'history.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(log)+'\n')
        print(json.dumps(log), flush=True)
    return output
