"""Optional target-machine compact detector exercise on procedural scenes."""
import argparse
import base64
import io
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--precision', choices=['fp32', 'fp16', 'bf16'], default='fp32')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--output', default='artifacts/demo')
    args = parser.parse_args()
    from scfnet.synthetic import write_scenes
    from scfnet.engine import train, read_checkpoint, make_model
    from scfnet.data import read_image
    from scfnet.inference import predict, save_prediction
    from gpu_runtime import Precision, require_device
    from PIL import Image
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Choose a new empty output directory')
    output.mkdir(parents=True, exist_ok=True)
    write_scenes(output/'data', 64)
    config = {'model': {'num_classes': 1, 'backbone': 'compact', 'feature_dim': 16,
        'gcat_dim': 32, 'token_grid': 4, 'attention_heads': 2, 'anchor_sizes': [4., 8., 12., 20.],
        'anchor_ratios': [.5, 1., 2.], 'freeze_bn': True, 'imagenet_normalize': False},
        'data': {'num_classes': 1, 'class_names': ['procedural_aircraft'], 'train': 'data/train.json',
        'val': 'data/val.json', 'test': 'data/test.json', 'image_scale': 255., 'channels': [0, 1, 2],
        'crop_size': 64, 'scale_range': [1., 1.], 'rotate90': True, 'crops_per_image': 1},
        'training': {'output': 'checkpoints', 'epochs': args.epochs, 'batch_size': 2, 'workers': 0,
        'lr': .001, 'momentum': .9, 'weight_decay': .0005, 'lr_step': 50, 'lr_gamma': .1,
        'seed': 42, 'precision': args.precision, 'positive_iou': .5, 'negative_iou': .4,
        'focal_gamma': 2., 'focal_epsilon': 1e-6, 'loss_weights': [1., 1., 1., 1.], 'clip_grad': 1.,
        'use_scc': True, 'max_scc_steps': 2, 'scc_score': .5, 'scc_nms': .5,
        'scc_position_tolerance': .1, 'scc_match_iou': .3},
        'validation': {'size': 64, 'overlap': 16, 'mode': 'tile', 'score_threshold': .001,
        'confidence': .5, 'nms_iou': .5, 'max_detections': 50, 'pre_nms_topk': 100}}
    (output/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    train(output/'config.json', args.device)
    saved = read_checkpoint(output/'checkpoints/best.pt')
    device = require_device(args.device)
    model = make_model(saved, device)
    image = read_image(output/'data/901.png')
    result = predict(model, image, Precision(device, args.precision), size=64, overlap=16,
                     score_threshold=.001, max_detections=50, pre_nms_topk=100)
    payload = save_prediction(image, result, output/'prediction', ['procedural_aircraft'])
    buffer = io.BytesIO()
    with Image.open(output/'prediction/input.png') as im:
        im.save(buffer, format='PNG')
    embedded = {'image_url': 'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode('ascii'),
                'detections': payload, 'caption': 'Actual compact SCFNet detections on held-out procedural scene 901. Not real SAR data or a benchmark result.'}
    html = Path(__file__).with_name('demo.html').read_text(encoding='utf-8')
    marker = '<script id="demo-payload" type="application/json">null</script>'
    if marker not in html:
        raise ValueError('Viewer template marker missing')
    html = html.replace(marker, '<script id="demo-payload" type="application/json">'+json.dumps(embedded)+'</script>')
    (output/'SCFNet_Demo.html').write_text(html, encoding='utf-8')
    print('Open '+str(output/'SCFNet_Demo.html'))


if __name__ == '__main__':
    main()
