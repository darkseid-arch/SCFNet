"""SCFNet training, original-size detection evaluation and image prediction."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest='command', required=True)
    train = sub.add_parser('train')
    train.add_argument('--config', default='gpu_config.json')
    train.add_argument('--resume')
    train.add_argument('--epochs', type=int)
    train.add_argument('--batch-size', type=int)
    train.add_argument('--output')
    evaluation = sub.add_parser('evaluate')
    evaluation.add_argument('--checkpoint', required=True)
    evaluation.add_argument('--manifest', required=True)
    evaluation.add_argument('--output', default='artifacts/test_metrics.json')
    prediction = sub.add_parser('predict')
    prediction.add_argument('--checkpoint', required=True)
    prediction.add_argument('--image', required=True)
    prediction.add_argument('--output', default='artifacts/prediction')
    prediction.add_argument('--display-threshold', type=float, default=.5)
    for command in (train, evaluation, prediction):
        command.add_argument('--device', default='cuda:0')
        command.add_argument('--precision', choices=['fp32', 'fp16', 'bf16'])
    for command in (evaluation, prediction):
        command.add_argument('--size', type=int, default=512)
        command.add_argument('--overlap', type=int, default=128)
        command.add_argument('--mode', choices=['tile', 'resize'], default='tile')
        command.add_argument('--score-threshold', type=float, default=.001)
        command.add_argument('--confidence', type=float, default=.5)
        command.add_argument('--nms-iou', type=float, default=.5)
        command.add_argument('--max-detections', type=int, default=1000)
        command.add_argument('--pre-nms-topk', type=int, default=3000)
    args = parser.parse_args()
    # No PyTorch import or CUDA operation for --help.
    from scfnet import engine
    if args.command == 'train':
        output = engine.train(args.config, args.device, args.resume, args.precision, args.epochs, args.batch_size, args.output)
        print('Checkpoints and logs: '+str(output))
        return
    from gpu_runtime import Precision, require_device
    saved = engine.read_checkpoint(args.checkpoint)
    device = require_device(args.device)
    model = engine.make_model(saved, device)
    precision = Precision(device, args.precision or saved['precision'])
    data = saved['config']['data']
    if args.command == 'evaluate':
        from scfnet.data import load_manifest, assert_disjoint
        if data.get('train') and Path(data['train']).is_file():
            assert_disjoint(load_manifest(data['train']), load_manifest(args.manifest))
        options = {k: getattr(args, k) for k in ('size', 'overlap', 'mode', 'score_threshold', 'confidence', 'nms_iou', 'max_detections', 'pre_nms_topk')}
        result = engine.evaluate(model, args.manifest, data, precision, options)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result, indent=2))
    else:
        from scfnet.data import read_image
        from scfnet.inference import predict, save_prediction
        image = read_image(args.image, data.get('image_scale', 255.), data.get('channels', [0, 1, 2]))
        result = predict(model, image, precision, args.size, args.overlap, args.mode, args.score_threshold,
                         args.nms_iou, args.max_detections, args.pre_nms_topk)
        save_prediction(image, result, args.output, data['class_names'], args.display_threshold)
        metadata = {'checkpoint': str(Path(args.checkpoint).resolve()), 'image': str(Path(args.image).resolve()),
                    'mode': args.mode, 'tile_size': args.size, 'overlap': args.overlap,
                    'semantic_ground_truth_at_inference': False}
        (Path(args.output)/'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        print('Saved detections: '+str(Path(args.output).resolve()))


if __name__ == '__main__':
    main()
