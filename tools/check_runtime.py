"""Explicit numerical/model checks for the target machine only."""
import argparse
import io
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import numpy as np
    import torch
    from gpu_runtime import require_device, Precision
    from scfnet.model import SCFNet
    from scfnet.boxes import decode, class_nms
    from scfnet.losses import eiou, detection_loss, assign
    from scfnet.constraints import check_constraints
    from scfnet.metrics import DetectionMetrics
    from scfnet.data import flip_boxes
    from scfnet.inference import predict
    device = require_device(args.device)
    torch.manual_seed(19)
    truth = torch.tensor([[2., 3., 14., 17.]], device=device)
    torch.testing.assert_close(eiou(truth, truth), torch.zeros(1, device=device))
    wrong = (truth+3).requires_grad_()
    error = eiou(wrong, truth).mean()
    error.backward()
    assert torch.isfinite(wrong.grad).all() and wrong.grad.abs().sum() > 0
    box = torch.tensor([[1., 2., 5., 8.]])
    torch.testing.assert_close(flip_boxes(flip_boxes(box, -1, 10), -1, 10), box)
    all_boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.], [0., 0., 10., 10.]], device=device)
    keep = class_nms(all_boxes, torch.tensor([.9, .8, .7], device=device), torch.tensor([0, 0, 1], device=device), .5)
    assert set(keep.tolist()) == {0, 2}
    target = {'boxes': truth, 'labels': torch.tensor([0], device=device), 'valid_rect': torch.tensor([0., 0., 64., 64.], device=device)}
    exact = {'boxes': truth.clone(), 'labels': target['labels'].clone(), 'scores': torch.ones(1, device=device)}
    assert check_constraints(exact, target, 2, (64, 64))['satisfied']
    duplicate = {'boxes': truth.repeat(2, 1), 'labels': target['labels'].repeat(2), 'scores': torch.tensor([.9, .8], device=device)}
    assert not check_constraints(duplicate, target, 2, (64, 64))['satisfied']
    meter = DetectionMetrics(2)
    meter.update('known', duplicate, target)
    stats = meter.results()
    assert stats['per_class'][0]['tp'] == 1 and stats['per_class'][0]['fp'] == 1
    assert abs(stats['precision']-.5) < 1e-8 and abs(stats['recall']-1) < 1e-8
    cfg = {'num_classes': 2, 'backbone': 'compact', 'feature_dim': 16, 'gcat_dim': 32,
           'token_grid': 4, 'attention_heads': 2, 'anchor_sizes': [4., 8., 12., 20.],
           'anchor_ratios': [.5, 1., 2.], 'freeze_bn': True, 'imagenet_normalize': False}
    model = SCFNet(cfg).to(device).train()
    image = torch.rand(2, 3, 64, 64, device=device)
    decoded = decode(model(image), model.config)
    empty = {'boxes': truth[:0], 'labels': target['labels'][:0], 'valid_rect': target['valid_rect']}
    matched, negative = assign(decoded['anchors'], target)
    assert (matched >= 0).any() and negative.any()
    # Padding anchors must not become negatives.
    small = dict(empty, valid_rect=torch.tensor([0., 0., 16., 16.], device=device))
    _, negative_small = assign(decoded['anchors'], small)
    centers = (decoded['anchors'][:, :2]+decoded['anchors'][:, 2:])/2
    assert not negative_small[(centers[:, 0] >= 16) | (centers[:, 1] >= 16)].any()
    loss, values = detection_loss(decoded, [target, empty], 2, {})
    assert torch.isfinite(loss)
    loss.backward()
    for prefix in ('backbone.', 'lga.', 'msf.', 'ffp.', 'gcat.', 'classifier.', 'box.', 'objectness.'):
        gradients = [p.grad for name, p in model.named_parameters() if name.startswith(prefix) and p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients), prefix
        assert any(g.abs().sum() > 0 for g in gradients), prefix
    model.eval()
    odd = torch.rand(3, 65, 71)
    result = predict(model, odd, Precision(device), size=64, overlap=16, score_threshold=.001,
                     max_detections=20, pre_nms_topk=30)
    boxes = result['boxes']
    assert torch.isfinite(boxes).all() and (boxes >= 0).all()
    assert (boxes[:, [0, 2]] <= 71).all() and (boxes[:, [1, 3]] <= 65).all()
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    stream.seek(0)
    restored = SCFNet(cfg).to(device).eval()
    restored.load_state_dict(torch.load(stream, weights_only=True, map_location=device))
    with torch.no_grad():
        for left, right in zip(model(image)['levels'], restored(image)['levels']):
            for key in left:
                torch.testing.assert_close(left[key], right[key])
    print('Runtime checks passed on '+str(device)+'; synthetic numerical checks only, not benchmark evaluation.')


if __name__ == '__main__':
    main()
