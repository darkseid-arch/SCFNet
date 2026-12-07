"""Training-only semantic count and relative-position constraint diagnostics."""
import torch
from .boxes import box_iou


@torch.no_grad()
def check_constraints(prediction, target, classes, shape, position_tolerance=.1, match_iou=.3):
    expected = torch.bincount(target['labels'], minlength=classes)
    actual = torch.bincount(prediction['labels'], minlength=classes)
    count_ok = bool(torch.equal(expected, actual))
    pairs, used = {}, set()
    overlaps = box_iou(target['boxes'], prediction['boxes'])
    # Score-ordered one-to-one matching; no prediction is counted twice.
    for j in prediction['scores'].argsort(descending=True).tolist():
        candidates = [i for i in range(len(target['boxes'])) if i not in used and target['labels'][i] == prediction['labels'][j]]
        if not candidates:
            continue
        index = max(candidates, key=lambda i: float(overlaps[i, j]))
        if overlaps[index, j] >= match_iou:
            used.add(index)
            pairs[index] = j
    location_ok = len(pairs) == len(target['boxes'])
    if location_ok and len(pairs) > 1:
        truth = (target['boxes'][:, :2]+target['boxes'][:, 2:])/2
        found = (prediction['boxes'][:, :2]+prediction['boxes'][:, 2:])/2
        tolerance = truth.new_tensor([shape[1], shape[0]])*position_tolerance
        for i in pairs:
            for j in pairs:
                if i < j:
                    # Eq. 39 compares absolute distances; orientation signs
                    # are reported by the boxes but are not an extra filter.
                    limit = (truth[i]-truth[j]).abs()+tolerance
                    location_ok = location_ok and bool(((found[pairs[i]]-found[pairs[j]]).abs() <= limit).all())
    return {'satisfied': count_ok and location_ok, 'count_ok': count_ok, 'position_ok': location_ok,
            'expected_counts': expected.cpu().tolist(), 'predicted_counts': actual.cpu().tolist(),
            'matched_objects': len(pairs), 'scope': 'Training labels only; never supplied to inference.'}
