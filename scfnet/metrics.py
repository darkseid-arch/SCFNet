"""Dataset AP with classwise, score-ordered, one-to-one box matching."""
import numpy as np


def iou_one(box, boxes):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    box = np.asarray(box, dtype=np.float64)
    intersection = np.maximum(0, np.minimum(box[2:], boxes[:, 2:])-np.maximum(box[:2], boxes[:, :2])).prod(-1)
    area = np.maximum(0, box[2:]-box[:2]).prod()
    other = np.maximum(0, boxes[:, 2:]-boxes[:, :2]).prod(-1)
    return intersection/np.maximum(1e-8, area+other-intersection)


class DetectionMetrics:
    def __init__(self, classes, confidence=.5):
        self.classes, self.confidence = classes, confidence
        self.truth, self.predictions = {}, []

    def update(self, identity, prediction, target):
        if identity in self.truth:
            raise ValueError('Each evaluation image must be added once')
        def array(value):
            return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)
        boxes, labels = array(target['boxes']).reshape(-1, 4), array(target['labels']).astype(int)
        self.truth[identity] = {label: boxes[labels == label] for label in range(self.classes)}
        for index, (box, score, label) in enumerate(zip(array(prediction['boxes']), array(prediction['scores']), array(prediction['labels']))):
            self.predictions.append((identity, box, float(score), int(label), index))

    def match(self, label, threshold, minimum_score=0.):
        selected = [p for p in self.predictions if p[3] == label and p[2] >= minimum_score]
        selected.sort(key=lambda row: (-row[2], str(row[0]), row[4]))
        used = {key: np.zeros(len(value[label]), dtype=bool) for key, value in self.truth.items()}
        true_positive = []
        for identity, box, score, _, index in selected:
            overlap = iou_one(box, self.truth[identity][label])
            if len(overlap):
                overlap[used[identity]] = -1
                best = int(overlap.argmax())
                hit = overlap[best] >= threshold
                if hit:
                    used[identity][best] = True
            else:
                hit = False
            true_positive.append(int(hit))
        return np.asarray(true_positive, dtype=np.float64)

    def results(self):
        per_class, aps = [], []
        total_tp, total_fp, total_gt = 0, 0, 0
        for label in range(self.classes):
            count = sum(len(item[label]) for item in self.truth.values())
            values = []
            for threshold in np.linspace(.5, .95, 10):
                tp = self.match(label, float(threshold))
                if count:
                    recall = tp.cumsum()/count
                    precision = tp.cumsum()/np.arange(1, len(tp)+1)
                    values.append(float(np.mean([precision[recall >= r].max() if (recall >= r).any() else 0. for r in np.linspace(0, 1, 101)])))
                else:
                    values.append(None)
            detected = self.match(label, .5, self.confidence)
            ntp = int(detected.sum())
            nfp, nfn = len(detected)-ntp, count-ntp
            total_tp, total_fp, total_gt = total_tp+ntp, total_fp+nfp, total_gt+count
            precision = ntp/(ntp+nfp) if ntp+nfp else None
            recall = ntp/count if count else None
            f1 = 2*ntp/(2*ntp+nfp+nfn) if 2*ntp+nfp+nfn else None
            per_class.append({'class_id': label, 'ground_truth': count, 'ap50': values[0],
                'ap75': values[5], 'ap50_95': float(np.mean(values)) if count else None,
                'precision': precision, 'recall': recall, 'f1': f1, 'tp': ntp, 'fp': nfp, 'fn': nfn})
            if count:
                aps.append(values)
        average = np.asarray(aps).mean(0) if aps else None
        precision = total_tp/(total_tp+total_fp) if total_tp+total_fp else None
        recall = total_tp/total_gt if total_gt else None
        denominator = total_tp+total_fp+total_gt
        return {'ap50': float(average[0]) if average is not None else None,
                'ap75': float(average[5]) if average is not None else None,
                'map50_95': float(average.mean()) if average is not None else None,
                'precision': precision, 'recall': recall,
                'f1': 2*total_tp/denominator if denominator else None,
                'per_class': per_class, 'images': len(self.truth), 'ground_truth_objects': total_gt,
                'confidence_threshold_for_precision_recall_f1': self.confidence,
                'ap_definition': '101-point interpolated precision, IoU 0.50:0.05:0.95; classwise one-to-one matching; not an official COCO evaluator.',
                'empty_class_policy': 'Classes with no ground truth excluded from AP means; their false positives still count in micro precision/F1.'}
