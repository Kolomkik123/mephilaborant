from dataclasses import dataclass, field
from collections import Counter


@dataclass
class BinaryMetrics:
    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def precision(self):
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self):
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self):
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def false_positive_rate(self):
        return self.fp / (self.fp + self.tn) if self.fp + self.tn else 0.0

    @property
    def false_acceptance_rate(self):
        return self.fn / (self.tp + self.fn) if self.tp + self.fn else 0.0


@dataclass
class StatusMetrics:
    """Метрики по дискретным статусам (pass / revise / needs_review / refuse)."""
    total: int = 0
    correct: int = 0
    by_expected: Counter = field(default_factory=Counter)
    by_predicted: Counter = field(default_factory=Counter)
    confusion: Counter = field(default_factory=Counter)  # (expected, predicted) -> count

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    def add(self, expected: str, predicted: str) -> None:
        self.total += 1
        self.by_expected[expected] += 1
        self.by_predicted[predicted] += 1
        self.confusion[(expected, predicted)] += 1
        if expected == predicted:
            self.correct += 1


def binary_metrics(y_true, y_pred) -> BinaryMetrics:
    tp = sum(t and p for t, p in zip(y_true, y_pred))
    fp = sum((not t) and p for t, p in zip(y_true, y_pred))
    tn = sum((not t) and (not p) for t, p in zip(y_true, y_pred))
    fn = sum(t and (not p) for t, p in zip(y_true, y_pred))
    return BinaryMetrics(tp, fp, tn, fn)