"""Opt-in FP32 evaluation of the unchanged GTE variance formula, with FP64 checks."""
from contextlib import contextmanager
import math

import torch

try:
    from ..standalone.math_paths import gte_diagonal
except ImportError:
    from standalone.math_paths import gte_diagonal

ABSOLUTE_TOLERANCE = 1e-12
RELATIVE_TOLERANCE = 5e-6


@contextmanager
def without_tf32():
    matmul = torch.backends.cuda.matmul.allow_tf32
    cudnn = torch.backends.cudnn.allow_tf32
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = cudnn


def _finite_number(value):
    value = float(value)
    return value if math.isfinite(value) else None


class GTEChunkPrecision:
    """Keep one longest-row feature plus small audit records, never a chunk of features."""
    def __init__(self, model, parameter_variance, count):
        self.model = model
        self.parameter_variance = parameter_variance
        self.weight32 = model.weight.detach().to(dtype=torch.float32)
        self.variance32 = parameter_variance.detach().to(dtype=torch.float32)
        self.constants32 = {key: value.detach().to(dtype=torch.float32) if isinstance(value, torch.Tensor) else value
                            for key, value in model.constants.items()}
        self.fixed = {0, count // 2, count - 1}
        self.checks = {}
        self.longest = None
        self.reasons = set()

    def _check(self, position, tokens, feature, candidate):
        reference = self.model.diagonal(feature, self.parameter_variance).detach().double().cpu()
        candidate = candidate.detach().double().cpu()
        error = (candidate - reference).abs()
        tolerance = ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * reference.abs()
        finite = bool(torch.isfinite(candidate).all() and torch.isfinite(reference).all())
        nonnegative = bool((candidate >= 0).all() and (reference >= 0).all())
        passed = finite and nonnegative and bool((error <= tolerance).all())
        if not passed:
            self.reasons.add('reference_tolerance')
        relative = error / reference.abs().clamp_min(torch.finfo(torch.float64).tiny)
        self.checks[position] = dict(position=position, tokens=tokens, passed=passed,
            max_abs_error=_finite_number(error.max()), max_relative_error=_finite_number(relative.max()),
            max_allowed_abs_error=_finite_number(tolerance.max()), finite=finite, nonnegative=nonnegative)

    def evaluate(self, position, feature):
        converted = {key: value.detach().to(device=self.model.device, dtype=torch.float32)
                     for key, value in feature.items()}
        with without_tf32():
            candidate = gte_diagonal(self.weight32, converted, self.constants32, self.variance32).detach().double().cpu()
        if not bool(torch.isfinite(candidate).all() and (candidate >= 0).all()):
            self.reasons.add('negative_or_nonfinite_float32_variance')
        tokens = int(feature['mask'].sum())
        if position in self.fixed:
            self._check(position, tokens, feature, candidate)
        if self.longest is None or tokens > self.longest[1]:
            cpu_feature = {key: value.detach().cpu().clone() for key, value in feature.items()}
            self.longest = (position, tokens, cpu_feature, candidate.clone())
        return candidate

    def finish(self):
        position, tokens, feature, candidate = self.longest
        if position not in self.checks:
            self._check(position, tokens, feature, candidate)
        fallback = bool(self.reasons)
        return dict(requested_compute_dtype='float32', selected_compute_dtype='float64' if fallback else 'float32',
                    fallback_to_float64=fallback, fallback_reasons=sorted(self.reasons), tf32_enabled=False,
                    absolute_tolerance=ABSOLUTE_TOLERANCE, relative_tolerance=RELATIVE_TOLERANCE,
                    reference_selection='first, middle, last, and first longest-token row; unique positions',
                    longest_position=position, longest_tokens=tokens,
                    reference_checks=[self.checks[i] for i in sorted(self.checks)])
