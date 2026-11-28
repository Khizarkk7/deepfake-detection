"""REAL / FAKE / UNCERTAIN decision rule."""

from __future__ import annotations

from dataclasses import asdict, dataclass

REAL, FAKE, UNCERTAIN = "REAL", "FAKE", "UNCERTAIN"


@dataclass
class Decision:
    """Final label with the evidence that produced it."""

    label: str
    confidence: float  # certainty in the label: P(fake) for FAKE, 1 - P(fake) for REAL
    p_fake: float
    quality: float | None
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def decide(p_fake: float, decision_cfg, quality: float | None = None) -> Decision:
    """Apply the thresholds from the ``decision`` config section.

    Rules (in order):
        1. quality < min_quality            -> UNCERTAIN (input too poor to trust)
        2. p_fake >= fake_threshold         -> FAKE
        3. p_fake <= real_threshold         -> REAL
        4. otherwise                        -> UNCERTAIN (model not confident)

    Args:
        p_fake: Model probability that the input is fake, in [0, 1].
        decision_cfg: Mapping with fake_threshold, real_threshold, min_quality.
        quality: Optional quality score in [0, 1].
    """
    if not 0.0 <= p_fake <= 1.0:
        raise ValueError(f"p_fake must be in [0, 1], got {p_fake}")
    fake_t = decision_cfg["fake_threshold"]
    real_t = decision_cfg["real_threshold"]
    if real_t >= fake_t:
        raise ValueError(f"real_threshold ({real_t}) must be below fake_threshold ({fake_t})")
    p = float(p_fake)
    leaning = max(p, 1.0 - p)

    if quality is not None and quality < decision_cfg["min_quality"]:
        return Decision(
            UNCERTAIN,
            leaning,
            p,
            quality,
            f"input quality {quality:.2f} is below {decision_cfg['min_quality']:.2f}",
        )
    if p >= fake_t:
        return Decision(FAKE, p, p, quality, f"P(fake) {p:.2f} >= {fake_t:.2f}")
    if p <= real_t:
        return Decision(REAL, 1.0 - p, p, quality, f"P(fake) {p:.2f} <= {real_t:.2f}")
    return Decision(
        UNCERTAIN, leaning, p, quality, f"P(fake) {p:.2f} is between {real_t:.2f} and {fake_t:.2f}"
    )
