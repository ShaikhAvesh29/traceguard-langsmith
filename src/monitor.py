from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AlertThresholds:
    max_p95_latency_ms: float = 1500.0
    max_error_rate: float = 0.05
    max_avg_tokens: float = 1200.0


@dataclass
class ProductionMonitor:
    """Tracks latency, error rate, token usage, estimated cost, and threshold alerts."""

    thresholds: AlertThresholds = field(default_factory=AlertThresholds)
    latencies_ms: list[float] = field(default_factory=list)
    token_counts: list[int] = field(default_factory=list)
    error_count: int = 0
    # Approximate blended rate ($ per 1k tokens) for budget alerting
    usd_per_1k_tokens: float = 0.0005

    def record(self, latency_ms: float, tokens: int, error: bool = False) -> None:
        self.latencies_ms.append(latency_ms)
        self.token_counts.append(tokens)
        if error:
            self.error_count += 1

    def p95_latency_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        ordered = sorted(self.latencies_ms)
        idx = min(len(ordered) - 1, int(0.95 * len(ordered)))
        return round(ordered[idx], 2)

    def error_rate(self) -> float:
        total = len(self.latencies_ms)
        return round(self.error_count / total, 4) if total else 0.0

    def avg_tokens(self) -> float:
        return round(sum(self.token_counts) / len(self.token_counts), 2) if self.token_counts else 0.0

    def estimated_cost_usd(self) -> float:
        return round((sum(self.token_counts) / 1000.0) * self.usd_per_1k_tokens, 6)

    def check_alerts(self) -> list[str]:
        alerts: list[str] = []
        if self.p95_latency_ms() > self.thresholds.max_p95_latency_ms:
            alerts.append(f"HIGH_LATENCY: p95={self.p95_latency_ms()}ms")
        if self.error_rate() > self.thresholds.max_error_rate:
            alerts.append(f"HIGH_ERROR_RATE: rate={self.error_rate():.2%}")
        if self.avg_tokens() > self.thresholds.max_avg_tokens:
            alerts.append(f"TOKEN_DRIFT: avg_tokens={self.avg_tokens()}")
        return alerts

    def summary(self) -> dict[str, object]:
        return {
            "total_requests": len(self.latencies_ms),
            "p95_latency_ms": self.p95_latency_ms(),
            "error_rate": self.error_rate(),
            "avg_tokens": self.avg_tokens(),
            "estimated_cost_usd": self.estimated_cost_usd(),
            "active_alerts": self.check_alerts(),
        }


monitor = ProductionMonitor()
