"""Deterministic rule engine."""

from packguard.engine.registry import CHECK_REGISTRY, CheckResult, get_check, register_check

__all__ = ["CHECK_REGISTRY", "CheckResult", "get_check", "register_check"]
