"""Независимые правила подтверждения падения и их конфигурация."""

from .angular_velocity import AngularVelocityFallRule
from .config import FallRuleConfig
from .hip_downward_speed import HipDownwardSpeedFallRule

__all__ = ["AngularVelocityFallRule", "FallRuleConfig", "HipDownwardSpeedFallRule"]
