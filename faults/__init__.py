"""Fault-injection engine covering Section 8 catalogue (Phase 5)."""

from faults.fault_engine import FAULT_CATALOGUE, FaultEvent, FaultInjector, FaultSpec, build_fault_injector

__all__ = [
    "FAULT_CATALOGUE",
    "FaultEvent",
    "FaultInjector",
    "FaultSpec",
    "build_fault_injector",
]
