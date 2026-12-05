"""Schema-compatibility import path for provider capability downgrades.

This is a thin alias module for :mod:`instructor.capabilities` (also available
as :mod:`instructor.compat`). It exists so code and verification scripts can
import the capability/minimal-request/downgrade surface under the
``schema_compat`` name.
"""

from __future__ import annotations

from instructor.compat import *  # noqa: F401, F403
from instructor.capabilities import (  # noqa: F401
    AsyncCapabilityExecutor,
    AsyncCompatRunner,
    CapabilityRegistry,
    CapabilityExecutor,
    FallbackExecutor,
    ProviderCapability,
    ProviderCapabilities,
    SchemaFallbackRunner,
    aexecute_with_schema_fallback,
    build_minimal_request,
    build_schema_compat_request,
    execute_with_schema_fallback,
    negotiate_provider_capabilities,
    plan_schema_downgrade,
)

__all__ = [
    # Re-exported via ``from instructor.compat import *`` (see compat.__all__).
    "AsyncCapabilityExecutor",
    "AsyncCompatRunner",
    "CapabilityRegistry",
    "CapabilityExecutor",
    "FallbackExecutor",
    "ProviderCapability",
    "ProviderCapabilities",
    "SchemaFallbackRunner",
    "aexecute_with_schema_fallback",
    "build_minimal_request",
    "build_schema_compat_request",
    "execute_with_schema_fallback",
    "negotiate_provider_capabilities",
    "plan_schema_downgrade",
]
