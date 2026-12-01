"""Source factories: ``(FetcherContext) -> SourcePlan``.

Modalities import the factories they need directly, in priority order.

A source module declares the politeness policies of the hosts it uses as
``HOST_POLICIES = {host_key: HostPolicy}`` (``"<provider>"`` for searches,
``"<provider>:cog"`` for pixel reads). :func:`host_policies` gathers them for
every context's ``NetClient``; a host with none gets ``DEFAULT_POLICY``.
"""
from __future__ import annotations

import importlib
from typing import Dict

# Every source module; list a new one here so its HOST_POLICIES are applied.
SOURCE_MODULES = ("gibs", "pc")


def host_policies() -> Dict[str, object]:
    """``{host_key: HostPolicy}`` declared by the source modules. A host key two
    modules both declare is an error: one of them would silently lose."""
    out: Dict[str, object] = {}
    for name in SOURCE_MODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        for key, pol in getattr(mod, "HOST_POLICIES", {}).items():
            if key in out:
                raise ValueError(f"host policy '{key}' declared twice (sources.{name})")
            out[key] = pol
    return out
