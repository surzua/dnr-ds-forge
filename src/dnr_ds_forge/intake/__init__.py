"""Intake connectors for reading opportunities from DNR."""

from dnr_ds_forge.intake.dnr_bridge import DNRBridge, DNRBridgeError

__all__ = ["DNRBridge", "DNRBridgeError"]
