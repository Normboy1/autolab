"""Live 3D world: many vehicles and URDF/mesh scenery, steered over WebSocket/REST while running.

Start one with ``flightsim world worlds/demo.toml`` and open http://127.0.0.1:8080.
See docs/world.md.
"""

from .core import World, WorldError

__all__ = ["World", "WorldError"]
