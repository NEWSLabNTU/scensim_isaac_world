"""INITIAL_SPEED (scensim issue 204): an ego, the aib car, started at its scenario's speed.

The shell holds a SetInitialSpeed until the entity's start step (the first Step once SSv2's NPC
logic has started) and calls `set_initial_speed` right before it; the car (aib's
`Ego.start_at`) sets its velocity and its wheels' spin, then coasts until a command applies, by
acb's rule. Only an ego of the autoware interface takes a start speed: a commanded or autopilot
body is moved by its model or autopilot from rest on Isaac (issue 175's refusal stays here), and
another interface's commands do not follow acb's rule yet. Pure: the world holds `egos`
(handle -> aib Ego) and `physx`.
"""
from scensim_world_server.server import RequestError


class InitialSpeeds:
    """The World's INITIAL_SPEED hooks, for a world with `egos` and `physx`."""

    def initial_speed_taken(self, handle, speed):
        ego = self.egos.get(handle)
        if ego is None:
            raise RequestError(
                f"handle {handle}: on Isaac only an ego (the aib car) starts at speed; any "
                "other body starts at rest and its model or autopilot moves it (scensim issue "
                "204; issue 175)")
        if ego.ros.profile != "autoware":
            raise RequestError(
                f"{ego.name!r}: a {ego.ros.profile} ego cannot start at speed yet; only the "
                "autoware interface's commands follow acb's rule (scensim issue 204)")

    def set_initial_speed(self, handle, speed):
        ego = self.egos[handle]
        why = ego.start_at(speed, self.physx, ego.vehicle.t)
        if why:
            raise RuntimeError(f"SetInitialSpeed {speed} m/s for {ego.name!r}: {why}")
