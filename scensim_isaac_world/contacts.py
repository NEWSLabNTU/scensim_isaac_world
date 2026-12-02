"""The world's contacts from PhysX's contact report, without Isaac (scensim issue 192): which
reporter touched which prim, and how hard. `IsaacWorld._collect_contacts` calls `rows` on the
frame's report. Pure Python, so it is tested with stub headers.

A contact is kept when one side is a reporter (the ego, a tracked body) and the other is not
ground: the world's `ground_paths`, the flat plane, the road detail's collision tiles, and,
once a soil zone is built, the soil zones' own ground (`SOIL_ROOT`: the cut copies of the
world's road, the flat box, the wheel plates; issue 192). Each reporting side has its
contact: two reporters touching are two (044).
"""
import math

SOIL_ROOT = "/World/soil"  # soil_tiles.ROOT; here so this module needs no pxr


def is_under(path, roots):
    """`path` is one of `roots` or below one."""
    return any(path == p or path.startswith(p + "/") for p in roots)


def rows(headers, data, path_of, by_path, reporters, is_ground, on_ground=None):
    """`[(handle, other, path, impulse)]`, one per reporting side of each contact pair that is
    not lost and not with ground; `impulse` the norm of each contact point's impulse, summed.
    `path_of(int)`: a header's actor as a prim path. `on_ground(header, mine, theirs)`: called
    for a reporter's contact with ground, which is dropped (the 0.0 pair's log, issue 192)."""
    out = []
    for header in headers:
        if str(header.type).endswith("CONTACT_LOST"):
            continue
        a0, a1 = path_of(header.actor0), path_of(header.actor1)
        for mine, theirs in ((a0, a1), (a1, a0)):
            handle = by_path.get(mine)
            if handle not in reporters:
                continue
            if is_ground(theirs):
                if on_ground is not None:
                    on_ground(header, mine, theirs)
                continue
            impulse = 0.0
            for i in range(header.contact_data_offset,
                           header.contact_data_offset + header.num_contact_data):
                v = data[i].impulse
                impulse += math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            out.append((handle, by_path.get(theirs, 0), theirs, impulse))
    return out


def separation(header, data):
    """The smallest separation among a pair's contact points (m; negative: penetrating), or
    None when it has none."""
    seps = [data[i].separation for i in range(header.contact_data_offset,
                                              header.contact_data_offset + header.num_contact_data)]
    return min(seps) if seps else None


ROCK_ROOT = "/World/RoadRocks"  # rock_layer.ROOT; here so this module needs no pxr


class WheelRocks:
    """Each stretch in which a wheel stands on a rock (scensim issue 203).

    A tyre meets the world through the vehicle's suspension query, not the contact report, so
    `rows` never sees a wheel on a rock. `substep` takes each wheel's ground contact every
    physics substep (aib's `Vehicle.contacts`: `on_ground`, `shape`, `load`); a stretch opens
    when a wheel on the ground stands on a collider under `ROCK_ROOT` and closes when the wheel
    leaves it (another shape, or off the ground). Its impulse is the load times the substep,
    summed: the rock's share of the wheel's support."""

    def __init__(self):
        self._open = {}  # (handle, wheel) -> stretch
        self._done = []

    def substep(self, handle, sim_time, dt, wheel_contacts):
        for wheel, c in enumerate(wheel_contacts):
            key = (handle, wheel)
            rock = c.shape if c.on_ground and is_under(c.shape, (ROCK_ROOT,)) else None
            s = self._open.get(key)
            if s is not None and s["rock"] != rock:
                self._done.append(self._open.pop(key))
                s = None
            if rock is None:
                continue
            if s is None:
                s = self._open[key] = {"handle": handle, "wheel": wheel, "rock": rock,
                                       "first_sim_time": sim_time, "substeps": 0,
                                       "max_load_n": 0.0, "impulse": 0.0}
            s["last_sim_time"] = sim_time
            s["substeps"] += 1
            s["max_load_n"] = max(s["max_load_n"], float(c.load))
            s["impulse"] += float(c.load) * dt

    def close(self):
        """Every stretch since the last `close`, the open ones ended."""
        out = self._done + list(self._open.values())
        self._done, self._open = [], {}
        return out


def as_contacts(stretches):
    """`World.step`'s contacts for `WheelRocks.close()`'s stretches (scensim issue 203, route
    A): ``(handle, 0, rock, impulse, "wheel_on_rock:<wheel>")``, an environment contact whose
    other_type names the wheel, judged by physical_verdict's static floor."""
    return [(s["handle"], 0, s["rock"], s["impulse"], f"wheel_on_rock:{s['wheel']}")
            for s in stretches]
