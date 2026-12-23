"""The Isaac Sim world behind the world server (roadmap 037). Import after `SimulationApp`.

Every entity is an Xform at the SSv2 entity origin carrying a rigid body, with one child cube
collider placed and scaled to the declared box. A kinematic body's pose is written into the
Xform's translate and orient ops (PhysX follows a kinematic body's USD pose), and read back
from PhysX after the step, so the state scensim gets is the physics engine's, not an echo. A
tracked body (roadmap 044) is dynamic -- gravity, mass, the road under it -- and driven by
the velocity scensim sends, written through PhysX's tensor API before the substeps, as CARLA's
`set_target_velocity` is before its tick; scensim's fallback can make it kinematic for good. The
ego and tracked bodies report contacts; the scene reports kinematic pairs too. A pedestrian
stays a kinematic box and wears a CARLA walker that plays its walk or idle cycle by the speed
SSv2 moves it at (044 C, `walkers`).
Contacts with the ground (the flat plane, or a world's `ground_paths`) are not reported: a
body resting on its road is not a contact.

With an ego config (`--ego`, roadmaps 038, 045) the ego is not a box but aib's ego
(autoware_isaac_bridge: `aib.isaac.ego.Ego`, built from the config's rig): a PhysX vehicle
with Autoware's sensors and vehicle interface on its own ROS domain. Physics moves it, from
Autoware's commands, and SSv2 reads its pose back; a pose scensim sends for it is a teleport.
Rendering is then on every frame its sensors need, whatever the request asks.

A world with a surface map (`<map>/surfaces.yaml`, roadmap 047; `surface_layer`) sets each
ego wheel's friction every substep from the ground under it; in a soil zone the soil layer
(`soil`) sets it and pushes back on the body.
"""
import contextlib
import dataclasses
import logging
import math
import os
import time

import omni.kit.app
import omni.physx
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics

from scensim_world_server.world import World as WorldBase

from . import motion as body_motion, names, signals as signal_table, sky as scenario_sky
from . import contacts as contact_rows, surfaces, wheels as wheel_topic
from . import run_seed, vehicle_assets
from . import walkers as walker_gait
from .catalogue import check_ego, ego_body, ego_model, load_ego
from . import road_layer
from .initial_speed import InitialSpeeds
from . import authored as authored_stage, stage_record

# SimReady's label attribute and the Q-codes for a body whose asset has none (084)
QCODE_ATTR = "semantics:labels:wikidata_qcode"
CAR_QCODE = "Q1420"
KIND_QCODE = {"EGO": CAR_QCODE, "VEHICLE": CAR_QCODE, "PEDESTRIAN": "Q221488",
              "MISC_OBJECT": "Q2302426"}
from .surface_layer import MapFiles, SurfaceLayer, kinematic_wheels, sink_pose
from .world_server import PHYSICS_HZ

log = logging.getLogger("scensim_isaac_world")

# A step slower than this is logged with where the time went.
SLOW_STEP_S = 0.5
# 086 C6b's diagnostic: every this many steps, the step's split and the stage's render products
# at INFO (0: off)
STEP_SPLIT_EVERY = int(os.environ.get("SCENSIM_STEP_SPLIT_EVERY", "0") or 0)
ENTITIES = "/World/entities"
CHASE_CAMERA = "/World/chaseCamera"
SUN = "/World/sun"
SKY = "/World/sky"
SUN_ROTATE = (-50.0, 20.0, 30.0)  # our sun's default, where the scenario places none
# Renders after a preload: the first compiles the world's materials, the rest settle it.
PRELOAD_RENDERS = 5
# The preload's throwaway ego warms its sensors until they deliver, up to this many frames
# (aib's default is 60): on a cold shader cache Town01's materials compile on the sensors'
# first renders for minutes, and 60 frames (8.5 s) left that to the scenario's ego, whose
# spawn then outran the bridge's 120 s wait (csb roadmap 077, G37). The world server's own
# start-up limit bounds it.
PRELOAD_WARM_FRAMES = 1200
# A handle the server never gives out (they start at 1): the preload's throwaway ego.
WARM_UP_HANDLE = 0
ENVIRONMENT = "/World/env"
GROUND_PLANE = "/World/defaultGroundPlane"
# A tracked body's collider material (roadmap 044): friction against the road. Lower than
# PhysX's default 0.5 so the velocity scensim sets once per frame is not eaten by sliding friction
# over the frame's substeps; a body held back by a contact is held by the contact, not this.
TRACKED_MATERIAL = "/World/Looks/csbTrackedBody"
TRACKED_FRICTION = float(os.environ.get("SCENSIM_TRACKED_FRICTION", "0.1"))
# Where a despawned entity spends its last step (`despawn`): a point of its own under the
# world, `body_motion.bury_point` (issue 040).
BURY_Z = body_motion.BURY_Z
# The PhysX step that hands a structural stage edit over between frames, s (`_egos_keep_motion`).
FLUSH_STEP = 1e-6
# Traffic signals (roadmap 044 B): the lamps' bulbs in a CARLA town's SimReady export, by
# the colour they show (nested Green -> Yellow -> Red), and the materials their lenses wear.
SIGNAL_ID_ATTR = "omni:simready:signalID"
BULBS = {"GREEN": "GreenLight", "AMBER": "YellowLight", "RED": "RedLight"}
SIGNAL_LOOKS = "/World/Looks/csbSignals"
# CARLA's MI_StreetLightsOff.mdl LightColor per colour (the export's red is CARLA's own).
SIGNAL_LIGHT = {"RED": (1.0, 0.015686, 0.0, 1.0), "AMBER": (1.0, 0.35, 0.0, 1.0),
                "GREEN": (0.0, 1.0, 0.2, 1.0), "OFF": (0.001, 0.001, 0.001, 1.0)}
# Kind -> display colour (sRGB): what an operator watching on VNC tells apart.
COLOURS = {
    "EGO": (0.10, 0.45, 0.85),
    "VEHICLE": (0.80, 0.30, 0.15),
    "PEDESTRIAN": (0.95, 0.80, 0.10),
    "MISC_OBJECT": (0.55, 0.55, 0.55),
}


def _isaac_version():
    """`6.2.0 (Kit 110.4.0)`: the pip package's version and Kit's."""
    from importlib.metadata import PackageNotFoundError, version

    kit = omni.kit.app.get_app().get_build_version().split("+")[0]
    try:
        return f"{version('isaacsim')} (Kit {kit})"
    except PackageNotFoundError:
        return f"Kit {kit}"


def _quat(wxyz):
    w, x, y, z = wxyz
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    return Gf.Quatd(w / n, x / n, y / n, z / n)


class IsaacWorld(InitialSpeeds, WorldBase):
    """The world protocol's `World` on Isaac Sim (roadmap 046: `scensim_world_server`)."""

    simulator_name = "isaac"
    # READBACK_AFTER_STEP (scensim issue 161): the shell reads the weather back again after
    # the step that follows a send
    # ROAD_CONDITION_APPLIED and ROAD_ZONES (092 K9f-a): the road state read back from the
    # surface layer, the zones a condition named among it
    # INITIAL_SPEED (scensim issue 204): an ego starts at its scenario's speed (initial_speed)
    # SURFACE_MAP_APPLIED (scensim #30): the road read-back names the surface map in use
    capabilities = ("SIGNALS", "TRACKED_MOTION", "CONTACTS", "ROAD_CONDITION", "ENVIRONMENT",
                    "ENVIRONMENT_APPLIED", "READBACK_AFTER_STEP", "ROAD_CONDITION_APPLIED",
                    "ROAD_ZONES", "INITIAL_SPEED", "SURFACE_MAP_APPLIED")
    # The bridge splits SSv2's step into PhysX steps of at most this (the world server's
    # --physics-hz, default world_server.PHYSICS_HZ).
    max_physics_dt = 1 / PHYSICS_HZ

    @property
    def simulator_version(self):
        return f"Isaac Sim {self.isaac_version}"

    def __init__(self, physics_dt=1 / PHYSICS_HZ, ego_config=None, ego_domain=None, follow=False,
                 surface_maps=None, record=None, record_view="offroad", state_dir=None,
                 record_ecu_inputs=False, ecu_inputs_dir=None,
                 wheels_topic=True):
        """`surface_maps`: `{usd realpath: MapFiles}` (`surface_layer.register`; a
        `(surfaces.yaml, map origin)` pair is one too). `record`: a directory for each
        scenario's first ego's pictures and soil state (`recorder`), or None; `record_view`:
        its view (`recorder.VIEWS`). `state_dir`: where the server writes for a map
        (`names`), or None: into the map directory. `ecu_inputs_dir`: a directory for every
        ego's onboard-computer inputs (`ecu_inputs_log`, scensim #366), or None. `wheels_topic`:
        publish `/scensim/wheels` (`wheels`) on the ego's domain."""
        self.isaac_version = _isaac_version()
        self.follow = follow
        self.record = record
        self.record_view = record_view
        self.record_ecu_inputs = record_ecu_inputs  # `ecu_in` in state.jsonl (scensim #25)
        self.recorder = None
        self.ecu_inputs_dir = ecu_inputs_dir
        self.ecu_logs = {}  # handle -> its ego's EcuInputsLog (scensim #366)
        self.surface_maps = {k: MapFiles.of(v) for k, v in (surface_maps or {}).items()}
        self.state_dir = state_dir
        self.wheels_topic = wheels_topic
        self.wheels_pub = None  # wheels.Publisher, made with the first ego
        self.wheels_every = wheel_topic.Decimator(wheel_topic.PERIOD)
        self.surface = None  # SurfaceLayer of the loaded world, if it has a surface map
        # 091 W13: an authored world's values the server replaced for the run, `{attribute
        # path: {"authored": ..., "used": ...}}` (W15 puts them in `provenance.stage`)
        self.stage_overrides = {}
        self.stage_provenance = None
        self.authored_ground = None  # its reader (`authored.GroundReader`), None: not authored
        self.sky = scenario_sky.Sky()  # the scenario's weather and time of day (047)
        self.sky_moved_at = 0.0  # the clock when an animated time last moved the sun, s
        self.latitude = 0.0  # the loaded map's, deg
        self.light_backup = None  # the world's lights as they were, while the scenario's sun rules
        self.ego_config = None
        self.ego_rig = None
        self.ecu_traces = None  # each ego's ECU trace file, from the config's (issue 222)
        self.ego_ros = None
        if ego_config:
            from isaacsim.core.utils.extensions import enable_extension

            # aib's ego config and the rig it names (the vehicle, generated from aib's spec).
            self.ego_config, self.ego_rig = load_ego(ego_config)
            from .ecu_traces import EcuTraces

            self.ecu_traces = EcuTraces(self.ego_config.ecu_trace)
            if ego_domain is not None:
                # The ego stack's domain wins over the config's: both come from one setting
                # (EGO_ROS_DOMAIN_ID) so two checkouts on a host do not share a graph.
                self.ego_config.domain = int(ego_domain)
            for ext in ("isaacsim.sensors.experimental.rtx", "isaacsim.sensors.rtx.nodes"):
                enable_extension(ext)
            omni.kit.app.get_app().update()
            from aib.ros import EgoRos

            self.ego_ros = EgoRos.from_config(self.ego_config, self.ego_rig)
            self.ego_ros.publish_clock(0.0)
            log.info("egos are aib's %s (%s, rig %s)", self.ego_rig.name, ego_config,
                     self.ego_rig.path)
        self.world = World(stage_units_in_meters=1.0, physics_dt=physics_dt,
                           rendering_dt=physics_dt)
        self.dt = physics_dt
        self.max_physics_dt = physics_dt  # what Hello tells the bridge
        self.stage = omni.usd.get_context().get_stage()
        # CARLA's vehicles exported to USD (SCENSIM_VEHICLE_USD): an entity whose Spawn names one
        # wears it; any other stays the box.
        self.vehicle_assets = vehicle_assets.VehicleAssets()
        if self.ego_rig is not None:
            # The check that the body the ego wears is the car the rig (and Autoware's
            # vehicle_info, generated from the same spec) describes: a mismatch stops the
            # server here, not a drive later (043).
            model = ego_model(self.ego_rig)
            physics = self.vehicle_assets.physics(model)
            if physics is None:
                log.warning("no CARLA physics for the ego's %s in the catalogue (run "
                            "scripts/dump_vehicle_physics.py): its geometry is not checked", model)
            check_ego(self.ego_rig, physics)
            log.info("ego vehicle: %s", self.ego_rig.vehicle)
        # The flat ground, built locally: Isaac's default plane came from NVIDIA's S3 bucket
        # (scensim issue 117). Same path, collider and contact values; no light of its own.
        from aib.isaac import ground
        ground.add_ground_plane(self.stage, GROUND_PLANE)
        UsdGeom.Xform.Define(self.stage, ENTITIES)
        # Light for cameras (a viewport, 038's watching; the lidar needs none): the flat ground
        # brings none, and a loaded world may bring its own.
        sun = UsdLux.DistantLight.Define(self.stage, SUN)
        sun.CreateIntensityAttr(2500.0)
        sun.CreateAngleAttr(1.0)
        UsdGeom.XformCommonAPI(sun.GetPrim()).SetRotate(Gf.Vec3f(*SUN_ROTATE))
        UsdLux.DomeLight.Define(self.stage, SKY).CreateIntensityAttr(600.0)
        self.loaded_usd, self.loaded_ground = None, []
        for prim in self.stage.Traverse():
            if prim.IsA(UsdPhysics.Scene):
                PhysxSchema.PhysxSceneAPI.Apply(prim)
                for name in ("reportKinematicKinematicPairs", "reportKinematicStaticPairs"):
                    attr = prim.GetAttribute(f"physxScene:{name}")
                    if not attr:
                        attr = prim.CreateAttribute(f"physxScene:{name}", Sdf.ValueTypeNames.Bool)
                    attr.Set(True)
        self.ground = [GROUND_PLANE]
        self.entities = {}  # handle -> (path, translate op, orient op)
        # handle -> (path, box centre, box dims, qcode): what an ego's lidar classes the
        # points of a body spawned after its StableIdMap by (aib.intensity, roadmap 084)
        self.lidar_boxes = {}
        try:
            from aib import intensity as lidar_intensity

            lidar_intensity.set_entity_source(self._lidar_boxes)
        except ImportError:  # an aib without the spec's lidar intensity
            pass
        self.tracked = {}  # handle -> centre of mass in the body frame (dynamic bodies, 044)
        self.sim_view = None  # omni.physics.tensors simulation view, made on first use
        self.tracked_view = None  # (handles, rigid body view) over the tracked bodies in PhysX
        # Tracked bodies spawned since the last step: not in PhysX until it simulates, so
        # their first drive goes through USD (pose, initial velocity), read at their creation.
        self.fresh = set()
        self.buried = []  # despawned entities' paths, deleted after the next step
        self.walking = {}  # handle -> a pedestrian's walker: its cycles, SkelAnimation, gait (044 C)
        self.rolling = {}  # handle -> an NPC vehicle's (path, wheels, mass) on the soil (047 S4)
        self.sunk = {}  # rolling handle -> its body's deepest drop on this pass (052 step 4)
        self.tracked_pose = {}  # handle -> a tracked NPC vehicle's (x, y, yaw) from PhysX
        self.walker_cycles = {}  # walker id -> its cycles, loaded once
        # Catalogue bodies this process has rendered: the first render of one compiles its
        # materials (40 s for a MetaHuman walker), which `spawn` takes, not a Step (044).
        self.rendered_bodies = set()
        self.ground_cache = {}  # prim path -> whether it is ground (contacts)
        self.soil_pair_logged = False  # issue 192: the first soil-ground pair, logged once a load
        self.signal_table = []  # the map's signals, as LoadWorld gave them (044 B)
        self.signal_colours = {}  # OpenDRIVE id -> colour shown
        self.lenses = {}  # OpenDRIVE id -> {colour: [lens prim paths]}
        self.signal_groups = []  # [(regulatory element id, colour)] for Autoware
        self.by_path = {}  # rigid body path -> handle
        self.reporters = set()  # handles whose contacts are reported (the ego)
        self.egos = {}  # handle -> Ego (038)
        self.projector = None  # the ego's GNSS projector, the loaded map's (load)
        self.physx = omni.physx.get_physx_interface()
        self.sim = omni.physx.get_physx_simulation_interface()
        if self.ego_config is not None:
            # Vehicle context, collision groups, friction table: before the simulation starts
            # (PhysX ignores the vehicle context's axes once it runs).
            # The road's groups too (issue 123): a group made once the simulation runs is not
            # applied to colliders PhysX already holds.
            from scensim_isaac_world import rock_layer

            rock_layer.define_groups(self.stage)
        self.world.reset()
        self.world.play()
        self._warm_tracking()

    # --- World -----------------------------------------------------------------------------

    def load(self, usd, ground_paths, signals=(), request=None):
        self._reset_sky()
        self.latitude = scenario_sky.map_latitude(request.map_dir) \
            if request is not None and request.map_dir else 0.0
        self.projector = self._projector(request)
        # A world named through the environment (`${SCENSIM_CARLA_USD}/...`, roadmap 076 A9).
        usd = names.requested_usd(usd, request.map_dir if request is not None else None)
        self._load_env(usd, ground_paths)
        self._load_signals(list(signals))
        return run_seed.report(request)

    @staticmethod
    def _projector(request):
        """The ego's GNSS projector (aib.frames.Projector): the map's (`map_dir`'s
        map_projector_info.yaml, MGRS or none) about `map_origin`, so Autoware's GNSS
        initialization finds the ego on the map; none (TransverseMercator at (0, 0), CARLA's
        towns) without a map dir."""
        if request is None or not request.map_dir:
            return None
        from aib.frames import Projector

        o = request.map_origin
        p = Projector.from_map(request.map_dir, (o.x, o.y, o.z))
        log.info("ego GNSS: %s about map origin (%.1f, %.1f, %.1f)", p.name, o.x, o.y, o.z)
        return p

    def _load_env(self, usd, ground_paths):
        usd = os.path.realpath(usd) if usd else usd
        for handle in list(self.entities):
            self.despawn(handle)
        self.ground_cache.clear()
        self.soil_pair_logged = False
        if self.surface is not None:
            self._save_ruts()
            # The soil zones' own ground goes, and the world's comes back under it.
            self.surface.remove_tiles()
        plane = self.stage.GetPrimAtPath(GROUND_PLANE)
        if self.stage.GetPrimAtPath(ENVIRONMENT) and names.keep_loaded_world(
                usd, ground_paths, self.loaded_usd, self.loaded_ground):
            # The same world (preloaded, or the last episode's): keep it, shaders and all.
            self.ground = list(ground_paths)
            self._load_surfaces(usd)
            return
        if usd and usd == self.loaded_usd and self.stage.GetPrimAtPath(ENVIRONMENT):
            log.warning("issue 152: world %s was loaded with ground paths %s and is asked for "
                        "with %s: loaded again (PhysX keeps a collider's groups from its first "
                        "intake, so the kept world's ground would stay outside roadBase); a "
                        "preload should name the world file's ground paths", usd,
                        list(self.loaded_ground or []), list(ground_paths))
        if self.stage.GetPrimAtPath(ENVIRONMENT):
            self.stage.RemovePrim(ENVIRONMENT)
        self.loaded_usd, self.loaded_ground = None, []
        if usd:
            # A course's props through a `carla-usd` link that is not beside it: from a
            # stand-in directory in the map's state (`names.staged_world`).
            entry = self.surface_maps.get(usd)
            source = names.staged_world(usd, entry.state if entry is not None else None)
            if source != usd:
                log.info("world %s: loaded from %s (its carla-usd link, to %s)", usd, source,
                         names.carla_usd_root())
            add_reference_to_stage(usd_path=source, prim_path=ENVIRONMENT)
            plane.SetActive(False)
            self.stage_overrides = {}
            if entry is not None and entry.authored:
                self._authored_physics()
            self.ground = list(ground_paths)
            self.loaded_usd, self.loaded_ground = usd, list(ground_paths)
        else:
            plane.SetActive(True)
            self.ground = [GROUND_PLANE, *ground_paths]
        # Our sun and sky only where the world brings no light of its own (a CARLA town
        # exported with SimReady has its sky and sun; doubling them washes the picture out).
        env = self.stage.GetPrimAtPath(ENVIRONMENT)
        own = bool(env) and any(p.HasAPI(UsdLux.LightAPI) for p in Usd.PrimRange(env))
        for path in (SUN, SKY):
            self.stage.GetPrimAtPath(path).SetActive(not own)
        # After the world is in: a soil zone with its own ground cuts the world's out.
        self._load_surfaces(usd)

    def _load_surfaces(self, usd):
        """The world's surface map, read again at every load (an edit needs no restart); a
        world without one gets the empty map, every wheel on the reference class (054 T1: the
        tire's curve is the class's on any ground)."""
        self.authored_ground = None
        self.stage_provenance = None
        self.surface = self._no_map()
        entry = self.surface_maps.get(usd)
        if entry is None:
            return
        if entry.authored:
            self._authored_ground(entry.surfaces)
            self._stage_record(usd, entry)
        path, origin = entry.surfaces, entry.origin
        map_dir = entry.map_dir or os.path.dirname(path)
        roots = tuple(dict.fromkeys(r for r in (entry.state, map_dir) if r))
        if os.path.exists(path):
            smap = surfaces.load(path)
            if entry.state:
                # Ruts saved into the map's state; sets looked for there, then beside the map.
                smap = dataclasses.replace(smap, ruts_dirs=tuple(
                    os.path.join(d, surfaces.RUTS_DIR)
                    for d in (entry.state, entry.map_dir or os.path.dirname(path))))
            self.surface = SurfaceLayer(self.stage, smap, origin,
                                        self._apply_force, self._make_tiles,
                                        self.authored_ground)
        else:  # no surfaces.yaml: named maps may still be there
            self.surface.origin = tuple(float(c) for c in origin)
            self.surface.make_tiles = self._make_tiles
        # 056, 086 C4: the maps a scenario may name (`scensim.surface_map`)
        self.surface.surface_dirs = tuple(os.path.join(r, surfaces.SURFACES_DIR) for r in roots)
        self.surface.ruts_roots = roots
        self._load_road(entry.road, origin, entry.map_dir, entry.state)
        if not os.path.exists(path):
            return
        log.info("surface map %s: %d zone(s)", path, len(self.surface.map.zones))
        for zid, cls, why in self.surface.map.unvalidated:
            log.warning("surface map %s: zone %s: soil on unvalidated %s parameters: %s", path,
                        zid, cls, why)
        if self.surface.tiles:
            self._settle_cut()

    def _authored_ground(self, surfaces_file):
        """An authored world (091 W13): its stage checked, refused with every problem listed;
        the surface layers made for it read each collider's authored ground (`authored`). A
        token names a class of the map's table (its `surfaces.yaml`'s, else the default)."""
        table = (surfaces.load(surfaces_file).table if os.path.exists(surfaces_file)
                 else self.surface.map.table)
        problems = authored_stage.problems(self.stage, table.classes, ENVIRONMENT)
        edited = authored_stage.edited_layers(self.stage)
        problems += [f"{layer}: edited by the server (it writes into its own layers only)"
                     for layer in edited]
        if problems:
            raise surfaces.SurfaceError("authored world:\n" + "\n".join(problems))
        self.authored_ground = authored_stage.GroundReader(self.stage, table.classes)
        self.surface.ground = self.authored_ground
        log.info("authored world: the stage's ground wins where no zone covers it "
                 "(token, then material, then the label's default)")

    def _stage_record(self, usd, entry):
        """An authored world's `provenance.stage` (091 W15, design 3.4), once per load, into
        the map's state directory (`stage_record.FILE`) for the run's result; file hashes kept
        there by size and mtime. An unresolved dependency refuses the load, naming it."""
        where = entry.state or entry.map_dir or os.path.dirname(entry.surfaces)
        cache = stage_record.HashCache(os.path.join(where, stage_record.CACHE))
        try:
            rec = stage_record.record(usd, self.stage_overrides,
                                      {"surfaces.yaml": entry.surfaces,
                                       "road_detail.yaml": entry.road}, cache,
                                      map_dir=entry.map_dir)
        except stage_record.Unresolved as e:
            raise surfaces.SurfaceError(f"authored world: {e}") from None
        self.stage_provenance = rec
        out = stage_record.write(where, rec)
        h = rec["hashing"]
        log.info("authored world: stage %s sha256 %s (%d layers, %d assets; %d of %d files "
                 "hashed in %.1f s) -> %s", rec["root"], rec["sha256"][:12], len(rec["layers"]),
                 len(rec["assets"]), h["files_hashed"], h["files"], h["seconds"], out)

    def _authored_physics(self):
        """An authored world's own physics scenes off for the run (the server's scene steps;
        scensim owns time), their gravity on the server's; what was replaced recorded."""
        ours = next((p for p in self.stage.Traverse() if p.IsA(UsdPhysics.Scene)
                     and not str(p.GetPath()).startswith(ENVIRONMENT + "/")), None)
        for path, direction, magnitude, tsps in authored_stage.authored_scenes(
                self.stage, ENVIRONMENT):
            prim = self.stage.GetPrimAtPath(path)
            prim.SetActive(False)  # an opinion in the server's layer, not the user's
            if ours is not None:
                scene = UsdPhysics.Scene(ours)
                if direction is not None:
                    scene.GetGravityDirectionAttr().Set(Gf.Vec3f(*direction))
                if magnitude is not None:
                    scene.GetGravityMagnitudeAttr().Set(magnitude)
            used = round(1.0 / self.dt)
            if tsps is not None and tsps != used:
                self.stage_overrides[f"{path}.physxScene:timeStepsPerSecond"] = {
                    "authored": tsps, "used": used}
            log.info("authored world: physics scene %s off for the run (gravity %s, %s; "
                     "%s steps/s authored, %d used)", path, direction, magnitude, tsps, used)

    def _load_road(self, path, origin, map_dir=None, state=None):
        """The world's road detail (066 R3, `road_layer`), on the surface layer. None: said
        when the map's course record has features that no map file carries (scensim issue
        177)."""
        if not os.path.exists(path):
            unread = road_layer.course_record_unread(map_dir, state)
            if unread:
                log.warning("%s", unread)
            return
        layer = self.surface
        table = layer.map.table if getattr(layer, "map", None) is not None else None
        classes = set((table or surfaces.load_classes()).classes)
        corridors = road_layer.load(path, classes=classes)
        # 086 C5c: the record's shoulder and run-off strips, zones under the map's own
        layer.add_record_zones(road_layer.strip_zones(corridors))
        layer.road = road_layer.RoadLayer(corridors, origin, self._apply_force)
        layer.road_meshes = road_layer.MeshStream(self.stage, layer.road)
        # issue 168: the world's road drawn under the detail, so a ray meets the detail's
        # potholes and ruts, not the base road over them
        from . import base_drop

        layer.base_render = road_layer.BaseRender(
            self.stage, base_drop.render_paths(path, self.ground), base_drop.drop(path, corridors))
        from . import rock_layer

        # The detail's collision tiles, with or without rocks (issue 119): the true surface the
        # chassis and its skid plate meet, and where the rocks rest. Ground for the contacts,
        # as the world's own road is, not the static world a scenario fails on hitting (issue
        # 033). The wheels' ground query does not see them (R5's contact is their detail).
        layer.road_colliders = rock_layer.DetailColliders(self.stage, layer.road)
        self.ground = [*self.ground, rock_layer.COLL_ROOT]
        self.ground_cache.clear()
        if layer.road.rocks is not None:  # 066 R4: the corridors' rocks, streamed
            layer.road_rocks = layer.road.rock_stream = rock_layer.RockStream(
                self.stage, layer.road, self.physx,
                ground=rock_layer.base_ground(self.ground, road_layer.load_ground(path)),
                colliders=layer.road_colliders)  # rocks stay contacts
        # One physics step now, so PhysX takes in the road's groups and the rock pool's parked
        # prims (about a thousand, one stage edit) before the first ego: made in the same batch,
        # the ego sometimes got no body (issue 039; 2 of 12 runs, 0 of 8 with this step).
        self.world.step(render=False)
        log.info("road detail %s: %d corridor(s)%s; the egos' tire contact is the road layer's",
                 path, len(layer.road.detail.corridors),
                 ", with rocks" if layer.road.rocks is not None else "")

    def _settle_cut(self, steps=10):
        """A few physics steps of their own for a soil zone's cut (collision switched off on
        the town's meshes, new collision copies): handed to PhysX in the same step as a new
        ego, the ego was not in the physics scene (preload's warm-up ego:
        `get_rigidbody_transformation` without a position; the server respawned 33 times)."""
        t = time.perf_counter()
        for _ in range(steps):
            self.world.step(render=False)
        log.info("soil zones' cut settled in %d steps, %.1f s", steps, time.perf_counter() - t)

    def _save_ruts(self):
        """The ending scenario's ruts, if a wheel made any, to `<map>/ruts/runs/<time>.npz`
        (047 D5; `<state dir>/<map>/ruts/runs/` with a state directory): a set any later
        scenario can start from once copied to `<that ruts dir>/<name>.npz` (`scensim.ruts`)."""
        layer = self.surface
        if layer is None or layer.base.path == surfaces.NO_MAP:
            return
        try:
            layer.save_ruts(surfaces.ruts_dir(layer.base) / "runs")
        except OSError as e:  # a read-only map directory costs the save, not the run
            log.warning("ruts not saved: %s", e)

    def _make_tiles(self, zone, spacing, origin):
        from .soil_tiles import SoilTiles

        tiles = SoilTiles(self.stage, zone, spacing, origin, cut_root=ENVIRONMENT)
        # Issue 192: the soil zones' own ground (the cut copies of the world's road, the flat
        # box, the wheel plates) is ground, as the road it replaces was; nothing there is a body
        # a scenario hits (the ruts and ridges are render meshes, without collision).
        if contact_rows.SOIL_ROOT not in self.ground:
            self.ground = [*self.ground, contact_rows.SOIL_ROOT]
            self.ground_cache.clear()
        return tiles

    def _apply_force(self, path, force, position):
        """A force (N) at a world point on body `path` for the next physics step (the soil's
        resistance, 047 S3)."""
        self.sim.apply_force_at_pos(omni.usd.get_context().get_stage_id(),
                                    PhysicsSchemaTools.sdfPathToInt(path), force, position)

    def set_road_condition(self, friction_scale, wetness, properties):
        """`ROAD_CONDITION` (047 S2): the scenario's road state on the surface layer. A world
        with no surface map gets one for a condition that changes something: every label
        the reference class, no zones (so a zone property is refused)."""
        if self.surface is None:
            self.surface = self._no_map()
        self.surface.set_condition(friction_scale, wetness, properties)
        if self.surface.cut_changed:  # a named map's soil zones cut the ground (056)
            self.surface.cut_changed = False
            if self.surface.tiles:
                self._settle_cut()

    def applied_road_condition(self, zone_ids):
        """`ROAD_CONDITION_APPLIED` (092 K9f-a): the road state the surface layer holds now
        (`surfaces.applied_condition`), and the named map in use (scensim #30); with no surface
        map, the default road, no zone and the map's own."""
        if self.surface is None:
            return {"friction_scale_factor": 1.0, "wetness": "dry", "zones": {},
                    "surface_map": ""}
        return surfaces.applied_condition(self.surface.map, self.surface.condition, zone_ids,
                                          self.surface.named)

    def _no_map(self):
        """The surface layer of a world without a surface map: every label the reference
        class, no zones (so a zone property is refused)."""
        return SurfaceLayer(self.stage, surfaces.parse({}, surfaces.NO_MAP),
                            apply_force=self._apply_force, ground=self.authored_ground)

    def reset(self, handles):
        """A new owner, or a release: the entities go, the road goes back to the map's, the sky
        to the world's own."""
        super().reset(handles)
        self._reset_sky()
        if self.surface is not None:
            self._save_ruts()
            self.surface.back_to_own()  # a named map (056) goes with its scenario
            self.surface.set_condition()
            self.surface.fresh_soil()
            if self.surface.cut_changed:
                self.surface.cut_changed = False
                if self.surface.tiles:
                    self._settle_cut()

    # --- The scenario's weather and time of day (047; `sky`) ------------------------------

    def set_environment(self, weather, time_of_day, sim_time=0.0):
        """`ENVIRONMENT`: what Isaac can show of the scenario's weather and time of day (`sky`);
        a ValueError (snow) changes nothing."""
        before = self.sky
        self.sky = self.sky.with_(weather, time_of_day, now=sim_time)
        self.sky_moved_at = sim_time
        if before.rain_rate and self.sky.rain_rate == 0.0:
            log.warning("rain stopped: the RTX lidar does not fully recover (measured: 29 % "
                        "fewer points per scan after rain at 0 mm/h), until the server restarts")
        self._apply_sky(sim_time)
        lights = self.sky.lights(self.latitude, sim_time)
        log.info("weather %s, time of day %s (latitude %.2f): changed %s; lights %s, fog %s, "
                 "rain %s mm/h", weather, time_of_day and time_of_day.get("date_time"),
                 self.latitude, ", ".join(self.sky.changed) or "nothing",
                 None if lights is None else
                 f"sun x{lights[1]:.2f} toward {tuple(round(c, 2) for c in lights[0] or ())}, "
                 f"dome x{lights[2]:.2f}", self.sky.fog_visual_range, self.sky.rain_rate)

    def applied_environment(self):
        """`ENVIRONMENT_APPLIED` (092 K9): the fog, rain and sun the renderer holds now, read
        from its settings and the sun light (`sky.read_back`)."""
        import carb

        settings = carb.settings.get_settings()
        direction = None
        prim = self.stage.GetPrimAtPath(SUN) if self.light_backup is not None else None
        if prim:
            m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
            d = m.TransformDir(Gf.Vec3d(0, 0, 1))
            direction = (d[0], d[1], d[2])
        return scenario_sky.read_back(self.sky, settings.get, direction)

    def _apply_sky(self, now):
        import carb

        settings = carb.settings.get_settings()
        if self.sky.rain_rate is not None:
            settings.set_float(scenario_sky.RAIN_RATE, float(self.sky.rain_rate))
        fog = self.sky.fog_settings()
        if fog:
            for path, value in fog.items():
                (settings.set_bool if isinstance(value, bool) else settings.set_float)(path, value)
        else:
            settings.set_bool(f"{scenario_sky.FOG}/enabled", False)
        lights = self.sky.lights(self.latitude, now)
        if lights is None:
            self._give_back_lights()
            return
        direction, sun_f, dome_f = lights
        self._take_lights()
        sun = UsdLux.DistantLight(self.stage.GetPrimAtPath(SUN))
        sun.GetIntensityAttr().Set(self.light_backup["sun_base"] * sun_f)
        if direction is not None:
            # A distant light shines down its -Z: its +Z toward the sun.
            q = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*direction)).GetQuat()
            xf = UsdGeom.Xformable(sun.GetPrim())
            orient = [op for op in xf.GetOrderedXformOps()
                      if op.GetOpType() == UsdGeom.XformOp.TypeOrient]
            if not orient:
                xf.ClearXformOpOrder()
                orient = [xf.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)]
            orient[0].Set(Gf.Quatd(q.GetReal(), *q.GetImaginary()))
        for path, intensity in self.light_backup["domes"].items():
            prim = self.stage.GetPrimAtPath(path)
            if prim:
                UsdLux.DomeLight(prim).GetIntensityAttr().Set(intensity * dome_f)

    def _take_lights(self):
        """The scenario's sun rules: the world's own distant lights off, ours on with their
        brightness, the domes' intensities kept to scale and to put back."""
        if self.light_backup is not None:
            return
        sun = UsdLux.DistantLight(self.stage.GetPrimAtPath(SUN))
        backup = {"active": {SUN: sun.GetPrim().IsActive()}, "domes": {},
                  "sun": {"intensity": sun.GetIntensityAttr().Get(),
                          "angle": sun.GetAngleAttr().Get()},
                  "sun_base": sun.GetIntensityAttr().Get()}
        env = self.stage.GetPrimAtPath(ENVIRONMENT)
        prims = list(Usd.PrimRange(env)) if env else []
        own_suns = [p for p in prims if p.IsA(UsdLux.DistantLight) and p.IsActive()]
        if own_suns:
            first = UsdLux.DistantLight(own_suns[0])
            backup["sun_base"] = first.GetIntensityAttr().Get() * \
                2.0 ** (first.GetExposureAttr().Get() or 0.0)
            sun.GetAngleAttr().Set(first.GetAngleAttr().Get())
        # Everything read before anything is deactivated: a deactivated prim's descendants
        # expire (SimReady's sun has children), and touching one raises.
        domes = [p for p in prims if p.IsA(UsdLux.DomeLight) and p.IsActive()
                 and not any(p.GetPath().HasPrefix(q.GetPath()) for q in own_suns)]
        for p in own_suns:
            backup["active"][str(p.GetPath())] = True
            p.SetActive(False)
        sun.GetPrim().SetActive(True)
        sky_prim = self.stage.GetPrimAtPath(SKY)
        if sky_prim and sky_prim.IsActive():
            domes.append(sky_prim)
        for p in domes:
            backup["domes"][str(p.GetPath())] = UsdLux.DomeLight(p).GetIntensityAttr().Get()
        self.light_backup = backup

    def _give_back_lights(self):
        b, self.light_backup = self.light_backup, None
        if b is None:
            return
        for path, active in b["active"].items():
            prim = self.stage.GetPrimAtPath(path)
            if prim:
                prim.SetActive(active)
        for path, intensity in b["domes"].items():
            prim = self.stage.GetPrimAtPath(path)
            if prim:
                UsdLux.DomeLight(prim).GetIntensityAttr().Set(intensity)
        sun = UsdLux.DistantLight(self.stage.GetPrimAtPath(SUN))
        sun.GetIntensityAttr().Set(b["sun"]["intensity"])
        sun.GetAngleAttr().Set(b["sun"]["angle"])
        xf = UsdGeom.Xformable(sun.GetPrim())
        xf.ClearXformOpOrder()
        UsdGeom.XformCommonAPI(sun.GetPrim()).SetRotate(Gf.Vec3f(*SUN_ROTATE))

    def _reset_sky(self):
        """The world's own lights, no fog, no rain."""
        import carb

        had_rain = bool(self.sky.rain_rate)
        self.sky = scenario_sky.Sky()
        self._give_back_lights()
        settings = carb.settings.get_settings()
        settings.set_bool(f"{scenario_sky.FOG}/enabled", False)
        if had_rain:
            settings.set_float(scenario_sky.RAIN_RATE, 0.0)

    # --- Traffic signals (roadmap 044 B) --------------------------------------------------

    def _lamps(self):
        """`[(path, signal id, (x, y, z))]`: the world's traffic light prims (SimReady writes
        CARLA's OpenDRIVE id into `omni:simready:signalID`)."""
        env = self.stage.GetPrimAtPath(ENVIRONMENT)
        out = []
        if not env:
            return out
        it = iter(Usd.PrimRange(env))
        for prim in it:
            attr = prim.GetAttribute(SIGNAL_ID_ATTR)
            if attr and attr.HasValue():
                t = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                    Usd.TimeCode.Default()).ExtractTranslation()
                out.append((str(prim.GetPath()), str(attr.Get()), (t[0], t[1], t[2])))
                it.PruneChildren()
        return out

    def _lenses_of(self, lamp_path):
        """`{colour: [lens paths]}` of a lamp: under each bulb prim, the meshes of its
        `SM_TLights_Leds` that wear CARLA's street light material (the lens, not the body)."""
        from pxr import UsdShade

        out = {c: [] for c in BULBS}
        names = {v: k for k, v in BULBS.items()}
        lamp = self.stage.GetPrimAtPath(lamp_path)
        # An instanced lamp shares its meshes: made its own, so its lenses can be rebound.
        for prim in Usd.PrimRange(lamp, Usd.TraverseInstanceProxies()):
            if prim.IsInstance():
                prim.SetInstanceable(False)
        for prim in Usd.PrimRange(lamp):
            colour = names.get(prim.GetName())
            if colour is None:
                continue
            for leds in prim.GetChildren():
                for mesh in leds.GetChildren():
                    if not mesh.IsA(UsdGeom.Mesh):
                        continue
                    mat = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
                    # CARLA's lens material, or ours when the world stayed loaded since an
                    # earlier LoadWorld bound it.
                    if mat and ("streetlight" in mat.GetPrim().GetName().lower()
                                or mat.GetPath().HasPrefix(Sdf.Path(SIGNAL_LOOKS))):
                        out[colour].append(mesh)
        return out

    def _signal_materials(self, lens):
        """The four lens materials (`SIGNAL_LIGHT`), made from the material `lens` wears:
        CARLA's MDL with its inputs, the colour and the on/off switch set."""
        from pxr import UsdShade

        if self.stage.GetPrimAtPath(SIGNAL_LOOKS):
            return {c: UsdShade.Material.Get(self.stage, f"{SIGNAL_LOOKS}/{c}") for c in SIGNAL_LIGHT}
        src = UsdShade.MaterialBindingAPI(lens).ComputeBoundMaterial()[0]
        shader = src.ComputeSurfaceSource("mdl")[0] if src else None
        if not shader:
            return None
        UsdGeom.Scope.Define(self.stage, SIGNAL_LOOKS)
        out = {}
        for colour, rgba in SIGNAL_LIGHT.items():
            mat = UsdShade.Material.Define(self.stage, f"{SIGNAL_LOOKS}/{colour}")
            sh = UsdShade.Shader.Define(self.stage, f"{SIGNAL_LOOKS}/{colour}/Shader")
            sh.SetSourceAsset(Sdf.AssetPath(shader.GetSourceAsset("mdl").resolvedPath), "mdl")
            sub = shader.GetSourceAssetSubIdentifier("mdl")
            if sub:
                sh.SetSourceAssetSubIdentifier(sub, "mdl")
            for i in shader.GetInputs():
                v = i.Get()
                if isinstance(v, Sdf.AssetPath):
                    v = Sdf.AssetPath(v.resolvedPath or v.path)
                if v is not None:
                    sh.CreateInput(i.GetBaseName(), i.GetTypeName()).Set(v)
            sh.CreateInput("LightColor", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*rgba))
            sh.CreateInput("On_Off", Sdf.ValueTypeNames.Float).Set(0.0 if colour == "OFF" else 1.0)
            mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
            out[colour] = mat
        return out

    def _load_signals(self, signals):
        """Find each signal's lamp (`signals.match_lamps`), and show every signal GREEN."""
        self.signal_table = signals
        self.signal_colours = {}
        self.lenses = {}
        self.signal_groups = signal_table.groups(signals, {})
        if not signals:
            return
        lamps = self._lamps()
        by_id, how, unmatched = signal_table.match_lamps(signals, lamps)
        warning = signal_table.zero_lamp_warning(len(signals), len(lamps), self.loaded_usd)
        if warning:
            log.warning("traffic signals: %s", warning)
        self.materials = None
        for od, path in by_id.items():
            self.lenses[od] = self._lenses_of(path)
            if self.materials is None:
                first = next((m for ms in self.lenses[od].values() for m in ms), None)
                if first is not None:
                    self.materials = self._signal_materials(first)
        bulbs = sum(len(ms) for lens in self.lenses.values() for ms in lens.values())
        n_id = sum(1 for h in how.values() if h == "id")
        log.info("traffic signals: %d of %d matched to the world's %d lamp(s) (%d by signal "
                 "id, %d by position; %d lens(es))%s", len(by_id), len(signals), len(lamps),
                 n_id, len(by_id) - n_id, bulbs,
                 f"; no lamp for OpenDRIVE id(s) {', '.join(unmatched)}" if unmatched else "")
        # Every signal GREEN until SSv2 commands it, as the CARLA backend sets every mapped
        # light (`set_mapped_lights_green`): deterministic and permissive; a dark lamp would
        # reach Autoware as UNKNOWN, a stop at every intersection on the route.
        if self.materials is None:
            log.warning("traffic signals: no lens found to make the lamp materials from: the "
                        "lamps show as exported")
        self.set_signals({str(s["opendrive_id"]): "GREEN" for s in signals})

    def set_signals(self, colours):
        """Show `colours` (OpenDRIVE id -> OFF, RED, AMBER or GREEN) on the lamps."""
        from pxr import UsdShade

        materials = getattr(self, "materials", None)
        with Sdf.ChangeBlock():
            for od, colour in colours.items():
                self.signal_colours[od] = colour
                lens = self.lenses.get(od)
                if not lens or not materials:
                    continue
                for bulb, meshes in lens.items():
                    m = materials[bulb if bulb == colour else "OFF"]
                    for mesh in meshes:
                        UsdShade.MaterialBindingAPI.Apply(mesh).Bind(
                            m, UsdShade.Tokens.strongerThanDescendants)
        self.signal_groups = signal_table.groups(self.signal_table, self.signal_colours)

    def get_signals(self, opendrive_ids):
        """The colour each lamp shows now (OpenDRIVE id -> OFF, RED, AMBER or GREEN), read
        from the materials bound on its lenses, not from `signal_colours`: a bulb is lit when
        it wears its own colour's look. Empty `opendrive_ids`: every matched lamp."""
        from pxr import UsdShade

        ids = list(opendrive_ids) or sorted(self.lenses)
        unknown = [od for od in ids if od not in self.lenses]
        if unknown:
            raise ValueError(f"no lamp for OpenDRIVE id(s) {', '.join(unknown)}")
        shown = {}
        for od in ids:
            lit = [bulb for bulb, meshes in self.lenses[od].items() if meshes and all(
                UsdShade.MaterialBindingAPI(m).ComputeBoundMaterial()[0].GetPath()
                == Sdf.Path(f"{SIGNAL_LOOKS}/{bulb}") for m in meshes)]
            shown[od] = lit[0] if len(lit) == 1 else "OFF"
        return shown

    def preload(self, usd, ground_paths=(), renders=PRELOAD_RENDERS):
        """Load `usd` and render it before scensim asks for it: the first render of a large world
        compiles its materials (about 9 minutes for CARLA's Town01), which no request timeout
        should have to cover. scensim's `LoadWorld` of the same path and ground paths then keeps
        it. `ground_paths`: the world file's, as `LoadWorld` sends them (issue 152: preloaded
        with none, the world's ground entered PhysX outside `roadBase`)."""
        t = time.perf_counter()
        self.load(usd, list(ground_paths))
        for _ in range(renders):
            self.world.render()
        if self.ego_config is not None:
            # The lidar's first frames in a large world trace every material once (90 s for
            # CARLA's Town01, past SSv2's own request timeout): a throwaway ego takes them.
            self.spawn(WARM_UP_HANDLE, "preload", "EGO", "", (1.5, 0.0, 0.9), (4.5, 2.1, 1.8),
                       ((0.0, 0.0, 0.5), (1.0, 0.0, 0.0, 0.0)))
            self.despawn(WARM_UP_HANDLE)
        log.info("preloaded %s in %.0f s", usd, time.perf_counter() - t)

    def spawn(self, handle, name, kind, subtype, center, dims, pose, model="", motion="KINEMATIC"):
        with self._egos_keep_motion():
            return self._spawn(handle, name, kind, subtype, center, dims, pose, model, motion)

    def _spawn(self, handle, name, kind, subtype, center, dims, pose, model, motion):
        path = f"{ENTITIES}/e{handle}"
        if kind == "EGO" and self.ego_config is not None:
            path = self._ego_path()
        if path in self.buried:  # a handle used again before its old body's last step
            self.tracked_view = None
            self.stage.RemovePrim(path)
            self.buried.remove(path)
        if kind == "EGO" and self.ego_config is not None:
            from aib.isaac.ego import Ego

            # The scenario's declared box is the ego's chassis collider, as for any entity.
            # On a road detail (066 R3) PhysX's travel is longer, its rigid limit beyond the
            # corner's bump stop.
            params = None
            if self.surface is not None and self.surface.road is not None:
                params = road_layer.vehicle_params(self.ego_rig.vehicle)
            ego = Ego(self.ego_rig, self.ego_ros, self.stage, path, pose, name=name,
                      box_center=center, box_dims=dims, params=params,
                      projector=self.projector, ecu_trace=self.ecu_traces.next(name))
            # The ego is the rig's car (the Tesla Model 3 of aib's spec), the one its physics,
            # vehicle description and sensor kit are of, as the CARLA backend spawns it,
            # whatever body the scenario names.
            own_model = ego_model(self.ego_rig)
            if model and model != own_model and self.vehicle_assets.by_id.get(model):
                log.warning("ego %r: the scenario names %s, the ego's rig is %s: it wears "
                            "%s", name, model, own_model, own_model)
            if self.ego_config is not None and self.ego_config.body:
                # The ego config's own body (an entry.json beside a car kept in another
                # repository, aib's `body:`), as aib's stand-alone runner dresses it.
                from aib.isaac.body import load_entry

                asset = load_entry(self.ego_config.body)
            else:
                asset = self.vehicle_assets.get(own_model)
            if asset is not None:
                # Its wheels go on the PhysX wheels: only a car of the ego's own wheelbase fits.
                wb, own = asset.get("wheel_base") or 0.0, ego.vehicle.p.wheel_base
                if abs(wb - own) <= 0.05:
                    vehicle_assets.add_ego_body(self.stage, path, asset,
                                                collider=self.stage.GetPrimAtPath(f"{path}/body"))
                else:
                    log.warning("ego %r stays a box: %s's wheelbase %.3f m is not the vehicle's "
                                "%.3f m", name, asset["id"], wb, own)
            # The chassis box is the collider, not a body: hidden from rendering whether or
            # not a catalogue body went on, or the roof lidar sees the ego itself (aib 54cace1:
            # 11400 points of it in Autoware's obstacle cloud, a stop for "route-obstacle").
            UsdGeom.Imageable(self.stage.GetPrimAtPath(ego.vehicle.body_path)).MakeInvisible()
            prim = self.stage.GetPrimAtPath(path)
            prim.SetCustomDataByKey("scensim:name", name)
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
            self.reporters.add(handle)
            self.egos[handle] = ego
            self.entities[handle] = (path, None, None)
            self.lidar_boxes[handle] = (path, tuple(center), tuple(dims), CAR_QCODE)
            if self.surface is not None and self.surface.road_rocks is not None:
                # 066 R4: a rock window per ego, its pool made now rather than mid-drive
                self.surface.road_rocks.reserve(len(self.egos))
            if self.surface is not None:  # its tiles and rocks before the warm-up (issue 142)
                self.surface.placed(path, pose)
            self.by_path[path] = handle
            if self.ecu_inputs_dir and handle != WARM_UP_HANDLE:
                from .ecu_inputs_log import EcuInputsLog

                # before the warm-up: its steps are where the ECU's state starts (#366)
                self.ecu_logs[handle] = EcuInputsLog(self.ecu_inputs_dir, ego.vehicle, name)
            t = time.perf_counter()
            def warm_step():
                ego.before_substep(self.dt)  # no command yet: the hold brake
                if self.surface is not None:
                    self.surface.place([ego.vehicle], self.dt)
                self.world.step(render=True)
                ego.after_substep(self.physx, self.dt)

            frames = ego.warm_up(warm_step, **({"frames": PRELOAD_WARM_FRAMES}
                                               if handle == WARM_UP_HANDLE else {}))
            if self.record and self.recorder is None and handle != WARM_UP_HANDLE:
                from .recorder import Recorder

                self.recorder = Recorder(self.record, self.stage, ego, self.ego_rig, name,
                                         self.surface, view=self.record_view,
                                         ecu_inputs=self.record_ecu_inputs)
                # Its cameras' first renders are as slow as the sensors': in the Spawn too
                frames += self.recorder.warm_up(warm_step)
            if handle in self.ecu_logs:
                self.ecu_logs[handle].warmed_up()
                log.info("ego %r: its ECU inputs in %s (scensim #366)", name,
                         self.ecu_logs[handle].path)
            log.info("spawned ego %r as PhysX vehicle %s (box %s at %s); sensors warm after %d "
                     "render(s), %.1f s", name, path, dims, center, frames, time.perf_counter() - t)
            return ego_body(self.ego_rig)
        root = UsdGeom.Xform.Define(self.stage, path)
        root.GetPrim().SetCustomDataByKey("scensim:name", name)
        translate = root.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble)
        orient = root.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
        translate.Set(Gf.Vec3d(*pose[0]))
        orient.Set(_quat(pose[1]))
        body = UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
        tracked = motion == "TRACKED" and kind != "EGO"
        body.CreateKinematicEnabledAttr(not tracked)
        cube = UsdGeom.Cube.Define(self.stage, f"{path}/body")
        cube.CreateSizeAttr(1.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(*COLOURS.get(kind, COLOURS["MISC_OBJECT"]))])
        UsdGeom.XformCommonAPI(cube.GetPrim()).SetTranslate(Gf.Vec3d(*center))
        UsdGeom.XformCommonAPI(cube.GetPrim()).SetScale(Gf.Vec3f(*dims))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        asset = prop = None
        if kind in ("VEHICLE", "EGO"):
            # No model named: the car (or two-wheeler, by subtype) closest to the declared
            # box, as the CARLA backend picks.
            asset = (self.vehicle_assets.get(model) if model
                     else self.vehicle_assets.nearest(dims, subtype))
        elif kind == "MISC_OBJECT" and model:
            # A MiscObject wears its model3d: a vehicle's body (incident 2's parked cars) or a
            # CARLA prop (044 D).
            asset = self.vehicle_assets.by_id.get(model)
            if asset is None:
                prop = self.vehicle_assets.prop(model)
        walker = None
        if kind == "PEDESTRIAN":
            walker = walker_gait.pick(self.vehicle_assets.walkers, model, name)
        if walker is not None:
            cycles = self._walker_cycles(walker)
            anim = vehicle_assets.add_walker_body(
                self.stage, path, walker, cycles["joints"], cycles["scales"], center, dims,
                collider=cube.GetPrim())
            if anim is not None:
                self.walking[handle] = {
                    "cycles": cycles, "anim": anim, "previous": tuple(pose[0]),
                    "gait": walker_gait.Gait(cycles["walk"].length, cycles["idle"].length)}
                self._pose_walker(handle, 0.0)
        elif asset is not None:
            model = vehicle_assets.add_npc_body(self.stage, path, asset, center,
                                                collider=cube.GetPrim())
            if kind == "VEHICLE":
                # The tilt `_sink_npcs` gives it on soil: authored now, so a frame on the soil
                # sets values and never adds an op (a structural edit mid-run).
                UsdGeom.Xformable(model).AddRotateXYZOp().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        elif prop is not None:
            vehicle_assets.add_prop_body(self.stage, path, prop, center, dims,
                                         collider=cube.GetPrim())
        mass = None
        if tracked:
            self._skids(path, cube.GetPrim(), center, dims)
            mass = body_motion.body_mass(
                kind, subtype, self.vehicle_assets.physics(asset["id"]) if asset else None)
            m = UsdPhysics.MassAPI.Apply(root.GetPrim())
            m.CreateMassAttr(mass)
            m.CreateCenterOfMassAttr(Gf.Vec3f(*center))
            from pxr import UsdShade

            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(
                UsdShade.Material(self._tracked_material()), UsdShade.Tokens.weakerThanDescendants,
                "physics")
            self.tracked[handle] = tuple(center)
            self.fresh.add(handle)
        if kind == "VEHICLE":
            physics = self.vehicle_assets.physics(asset["id"]) if asset else None
            self.rolling[handle] = (path, kinematic_wheels(dims, center, physics),
                                    mass or body_motion.body_mass(kind, subtype, physics))
        if kind == "EGO" or tracked:
            PhysxSchema.PhysxContactReportAPI.Apply(root.GetPrim()).CreateThresholdAttr(0.0)
            self.reporters.add(handle)
        self.entities[handle] = (path, translate, orient)
        self.by_path[path] = handle
        self.lidar_boxes[handle] = (path, tuple(center), tuple(dims), self._body_qcode(path, kind))
        body = asset or prop or walker
        if body is not None and body["id"] not in self.rendered_bodies:
            # Its materials compile on this render, under the bridge's load timeout, so the
            # next Step stays within its request timeout. A render, no physics step.
            t = time.perf_counter()
            self.world.render()
            self.rendered_bodies.add(body["id"])
            log.info("first %s in this world server: rendered in %.1f s", body["id"],
                     time.perf_counter() - t)
        log.info("spawned %s %r as %s (box %s at %s%s%s)", kind, name, path, dims, center,
                 f", body {body['id']}" if body is not None else "",
                 f", tracked, {mass:.0f} kg" if tracked else "")

    def _walker_cycles(self, walker):
        """A walker's cycles (`walkers.Cycle`) and skeleton arrays, loaded once."""
        cycles = self.walker_cycles.get(walker["id"])
        if cycles is None:
            import numpy as np

            walk = np.load(walker["cycles"]["walk"]["npz"])
            cycles = {"walk": walker_gait.Cycle(walk["rotations"], walk["translations"],
                                                walk["fps"]),
                      "idle": walker_gait.Cycle.load(walker["cycles"]["idle"]["npz"]),
                      "joints": list(walk["joints"]), "scales": walk["scales"]}
            self.walker_cycles[walker["id"]] = cycles
        return cycles

    def _pose_walker(self, handle, speed, dt=0.0):
        """Advance a walker's gait by `dt` at `speed` and write its skeleton's pose."""
        from pxr import Vt

        w = self.walking[handle]
        cycle, phase = w["gait"].advance(speed, dt)
        rotations, translations = w["cycles"][cycle].sample(phase)
        w["anim"].GetRotationsAttr().Set(Vt.QuatfArray.FromNumpy(rotations))
        w["anim"].GetTranslationsAttr().Set(Vt.Vec3fArray.FromNumpy(translations))

    def _skids(self, path, cube, center, dims):
        """A tracked body's box raised on two capsules (`motion.skids`), all with the tracked
        material; the capsules are colliders only, never rendered."""
        box_center, box_dims, caps = body_motion.skids(center, dims)
        UsdGeom.XformCommonAPI(cube).SetTranslate(Gf.Vec3d(*box_center))
        UsdGeom.XformCommonAPI(cube).SetScale(Gf.Vec3f(*box_dims))
        from pxr import UsdShade

        material = UsdShade.Material(self._tracked_material())
        for i, (c, half, r) in enumerate(caps):
            cap = UsdGeom.Capsule.Define(self.stage, f"{path}/skid{i}")
            cap.CreateAxisAttr(UsdGeom.Tokens.x)
            cap.CreateRadiusAttr(r)
            cap.CreateHeightAttr(2 * half)
            UsdGeom.XformCommonAPI(cap.GetPrim()).SetTranslate(Gf.Vec3d(*c))
            UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
            UsdGeom.Imageable(cap.GetPrim()).MakeInvisible()
            UsdShade.MaterialBindingAPI.Apply(cap.GetPrim()).Bind(
                material, UsdShade.Tokens.weakerThanDescendants, "physics")

    def _tracked_material(self):
        prim = self.stage.GetPrimAtPath(TRACKED_MATERIAL)
        if prim:
            return prim
        from pxr import UsdShade

        mat = UsdShade.Material.Define(self.stage, TRACKED_MATERIAL)
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(TRACKED_FRICTION)
        api.CreateDynamicFrictionAttr(TRACKED_FRICTION)
        api.CreateRestitutionAttr(0.0)
        # The lower of the two surfaces' friction, whatever the road's.
        PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr("min")
        return mat.GetPrim()

    # --- Tracked bodies (roadmap 044) ------------------------------------------------------

    def _view(self):
        """`(handles, view)` over every tracked body, rebuilt when the set changed; None while
        PhysX does not have them all yet (a body spawned since the last step)."""
        if not set(self.tracked) - self.fresh:
            return None
        if self.sim_view is None or not self.sim_view.is_valid:
            self._sim_view()
        if self.tracked_view is None:
            self.sim.flush_changes()
            handles = sorted(set(self.tracked) - self.fresh)
            view = self.sim_view.create_rigid_body_view(
                [self.entities[h][0] for h in handles])
            if view is None or getattr(view, "_backend", True) is None \
                    or view.count != len(handles):
                log.warning("PhysX has not got every tracked body yet: no velocities this step")
                return None
            self.tracked_view = (handles, view)
        return self.tracked_view

    def _warm_tracking(self):
        """The tensor API's first rigid body view, on a throwaway tracked body: the first view
        of the server's life zeroed the velocity of the body it was made for, so the first
        tracked NPC of a session started at rest (044 step 2)."""
        self._sim_view()
        self.spawn(WARM_UP_HANDLE, "warm-up", "VEHICLE", "", (0.0, 0.0, 0.5), (1.0, 1.0, 1.0),
                   ((0.0, 0.0, -1000.0), (1.0, 0.0, 0.0, 0.0)), motion="TRACKED")
        self.world.step(render=False)
        self.fresh.clear()
        self._view()
        self.despawn(WARM_UP_HANDLE)

    def _sim_view(self):
        import omni.physics.tensors as tensors

        self.sim_view = tensors.create_simulation_view(
            "numpy", stage_id=omni.usd.get_context().get_stage_id())
        self.sim_view.set_subspace_roots("/")
        self.tracked_view = None

    def _drive_tracked(self, drives):
        """Teleports and velocities of the tracked bodies, before the substeps."""
        for h in self.fresh:
            d = drives.get(h)
            if d is not None:
                self._drive_fresh(h, d)
        view = self._view()
        if view is None:
            return
        import numpy as np

        handles, rb = view
        tf = rb.get_transforms()  # x, y, z, qx, qy, qz, qw
        vel = rb.get_velocities()  # vx, vy, vz (centre of mass), wx, wy, wz
        # where PhysX has the tracked vehicles now: their drives carry a velocity, not a pose
        self.tracked_pose = {h: (float(tf[i, 0]), float(tf[i, 1]), body_motion.yaw_of(
            (float(tf[i, 6]), float(tf[i, 3]), float(tf[i, 4]), float(tf[i, 5]))))
            for i, h in enumerate(handles) if h in self.rolling}
        moved, sped = [], []
        for i, h in enumerate(handles):
            d = drives.get(h)
            if d is None:
                continue
            q = (float(tf[i, 6]), float(tf[i, 3]), float(tf[i, 4]), float(tf[i, 5]))
            if d.teleport and d.pose is not None:
                (x, y, z), q = d.pose[0], body_motion.normalized(d.pose[1])
                tf[i] = (x, y, z, q[1], q[2], q[3], q[0])
                moved.append(i)
            if d.twist is not None:
                v, w = d.twist
                vel[i, 0:3] = body_motion.com_velocity(v, w, q, self.tracked[h])
                vel[i, 3:6] = w
                sped.append(i)
        if moved:
            rb.set_transforms(tf, np.array(moved, dtype=np.int32))
        if sped:
            rb.set_velocities(vel, np.array(sped, dtype=np.int32))

    def _drive_fresh(self, handle, d):
        """A drive for a body PhysX has not created yet: its USD pose and initial velocity."""
        path, translate, orient = self.entities[handle]
        prim = self.stage.GetPrimAtPath(path)
        if d.teleport and d.pose is not None:
            translate.Set(Gf.Vec3d(*d.pose[0]))
            orient.Set(_quat(d.pose[1]))
        if d.twist is not None:
            q = orient.Get()
            q = (q.GetReal(), *q.GetImaginary())
            v, w = d.twist
            body = UsdPhysics.RigidBodyAPI(prim)
            body.GetVelocityAttr().Set(Gf.Vec3f(*body_motion.com_velocity(v, w, q,
                                                                          self.tracked[handle])))
            # UsdPhysics' angular velocity is in degrees per second.
            body.GetAngularVelocityAttr().Set(Gf.Vec3f(*(math.degrees(c) for c in w)))

    def _to_kinematic(self, handle, path=None):
        """scensim's fallback: the tracked body is kinematic from now on (`path` given: it is
        being despawned)."""
        quiet = path is not None
        path = path or self.entities[handle][0]
        UsdPhysics.RigidBodyAPI(self.stage.GetPrimAtPath(path)).GetKinematicEnabledAttr().Set(True)
        del self.tracked[handle]
        self.fresh.discard(handle)
        self.tracked_view = None
        if not quiet:
            log.info("%s: tracked body handed to kinematic (scensim's fallback)", path)

    def _ego_path(self):
        """The lowest ego slot no ego holds: the same prim paths for every scenario's ego.
        An RTX lidar at a path it has not been at before costs ~105 MB that its removal
        never gives back (docs/issues/003); one made again at a path it has been at, nothing."""
        held = {ego.path for ego in self.egos.values()}
        n = 0
        while f"{ENTITIES}/ego{n}" in held:
            n += 1
        return f"{ENTITIES}/ego{n}"

    def _body_qcode(self, path, kind):
        """The SimReady Q-code a body's asset labels it with (the CARLA exports label every
        vehicle, walker and prop), else its kind's."""
        prim = self.stage.GetPrimAtPath(path)
        for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            a = p.GetAttribute(QCODE_ATTR)
            if a and a.HasValue() and a.Get():
                return str(a.Get()[0])
        return KIND_QCODE.get(kind)

    def _lidar_boxes(self):
        """Each spawned body's world frame (a USD row-vector matrix), box and Q-code, for an
        ego's lidar to class the points of bodies its StableIdMap does not know (084)."""
        cache = UsdGeom.XformCache()
        out = []
        for path, centre, dims, qcode in list(self.lidar_boxes.values()):
            prim = self.stage.GetPrimAtPath(path)
            if not prim:
                continue
            m = cache.GetLocalToWorldTransform(prim)
            out.append(([[m[r][c] for c in range(4)] for r in range(4)], centre, dims, qcode))
        return out

    def despawn(self, handle):
        self.lidar_boxes.pop(handle, None)
        path, translate, _ = self.entities.pop(handle)
        self.by_path.pop(path, None)
        ego = self.egos.pop(handle, None)
        if ego is not None:
            if self.recorder is not None and self.recorder.ego is ego:
                self.recorder.close()
                self.recorder = None
            ecu_log = self.ecu_logs.pop(handle, None)
            if ecu_log is not None:
                ecu_log.close()
            ego.close()
            if self.surface is not None:
                self.surface.forget(ego.path)
        self.reporters.discard(handle)
        self.walking.pop(handle, None)
        self.tracked_pose.pop(handle, None)
        if self.rolling.pop(handle, None) is not None and self.surface is not None:
            self.surface.forget(path)
        self.sunk.pop(handle, None)
        if ego is None:
            # An entity deleted where it stands stays in the RTX lidar's scene at its last
            # pose (cameras and PhysX queries do not see it): Autoware saw every despawned
            # NPC and prop as an obstacle for the rest of the world server's life (044 step
            # 7). So it goes under the world (kinematic, if it was tracked) for one step, and
            # is deleted after it (`_bury`). Each buried entity at its own point, with its
            # colliders off: a reload buries every entity in one step, and a walker and two
            # barriers buried at one point hung PhysX's next step (issue 040, "Resolving
            # contacts between two kinematic objects is invalid").
            prim = self.stage.GetPrimAtPath(path)
            self._colliders_off(prim)
            if handle in self.tracked:
                self._to_kinematic(handle, path)
            translate.Set(Gf.Vec3d(*body_motion.bury_point(len(self.buried))))
            UsdGeom.Imageable(prim).MakeInvisible()
            self.buried.append(path)
            return
        self.fresh.discard(handle)
        self.stage.RemovePrim(path)

    def _sink_npcs(self):
        """An NPC vehicle on the soil stands as deep as its wheels sink (its own and the
        ruts it rides in): its visible body (`model`, which the cameras and lidars see) drops
        and tilts to the four wheels' sinkage. Its box stays on the zone's flat ground, so
        PhysX contacts are as before; the body moves by at most a rut's depth (052 step 4)."""
        for handle in sorted(self.rolling):
            path, (offsets, _, _), _ = self.rolling[handle]
            sink = self.surface.kinematic_sinkage(path)
            if sink is None and handle not in self.sunk:
                continue
            model = self.stage.GetPrimAtPath(f"{path}/model")
            if not model.IsValid():
                continue
            ops = UsdGeom.Xformable(model).GetOrderedXformOps()
            if len(ops) < 2:
                continue  # no tilt op: not a catalogue car's body (`_spawn`)
            x, y, _ = ops[0].Get()
            if sink is None:
                ops[0].Set(Gf.Vec3d(x, y, 0.0))
                ops[1].Set(Gf.Vec3f(0.0, 0.0, 0.0))
                log.info("%s off the soil: its body was down %.3f m at most", path,
                         self.sunk.pop(handle))
                continue
            dz, pitch, roll = sink_pose(offsets, sink, (x, y))
            ops[0].Set(Gf.Vec3d(x, y, dz))
            ops[1].Set(Gf.Vec3f(roll, pitch, 0.0))
            self.sunk[handle] = max(self.sunk.get(handle, 0.0), -dz)

    @staticmethod
    def _colliders_off(prim):
        """Every collider at or under `prim` stops colliding (issue 040): a body on its way
        out of the world takes part in no contact pair, kinematic or not."""
        for p in Usd.PrimRange(prim):
            if p.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)

    def _bury(self):
        """Delete the entities `despawn` moved under the world, now that a step has moved
        them there."""
        if self.buried:
            self.tracked_view = None
            with self._egos_keep_motion():
                for path in self.buried:
                    self.stage.RemovePrim(path)
            self.buried = []

    @contextlib.contextmanager
    def _egos_keep_motion(self):
        """A structural edit of the stage keeps the egos moving. A prim with a USD reference
        composed in (a catalogue body, any `.usda`) makes PhysX rest every PhysX vehicle
        when the change reaches it: the chassis stops dead, its wheels keep spinning. Every
        mid-run spawn stopped the ego, 8.3 -> 0.2 m/s in one frame (044, open item 1). So the
        edit goes to PhysX here and each ego's chassis velocity is put back."""
        paths = [ego.path for ego in self.egos.values()]
        before = self._ego_velocities(paths) if paths else None
        yield
        if before is None:
            return
        import numpy as np

        # A step of a microsecond hands PhysX the edit (and rests the vehicles): what the
        # next step's simulate would do, so the velocities can go back before it.
        # `flush_changes()` would too, but after a walker's spawn the next step then crashed
        # Kit ("terminate called without an active exception").
        self.physx.update_simulation(FLUSH_STEP, self.world.current_time)
        view = self._ego_view(paths)
        if view is None:
            log.warning("egos' velocities not restored after a stage edit: no view of %s",
                        paths)
            return
        view.set_velocities(before, np.arange(len(paths), dtype=np.int32))

    def _ego_view(self, paths):
        """A rigid body view over the egos' chassis, or None if PhysX has not got them all."""
        if self.sim_view is None or not self.sim_view.is_valid:
            self._sim_view()
        view = self.sim_view.create_rigid_body_view(paths)
        if view is None or getattr(view, "_backend", True) is None or view.count != len(paths):
            return None
        return view

    def _ego_velocities(self, paths):
        view = self._ego_view(paths)
        return None if view is None else view.get_velocities().copy()

    def step(self, drives, substeps, dt, render, sim_time=0.0):
        """`drives`: `{handle: server.Drive}`. `sim_time`: the server's clock at the start of
        the step (the egos' stamps)."""
        if abs(dt - self.dt) > 1e-12:
            self.world.set_simulation_dt(physics_dt=dt, rendering_dt=dt)
            self.dt = dt
        for handle, d in drives.items():
            if d.kinematic and handle in self.tracked:
                self._to_kinematic(handle)
        with Sdf.ChangeBlock():
            for handle, d in drives.items():
                if handle in self.egos or handle in self.tracked or d.pose is None:
                    continue
                (position, quat) = d.pose
                _, translate, orient = self.entities[handle]
                translate.Set(Gf.Vec3d(*position))
                orient.Set(_quat(quat))
            # Walkers play their cycles at the speed SSv2 moved them (044 C).
            for handle, w in self.walking.items():
                d = drives.get(handle)
                if d is None or d.pose is None:
                    speed = 0.0
                else:
                    speed = walker_gait.horizontal_speed(w["previous"], d.pose[0], substeps * dt)
                    w["previous"] = tuple(d.pose[0])
                self._pose_walker(handle, speed, substeps * dt)
        self._drive_tracked(drives)
        if self.surface is not None:
            # NPC vehicles roll on the soil over this frame's substeps (047 S4)
            for handle in sorted(self.rolling):
                path, wheels, mass = self.rolling[handle]
                d = drives.get(handle)
                if handle in self.tracked and handle in self.tracked_pose:
                    x, y, yaw = self.tracked_pose[handle]  # a frame behind: what PhysX did
                elif handle not in self.tracked and d is not None and d.pose is not None:
                    (x, y, _), q = d.pose
                    yaw = body_motion.yaw_of(q)
                else:
                    continue
                self.surface.set_kinematic(path, x, y, yaw, wheels, mass)
        for handle, d in drives.items():
            if handle in self.egos and d.pose is not None:
                self.egos[handle].teleport(d.pose, self.physx)
                if self.surface is not None:  # its tiles and rocks before the step (issue 142)
                    self.surface.placed(self.egos[handle].path, d.pose)
        if self.sky.time is not None and self.sky.time.get("animation") \
                and sim_time - self.sky_moved_at >= 1.0:
            self.sky_moved_at = sim_time  # an animated time of day: the sun moves each second
            self._apply_sky(sim_time)
        egos = [self.egos[h] for h in sorted(self.egos)]  # a fixed order on the soil (047 S4)
        t0 = time.perf_counter()
        for ego in egos:
            ego.take_commands()
        t1 = time.perf_counter()
        render = render or any(e.renders for e in egos)
        touching = {}  # (handle, other, other path) -> impulse
        wheel_rocks = contact_rows.WheelRocks()  # a wheel on a rock, this step's (issue 203)
        samples = []  # /scensim/wheels: (sim time, ego name, wheel rows), at most 20 Hz
        sample = self.wheels_topic and self.ego_ros is not None and bool(egos)
        split = dict.fromkeys(("ego", "road", "physics", "render", "contacts"), 0.0)
        for s in range(substeps):
            ta = time.perf_counter()
            for ego in egos:
                ego.before_substep(dt)
            tb = time.perf_counter()
            if self.surface is not None:
                self.surface.place([ego.vehicle for ego in egos], dt)
            tc = time.perf_counter()
            rendering = render and s == substeps - 1
            self.world.step(render=rendering)
            td = time.perf_counter()
            if self.surface is not None:
                self.surface.begin_step()
            for handle, ego in zip(sorted(self.egos), egos):
                ego.after_substep(self.physx, dt)
                if self.surface is not None:
                    self.surface.update(ego.vehicle, ego.state.velocity[0], dt)
                if ego.vehicle.contacts:  # the suspension query's ground, per wheel
                    wheel_rocks.substep(handle, sim_time + (s + 1) * dt, dt,
                                        ego.vehicle.contacts)
            if self.surface is not None and self.surface.kinematic:
                self.surface.roll_kinematic((s + 1) / substeps, dt, substeps * dt)
            te = time.perf_counter()
            self._collect_contacts(touching, dt)
            tf = time.perf_counter()
            # the step's split (086 C6b's diagnostic): the render substep's world.step is
            # physics and render together; the physics substeps' mean is its physics share
            split["ego"] += tb - ta
            split["road"] += tc - tb + te - td
            split["render" if rendering else "physics"] += td - tc
            split["contacts"] += tf - te
            if sample and self.wheels_every.due(sim_time + (s + 1) * dt):
                samples += [(sim_time + (s + 1) * dt, ego.name,
                             wheel_topic.wheel_rows(ego.vehicle, self.surface)) for ego in egos]
        tg = time.perf_counter()
        if self.surface is not None:
            self.surface.flush()  # the soil's new ruts, for the next frame
            self._sink_npcs()
        split["flush"] = time.perf_counter() - tg
        if self.fresh:  # simulated once: PhysX has them now
            self.fresh.clear()
            self.tracked_view = None
        self._bury()
        states = []
        tracked = self._tracked_states()
        for handle, (path, _, _) in self.entities.items():
            ego = self.egos.get(handle)
            if ego is not None:
                # aib's velocities are base_link's, from its last substep: into the world.
                q = ego.state.quat
                twist = (body_motion.rotate(q, ego.state.velocity),
                         body_motion.rotate(q, ego.state.angular_velocity))
                # and the command it ran this frame (092 K2.4: the truth's `command`)
                states.append((handle, (ego.state.position, q), twist, ego.taken_command()))
                continue
            if handle in tracked:
                states.append((handle, *tracked[handle]))
                continue
            t = self.physx.get_rigidbody_transformation(path)
            p, r = t["position"], t["rotation"]  # rotation: x, y, z, w
            states.append((handle, ((p[0], p[1], p[2]), (r[3], r[0], r[1], r[2])), None))
        t2 = time.perf_counter()
        for ecu_log in self.ecu_logs.values():  # this frame's ECU steps (#366)
            ecu_log.frame(sim_time + substeps * dt)
        if self.recorder is not None and render:
            self.recorder.capture(sim_time + substeps * dt, self.surface, self.ego_ros)
            self.recorder.place_course(substeps * dt)  # for the next frame's render
        if self.follow and egos:
            self._follow(egos[0])
        end = sim_time + substeps * dt
        if self.ego_ros is not None:
            stamp = self.ego_ros.publish_clock(end)
            for ego in egos:
                ego.publish(end, stamp)
            if self.signal_table and egos:
                # Every frame, as acb publishes CARLA's lights (044 B).
                self.ego_ros.publish_signals(self.signal_groups, stamp)
            if samples:
                if self.wheels_pub is None:
                    self.wheels_pub = wheel_topic.Publisher(self.ego_ros.node)
                for t, name, rows in samples:
                    self.wheels_pub.publish(name, rows, self.ego_ros.stamp(t))
        t3 = time.perf_counter()
        if t3 - t0 > SLOW_STEP_S:
            log.warning("slow step at sim time %.2f: %.0f ms (commands %.0f, physics and render "
                        "%.0f, publishing %.0f; of which %s)", end, 1e3 * (t3 - t0),
                        1e3 * (t1 - t0), 1e3 * (t2 - t1), 1e3 * (t3 - t2),
                        ", ".join(f"{k} {1e3 * v:.0f}" for k, v in split.items()))
        self.steps_split = getattr(self, "steps_split", 0) + 1
        if STEP_SPLIT_EVERY and self.steps_split % STEP_SPLIT_EVERY == 0:
            products = sum(1 for p in self.stage.Traverse() if p.GetTypeName() == "RenderProduct")
            road = getattr(self.surface, "road", None) if self.surface is not None else None
            det = road.detail if road is not None else None
            log.info("step split at sim time %.2f: %.1f ms (commands %.1f, physics and render "
                     "%.1f, publishing %.1f; of which %s); render products %d; road tiles: "
                     "look fallbacks %s, waits over 1 ms %s", end,
                     1e3 * (t3 - t0), 1e3 * (t1 - t0), 1e3 * (t2 - t1), 1e3 * (t3 - t2),
                     ", ".join(f"{k} {1e3 * v:.1f}" for k, v in split.items()), products,
                     det.look_fallbacks if det is not None else "-",
                     sum(1 for ms in det.stall_ms if ms > 1.0) if det is not None else "-")
        contacts = [(h, o, path, impulse) for (h, o, path), impulse in touching.items()]
        contacts += contact_rows.as_contacts(wheel_rocks.close())
        return states, contacts

    def _tracked_states(self):
        """`{handle: (pose, twist at the origin)}` of the tracked bodies, from PhysX."""
        view = self._view()
        if view is None:
            return {}
        handles, rb = view
        tf = rb.get_transforms()
        vel = rb.get_velocities()
        out = {}
        for i, h in enumerate(handles):
            q = (float(tf[i, 6]), float(tf[i, 3]), float(tf[i, 4]), float(tf[i, 5]))
            w = (float(vel[i, 3]), float(vel[i, 4]), float(vel[i, 5]))
            v = body_motion.origin_velocity((float(vel[i, 0]), float(vel[i, 1]), float(vel[i, 2])),
                                       w, q, self.tracked[h])
            out[h] = (((float(tf[i, 0]), float(tf[i, 1]), float(tf[i, 2])), q), (v, w))
        return out

    def _follow(self, ego):
        """Put the viewport's camera behind and above the ego, looking at it."""
        if not hasattr(self, "_chase"):
            from omni.kit.viewport.utility import get_active_viewport

            cam = UsdGeom.Camera.Define(self.stage, CHASE_CAMERA)
            cam.CreateFocalLengthAttr(18.0)
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.5, 2000.0))
            self._chase = (UsdGeom.XformCommonAPI(cam.GetPrim()), None)
            get_active_viewport().camera_path = CHASE_CAMERA
        api, smooth = self._chase
        (x, y, z), (w, qx, qy, qz) = ego.state.position, ego.state.quat
        yaw = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        if smooth is not None:  # a little lag, so the picture does not shake with the body
            d = math.atan2(math.sin(yaw - smooth), math.cos(yaw - smooth))
            yaw = smooth + 0.15 * d
        self._chase = (api, yaw)
        back, up = 14.0, 6.5
        eye = (x - back * math.cos(yaw), y - back * math.sin(yaw), z + up)
        api.SetTranslate(Gf.Vec3d(*eye))
        # A USD camera looks down -z with +y up: rotate it to look along yaw, pitched down.
        pitch = math.degrees(math.atan2(up - 1.0, back))
        api.SetRotate(Gf.Vec3f(90.0 - pitch, 0.0, math.degrees(yaw) - 90.0),
                      UsdGeom.XformCommonAPI.RotationOrderXYZ)

    def close(self):
        for handle in list(self.egos):
            self.despawn(handle)
        if self.ego_ros is not None:
            self.ego_ros.close()
        self.world.stop()

    # --- Contacts --------------------------------------------------------------------------

    def _is_ground(self, path):
        g = self.ground_cache.get(path)
        if g is None:
            g = contact_rows.is_under(path, self.ground)
            self.ground_cache[path] = g
        return g

    def _soil_pair(self, header, mine, theirs, data):
        """Issue 192: the first contact of a load between a reporter and the soil zones' ground
        (dropped as ground), logged once with its colliders and smallest separation: which pair
        gave the 0.0 contacts before the fix."""
        if self.soil_pair_logged or not contact_rows.is_under(theirs, [contact_rows.SOIL_ROOT]):
            return
        self.soil_pair_logged = True
        c0 = str(PhysicsSchemaTools.intToSdfPath(header.collider0))
        c1 = str(PhysicsSchemaTools.intToSdfPath(header.collider1))
        try:
            sep = contact_rows.separation(header, data)
        except AttributeError:  # a build whose contact data has no separation
            sep = None
        log.info("issue 192: %s touches the soil zones' ground %s (dropped as ground): colliders "
                 "%s and %s, %d point(s), smallest separation %s", mine, theirs, c0, c1,
                 header.num_contact_data, "n/a" if sep is None else f"{sep:.4f} m")

    def _collect_contacts(self, touching, dt):
        headers, data = self.sim.get_contact_report()
        rocks = self.surface.road_rocks if self.surface is not None else None
        if rocks is not None:  # issue 123's self-check, on the same report
            rocks.check_base(headers, dt)
        for handle, other, theirs, impulse in contact_rows.rows(
                headers, data, lambda a: str(PhysicsSchemaTools.intToSdfPath(a)), self.by_path,
                self.reporters, self._is_ground,
                on_ground=lambda h, mine, theirs: self._soil_pair(h, mine, theirs, data)):
            key = (handle, other, theirs)
            touching[key] = touching.get(key, 0.0) + impulse
