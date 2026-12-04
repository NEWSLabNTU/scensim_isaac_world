"""The run's world seed on Isaac (scensim #29). `LoadWorld` carries the sample record's world seed
(`seed`, when `has_seed`) for whatever a world draws at random per run. This server draws nothing
at random per run: its rocks and its road detail take fixed seeds, part of the world's
definition, so a run repeats without one. It reports that (`seed_source` "none"); the day it adds
per-run randomness, it takes `request.seed` here and reports "run"."""


def report(request):
    """What `IsaacWorld.load` returns for `LoadWorldReply` (scensim_world_server's World.load)."""
    return {"seed": 0, "seed_source": "none"}
