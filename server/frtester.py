"""Per-process French tester settings. Nothing here writes game or launcher preferences."""
import json
import os
from pathlib import Path
import re
from srvrestart import GEN_GROUND_ENV, GROUND_ENV

PROFILE = "BNGE_FRANCE_PROFILE"
UPSTREAM = "d23d73bdd88000233db866382c1bde7c55e2e3c4"
FRANCE_BASE = "22c742b82bb25d6c20ffae3e32f2e1f51a683ea8"
REVISION = "france_revision.txt"
CHANGES = "BNGE_FRANCE_OVERRIDES"
PRESET = {
    "groundGrid": "1", "groundSource": "generated", "serverCores": "auto",
    "serverCoreClass": "auto", "serverPriority": "low", "serverBorrowCores": True,
    "maxRamGb": "auto", "models3dmr": True,
    "naturalCliffs": True, "cliffRoadCuts": True, "cliffDetail": "high", "cliffTextures": "bundled",
    "roadSigns": True, "expEuScenery": True, "expVegOverhaul": True, "expCliffWalls": True,
    "expDropRails": False, "expRoadRevamp": True, "expSurfaceOverlay": False, "expNewSidewalks": False,
    "expStaleRevisit": False, "expGradeGuard": False, "expRoadFollow": False, "expTunnelLids": False,
    "expTerrainBumps": False, "expRoadBumps": False, "expEntranceFlares": False, "expRoughDirt": False,
    "expWearStrips": False, "expSubseaTunnels": False, "expAiTunnels": False, "expPriorityStops": False,
}
# The preview substitutes its own bridge and marking surfaces. Activate the whole bundle before importing any generator.
_REQUIRED = {
    "BNE_FR_ROADS": "on", "BNE_EU_ROAD_DETAILS": "on", "BNE_FR_HOUSES": "on", "BNE_FR_HOUSES_INFER": "on",
    "BNE_TOWNSIGNS": "off", GEN_GROUND_ENV: "on", GROUND_ENV: "1",
    "BNE_CLIFFS": "on", "BNE_STALE_REVISIT": "off",
}
_QUIET = ("BNE_CLIFFS_DEBUG", "BNE_ROADSHAPE_DEBUG", "BNE_ROADSURF_V3_DEBUG", "BNE_FR_ENTRY_DEBUG",
          "BNGE_JOBTRACE", "BNGE_SAMPLE")


def active(env):
    return env.get(PROFILE) in ("quality", "preview", "classic")


class _Snapshot(dict):
    """Remember only changed key names through the supervisor's second pass, outside the JSON snapshot."""


def restore_launcher(env):
    """The selected batch wrapper wins over older settings in the server-only developer environment."""
    env[PROFILE] = os.environ[PROFILE]
    if active(env):
        for name in ("BNE_FR_COVER", "BNE_VEG_OVERHAUL", "BNE_FR_MAPPED_TREES"):
            if os.environ.get(name):
                env[name] = os.environ[name]


def overlay(saved, env):
    """Create a new settings snapshot. Retain comparison launchers and independent preferences."""
    if not active(env):
        return saved
    from experimental import DEFAULT_ON_SINCE, FEATURES, file_version, value
    # The saved page can contain half of an incompatible road experiment.
    values = dict(PRESET)
    values["expRoadRevamp"] = env[PROFILE] != "classic"
    values["expVegOverhaul"] = env.get("BNE_VEG_OVERHAUL", "on").lower() in ("on", "yes", "true", "1")
    changed = {k for k, v in values.items() if k in saved and saved[k] != v}
    for sid, switches, _ in FEATURES:
        if sid in values and sid != "expVegOverhaul":
            for k, v in switches.items():
                if k in env and (not values[sid] or env[k] != v):
                    changed.add(k)
                if values[sid]:
                    env[k] = v
                else:
                    env.pop(k, None)
    for k, v in _REQUIRED.items():
        if k in env and env[k] != v:
            changed.add(k)
        env[k] = v
    for k in _QUIET:
        if k in env:
            changed.add(k)
            env.pop(k)
    # 3DMR defaults to enabled. Remove a stale disable instead of introducing a new global switch.
    if "BNE_3DMR" in env and env.pop("BNE_3DMR") == "off":
        changed.add("BNE_3DMR")
    env.setdefault("BNE_FR_MAPPED_TREES", "on")
    env.setdefault("BNE_VEG_OVERHAUL", "on")
    env.setdefault("BNE_FR_COVER", "dense")
    # Only setting names go to the log, never arbitrary environment values or credentials.
    if isinstance(saved, _Snapshot):
        changed.update(saved.overrides)
    env[CHANGES] = ",".join(sorted(changed))
    settings = _Snapshot(saved, **values)
    settings.overrides = changed
    # A pre-v5 file implicitly enables global drop rails, even when its value is false.
    # Migrate only the in-memory snapshot, carrying forward the other legacy defaults.
    if file_version(saved) < 5:
        for sid in DEFAULT_ON_SINCE:
            if sid not in values:
                settings[sid] = value(saved, sid)
        settings["version"] = 5
    return settings


def revision():
    """The CI stamp in a player ZIP or the exact revision of a source checkout."""
    folder = Path(__file__).resolve().parent
    try:
        value = (folder / REVISION).read_text(encoding="ascii").strip()
        if re.fullmatch("[0-9a-f]{40}", value):
            return value
    except (OSError, UnicodeError):
        pass
    if (folder.parent / ".git").exists():
        import subprocess
        try:
            value = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=folder.parent,
                                            stderr=subprocess.DEVNULL, timeout=3, text=True).strip()
            if re.fullmatch("[0-9a-f]{40}", value):
                return value
        except (OSError, subprocess.SubprocessError):
            pass
    return "unstamped"


def start(server, args, log):
    """Called once after native checks and server initialization, before the ready marker."""
    if not active(os.environ):
        return
    import budget
    import cliffsettings
    import euguardrails
    import experimental
    import fast
    import francehouses
    import franceroads
    import heightmap
    import natural
    import plancache
    import revisit
    import roads
    import roadsigns
    import roadsys
    import vegetation
    import vegoverhaul
    settings = server.start_settings or {}
    server.start_fixed = sorted(set(server.start_fixed) | (PRESET.keys() & settings.keys()))
    profile = os.environ[PROFILE]
    commit = revision()
    ram = os.getenv(budget.SETTING_ENV) or "auto"
    revamped = experimental.env_effective(os.environ, "expRoadRevamp")
    if revamped != (profile != "classic") or roadsys.SURFACE != revamped or not settings.get("roadSigns"):
        raise RuntimeError("France tester startup mismatch. Check the road bundle and sign settings in server.log.")
    server.fr_tester = dict(profile="quality", roads="revamped" if revamped else "classic",
                            commit=commit, upstream=UPSTREAM, maxRamGb=ram)
    cliff = cliffsettings.SETTINGS
    roads_on = args.roads == "on" and franceroads.ON
    signs = roads_on and roadsigns.enabled(server)
    barriers = roads_on and euguardrails.enabled()
    houses = server.buildings and francehouses.ON
    cover = (vegetation.FR_COVER or "baseline") if vegoverhaul.ON else "legacy"
    veg = cover if args.trees == "on" else "trees off"
    pipeline = "revamped 1.11.4-beta (surface)" if revamped else "classic V4.2"
    cliff_name = cliff.detail if cliff.enabled else "off"
    def enabled(value):
        return "on" if value else "off"

    lines = [
        f"V4.2 {commit[:12]} | upstream 1.11.4-beta {UPSTREAM[:12]} | profile {profile} | native {fast._ef.VERSION}",
        f"Roads {pipeline} | French signs {enabled(signs)} | barriers {enabled(barriers)} | houses {enabled(houses)}",
        f"Ground {server.near_visual} {heightmap.SQUARE:g} m {settings.get('groundSource','unknown')} | horizon {enabled(server.horizon)} | cliffs {cliff_name}",
        f"Vegetation {veg} | mapped trees {enabled(natural.FR_MAPPED if vegetation.FR_COVER else natural.TREES)} | gardens {enabled(houses and roads_on)}",
        f"Workers {args.workers} | borrow {enabled(bool(server.catchup_cpus))} | RAM {ram} ({budget.LIMIT_MB / 1024:.1f} GiB budget)",
        f"Cache plans {plancache.PLANS_FORMAT}, facts {roads.FACTS_FORMAT}, blocks {revisit.READ_FORMAT['block']} | downloads retained",
        "Updates off (development build) | generic town boards off (French ownership)" +
        (" | revamped roads off for comparison" if not revamped else ""),
    ]
    if args.hand:
        lines.append("Manual server controls: " + ", ".join(args.hand))
    if os.getenv(CHANGES):
        lines.append("Session overrides: " + os.environ[CHANGES])
    if not (signs and barriers and houses and cliff.enabled and veg == "dense") or commit == "unstamped":
        lines.append("Check comparison settings, disabled features or missing build stamp in server.log")
    for line in lines:
        print("[France] " + line, flush=True)
    log.info("France tester effective settings %s", json.dumps(dict(
        hand=args.hand, overrides=os.getenv(CHANGES, ""), ramMode=ram, ramBudgetMiB=budget.LIMIT_MB, borrow=bool(server.catchup_cpus),
        roads=pipeline, farWorkers=args.workers, roadWorkers=args.road_processes, grid=heightmap.SQUARE,
        commit=commit, upstream=UPSTREAM, franceBase=FRANCE_BASE, profile=profile, start={k: settings[k] for k in PRESET.keys() & settings.keys()},
        fixed=server.start_fixed, serverCpus=sorted(server.server_cpus or ()), gameCpus=sorted(server.game_cpus or ()),
        cacheFormats=revisit.READ_FORMAT, signs=signs, barriers=barriers, houses=houses, vegetation=veg,
        ground=server.near_visual, cliffs=json.loads(cliff.published()), horizon=server.horizon,
        enabledExperiments=[sid for sid in experimental.IDS if experimental.env_effective(os.environ, sid)]),
        sort_keys=True))
