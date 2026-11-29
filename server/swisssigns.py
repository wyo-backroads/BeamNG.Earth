"""Swiss sign faces and checked fallback corridors."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import frroadmesh as faces
import signmesh as sm
import swissnational


@lru_cache(maxsize=1)
def corridors():
    return json.loads((Path(__file__).parent / "data/swiss_corridors.json").read_text(encoding="utf-8"))


def exit_records(frame, box, objects):
    exit21 = corridors()["exit"]
    x, y, _ = frame.geodetic_to_enu(exit21["lat"], exit21["lon"], 0.)
    if not (box[0] <= x < box[2] and box[1] <= y < box[3]):
        return objects
    def same_exit(obj):
        record = obj.get("exit")
        return bool(record and "24969255" in {str(i) for i in record.get("ramp_ids", [record.get("ramp_id")])})
    return objects if any(same_exit(o) for o in objects) else [*objects, exit21]


def gantry(frame, obj, panels, pavements, area, elev, chunks):
    """Give a single Swiss exit an advance gantry when safe poles can be found."""
    import throughsigns
    panel = next((p for p in panels if p["kind"] == "advance" and p["style"] == "exit"), None)
    if panel is None or not swissnational.contains(frame, *panel["road_point"]):
        return None
    board = dict(label=panel["label"], width=panel["width"], height=panel["height"], exit=True)
    return throughsigns._assembly(frame, obj, pavements, np.asarray(panel["road_point"]),
                                  np.asarray(panel["travel"]), area, elev, chunks, None,
                                  side=panel["side"], distance=panel["distance"],
                                  allow_outside=True, branch_panels=[board])


def result(mesh):
    if not mesh.t:
        return None
    return np.asarray(mesh.p), np.asarray(mesh.t), np.asarray(mesh.uv), sm.MATERIALS, np.asarray(mesh.tm)


def panel(mesh, label, width, height, bottom, is_exit, distance="", side=1):
    faces.board(mesh, width, height, bottom + height / 2, sm.BLUE if is_exit else sm.GREEN, r=.085)
    names = label["names"][:3] or label["routes"][:2]
    pitch = (height - .85) / max(1, len(names))
    for i, name in enumerate(names):
        faces.lettering(mesh, name, bottom + height - pitch * (i + .65), min(.43, pitch * .59),
                        width - .38, white=True, mixed=True)
    if distance:
        faces.lettering(mesh, distance, bottom + .29, .23, width - 1.35, white=True, mixed=True)
    faces.arrow(mesh, side * (width / 2 - .42) if is_exit else 0, bottom + .38, .49, is_exit, side)
    if is_exit and label.get("ref"):
        x = width / 2 - .37
        mesh.face(sm.WHITE, [(x-.33,-.03,bottom+height), (x+.33,-.03,bottom+height),
                             (x+.33,-.03,bottom+height+.35), (x-.33,-.03,bottom+height+.35)])
        faces.lettering(mesh, label["ref"], bottom + height + .18, .19, .56, x=x, mixed=True)


def highways(exits, overheads, origin):
    mesh = sm.Mesh(origin)
    for item in exits:
        p, travel = np.asarray(item["centre"]), np.asarray(item["travel"])
        mesh.transform(p, travel)
        if item["kind"] == "ramp":
            # The actual French-language Swiss ramp marker.
            bottom, w, h = 1.2, 1.35, 1.15
            faces.board(mesh, w, h, bottom + h / 2, sm.BLUE)
            faces.arrow(mesh, .11 * item["side"], bottom + .71, .55, True, item["side"])
            faces.lettering(mesh, "SORTIE" if item.get("language") == "fr" else item["label"].get("ref") or "",
                            bottom + .21, .19, w - .2, white=True)
            offsets, bases = (-.40, .40), (p[2], p[2])
        else:
            bottom, w, h = item["bottom"] - p[2], item["width"], item["height"]
            panel(mesh, item["label"], w, h, bottom, True, item["distance"], item["side"])
            offsets, bases = np.asarray(item["post_offsets"]) * w, item["bases"]
        for x, ground in zip(offsets, bases):
            low, high = ground - p[2] - .15, bottom + h * .65
            if high > low:
                mesh.box(sm.METAL, (x,.13,(low + high)/2), (.05,.05,(high-low)/2))
    for item in overheads:
        p = np.asarray(item["centre"])
        mesh.transform(p, item["travel"])
        bottom = item["bottom"] - p[2]
        anchor = mesh.offset.copy()
        for board in item["panels"]:
            mesh.offset = anchor + np.array([board["offset"], 0, 0]) @ mesh.axes
            panel(mesh, board["label"], board["width"], board["height"], bottom, board["exit"],
                  item["distance"] if board["exit"] else "", item["side"])
        mesh.offset = anchor
        beam = bottom + .84
        left, right = item["poles"]
        for x, ground in zip((left,right),item["bases"]):
            low = ground - p[2] - .18
            mesh.box(sm.METAL,(x,.52,(beam + low)/2),(.19,.20,(beam-low)/2))
        mesh.box(sm.METAL,((left+right)/2,.52,beam),((right-left)/2+.17,.23,.23))
    return result(mesh)


def local(mesh, pos, travel, content, is_roundabout):
    turns = {-1: "left", 0: "straight", 1: "right"}
    rows = [dict(turn=turns[t], exit=t, names=[n for n, _, _ in names[:2]], colour="blue", local=True)
            for t, _, names in content if t in turns and names]
    if is_roundabout:
        layout = faces.roundabout_layout(rows)
        if layout is not None:
            faces.roundabout(mesh, pos, travel, layout, swiss=True)
            return True
    layout = faces.local_layout(rows)
    if layout[0]:
        faces.local_direction(mesh, pos, travel, layout)
        return True
    return False
