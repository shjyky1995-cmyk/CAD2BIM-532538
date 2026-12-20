"""Complete CAD DXF scanner preserving lines, polylines (with arcs), arcs, circles,
texts (height & rotation), dimensions, hatches, solids, leaders/mleaders, and rich INSERT metadata.

Strictly read-only on CAD inputs; never touches reference.ifc.
"""
from __future__ import annotations

import gzip
import hashlib
import math
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import ezdxf
from ezdxf.math import Matrix44, Vec3

CACHE_VERSION = "scan_v5"

_RE_GBK = re.compile(r"\\M\+5([A-Fa-f0-9]{4})")
_RE_MTEXT_CMD = re.compile(r"\\[A-Za-z][^;\\]*;")
_RE_MTEXT_BRACES = re.compile(r"[{}]")


_RE_XREF_LAYER_PREFIX = re.compile(r"^(?:[^$|]*\|\$?\d*\$|\$\d+\$)+")


def normalize_layer_name(layer: str) -> str:
    """Strip AutoCAD XREF/bind prefixes (e.g. '$0$STAIR', 'XREF$0$WALL') while preserving semantic layer name."""
    if not layer:
        return "0"
    s = layer.strip()
    while True:
        # Handle both 'XREF$0$LAYER' and '$0$LAYER'
        m = re.match(r"^(?:[^$]*\$\d+\$)(.+)$", s)
        if m and m.group(1):
            s = m.group(1)
        else:
            break
    if "|" in s:
        s = s.split("|")[-1]
    return s.strip() or layer.strip()


def decode_cad_text(raw: str) -> str:
    """Decode AutoCAD/TianZheng GBK escapes, MTEXT formatting, and special codes."""
    if not raw:
        return ""
    s = _RE_GBK.sub(lambda m: bytes.fromhex(m.group(1)).decode("gbk", "replace"), raw)
    s = s.replace("%%c", "Ø").replace("%%C", "Ø")
    s = s.replace("%%p", "±").replace("%%P", "±")
    s = s.replace("%%d", "°").replace("%%D", "°")
    s = re.sub(r"%%[uUoO]", "", s)
    s = s.replace("\\P", "\n").replace("\\~", " ")
    s = _RE_MTEXT_CMD.sub("", s)
    s = _RE_MTEXT_BRACES.sub("", s)
    return s.strip()


def _unit_policy(code: int, instruction_md: str) -> str:
    if code == 4:
        return "mm_header"
    if code == 0 and ("单位为毫米" in instruction_md or "毫米" in instruction_md):
        return "mm_instruction"
    if code == 6:
        return "m_header"
    # Graceful fallback for unitless DXFs (AutoCAD default $INSUNITS=0 in Chinese CAD)
    if code == 0:
        return "mm_default"
    raise ValueError(f"Unsupported DXF $INSUNITS code: {code}")


def _extract_proxies(raw_bytes: bytes) -> Dict[str, Any]:
    cls = re.findall(rb"(?m)^CLASS\r?\n *1\r?\n([^\r\n]+)", raw_bytes)
    names = [x.decode("utf8", "replace") for x in cls]
    items = []
    for m in re.finditer(rb"(?m)^ACAD_PROXY_ENTITY\r?$", raw_bytes):
        block = raw_bytes[m.end() : m.end() + 1024].split(b"\n  0\n")[0]

        def field(k: int) -> str:
            a = re.search(rb"(?m)^ *" + str(k).encode() + rb"\r?\n([^\r\n]+)", block)
            return a.group(1).decode("utf8", "replace") if a else ""

        idx = int(field(91) or 0) - 500
        items.append(
            {
                "handle": field(5),
                "layer": decode_cad_text(field(8)),
                "class_id": idx + 500,
                "entity": names[idx] if 0 <= idx < len(names) else "?",
            }
        )
    return {
        "tch_classes": [c for c in names if c.upper().startswith("TCH_")],
        "tch_marker": bool(re.search(rb"(?i)\bTCH_", raw_bytes)),
        "proxy_entities": items,
        "proxy_objects": len(re.findall(rb"(?m)^ACAD_PROXY_OBJECT\r?$", raw_bytes)),
    }


def _arc_points_from_bulge(p0: Tuple[float, float], p1: Tuple[float, float], bulge: float, segments: int = 8) -> List[Tuple[float, float]]:
    """Tessellate a 2D bulge segment from p0 to p1 (excluding p0, including p1)."""
    if abs(bulge) < 1e-6:
        return [p1]
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    chord = math.hypot(dx, dy)
    if chord < 1e-6:
        return [p1]
    theta = 4.0 * math.atan(bulge)
    sin_half = math.sin(theta / 2.0)
    if abs(sin_half) < 1e-8:
        return [p1]
    radius = chord / (2.0 * abs(sin_half))
    # Distance from chord midpoint to arc center
    cot_half = (1.0 - bulge * bulge) / (2.0 * bulge)
    mx = 0.5 * (p0[0] + p1[0])
    my = 0.5 * (p0[1] + p1[1])
    cx = mx - 0.5 * dy * cot_half
    cy = my + 0.5 * dx * cot_half
    a0 = math.atan2(p0[1] - cy, p0[0] - cx)
    n = max(2, min(segments, int(math.ceil(abs(theta) / (math.pi / 12.0)))))
    pts = []
    for k in range(1, n + 1):
        ang = a0 + theta * (k / n)
        pts.append((cx + radius * math.cos(ang), cy + radius * math.sin(ang)))
    pts[-1] = p1
    return pts


def _matrix_rotation_scale(m: Matrix44) -> Tuple[float, float, float]:
    """Extract effective XY (rotation_deg, sx, sy) from a 4x4 transform matrix."""
    vx = m.transform_direction(Vec3(1, 0, 0))
    vy = m.transform_direction(Vec3(0, 1, 0))
    sx = math.hypot(vx.x, vx.y)
    sy = math.hypot(vy.x, vy.y)
    # Sign of determinant in XY detects mirroring
    det = vx.x * vy.y - vx.y * vy.x
    if det < 0:
        sy = -sy
    rot = math.degrees(math.atan2(vx.y, vx.x)) % 360.0
    return round(rot, 4), round(sx, 6), round(sy, 6)


def scan_dxf(
    dxf_path: str | Path,
    instruction_md: str = "",
    cache_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Scan a DXF file into rich, normalized millimeter world-coordinate geometry records."""
    path = Path(dxf_path)
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()

    cache_file: Optional[Path] = None
    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        cache_file = cdir / f"{CACHE_VERSION}_{path.stem}_{digest[:16]}.pkl.gz"
        if cache_file.exists():
            with gzip.open(cache_file, "rb") as fh:
                return pickle.load(fh)

    proxy_info = _extract_proxies(raw_bytes)
    del raw_bytes

    doc = ezdxf.readfile(str(path))
    unit_code = int(doc.header.get("$INSUNITS", 0))
    unit_src = _unit_policy(unit_code, instruction_md)
    scale_to_mm = 1000.0 if unit_src == "m_header" else 1.0

    layer_lt = {decode_cad_text(x.dxf.name).upper(): x.dxf.linetype.upper() for x in doc.layers}

    lines: List[Tuple[float, float, float, float, str, str, str]] = []
    polylines: List[Tuple[List[Tuple[float, float]], bool, str, str, str]] = []
    arcs: List[Tuple[float, float, float, float, float, Tuple[float, float], Tuple[float, float], str, str, str]] = []
    circles: List[Tuple[float, float, float, str, str, str]] = []
    texts: List[Tuple[str, float, float, float, float, str, str]] = []
    dimensions: List[Dict[str, Any]] = []
    hatches: List[Dict[str, Any]] = []
    solids: List[Tuple[List[Tuple[float, float]], str, str]] = []
    leaders: List[Dict[str, Any]] = []
    inserts: List[Dict[str, Any]] = []

    types_count: Counter = Counter()
    blocks_count: Counter = Counter()
    issues: Counter = Counter()
    unhandled_counts: Counter = Counter()

    def _xform_pt(m: Matrix44, p) -> Tuple[float, float]:
        v = m.transform(Vec3(p))
        return (round(v.x * scale_to_mm, 4), round(v.y * scale_to_mm, 4))

    def _update_bbox(bb: List[float], x: float, y: float) -> None:
        if x < bb[0]:
            bb[0] = x
        if y < bb[1]:
            bb[1] = y
        if x > bb[2]:
            bb[2] = x
        if y > bb[3]:
            bb[3] = y

    def walk(
        entities,
        m: Matrix44,
        parent_layer: str,
        parent_lt: str,
        trail: str,
        stack: Tuple[str, ...],
        bbox_acc: Optional[List[float]] = None,
    ) -> None:
        for e in entities:
            t = e.dxftype()
            a = e.dxf
            raw_layer = decode_cad_text(getattr(a, "layer", "0") or "0")
            layer = parent_layer if raw_layer == "0" else raw_layer
            lt = (getattr(a, "linetype", "BYLAYER") or "BYLAYER").upper()
            if lt == "BYLAYER":
                lt = layer_lt.get(layer.upper(), "CONTINUOUS")
            elif lt == "BYBLOCK":
                lt = parent_lt
            h = trail + (getattr(a, "handle", None) or "?")
            types_count[t] += 1

            if t == "INSERT":
                bname = decode_cad_text(a.name)
                blocks_count[bname] += 1
                blk = e.block()
                if blk is None or blk.block.is_xref:
                    issues["external_or_missing:" + bname] += 1
                    continue
                if bname in stack or len(stack) >= 24:
                    issues["cycle_or_depth"] += 1
                    continue
                sub_inserts = list(e.multi_insert()) if getattr(e, "mcount", 1) > 1 else [e]
                for j, ins in enumerate(sub_inserts):
                    key = h + (f":{j}" if len(sub_inserts) > 1 else "")
                    cm = ins.matrix44() @ m
                    ins_pt = _xform_pt(m, ins.dxf.insert)
                    rot_deg, sx, sy = _matrix_rotation_scale(cm)
                    child_bb = [1e18, 1e18, -1e18, -1e18]

                    attrib_map: Dict[str, str] = {}
                    attrib_list: List[Tuple[str, str, Tuple[float, float]]] = []
                    for att in getattr(ins, "attribs", ()):
                        tag = decode_cad_text(getattr(att.dxf, "tag", "") or "")
                        val = decode_cad_text(att.plain_text() if hasattr(att, "plain_text") else getattr(att.dxf, "text", ""))
                        if val:
                            apt_raw = att.dxf.insert
                            if (getattr(att.dxf, "halign", 0) or getattr(att.dxf, "valign", 0)) and att.dxf.hasattr("align_point"):
                                apt_raw = att.dxf.align_point
                            apt = _xform_pt(m, att.ocs().to_wcs(apt_raw))
                            attrib_map[tag] = val
                            attrib_list.append((tag, val, apt))
                            _update_bbox(child_bb, apt[0], apt[1])

                    # Walk attribs & block contents
                    walk(getattr(ins, "attribs", ()), m, layer, lt, key + "/", stack + (bname,), child_bb)
                    walk(blk, cm, layer, lt, key + "/", stack + (bname,), child_bb)

                    valid_bb = child_bb if child_bb[0] <= child_bb[2] else [ins_pt[0], ins_pt[1], ins_pt[0], ins_pt[1]]
                    if bbox_acc is not None and child_bb[0] <= child_bb[2]:
                        _update_bbox(bbox_acc, child_bb[0], child_bb[1])
                        _update_bbox(bbox_acc, child_bb[2], child_bb[3])

                    inserts.append(
                        {
                            "handle": key,
                            "name": bname,
                            "layer": layer,
                            "insert": ins_pt,
                            "xscale": sx,
                            "yscale": sy,
                            "rotation": rot_deg,
                            "bbox": [round(v, 3) for v in valid_bb],
                            "attribs": attrib_map,
                            "attrib_items": attrib_list,
                        }
                    )
                continue

            if t == "LINE":
                p1 = _xform_pt(m, a.start)
                p2 = _xform_pt(m, a.end)
                lines.append((p1[0], p1[1], p2[0], p2[1], layer, lt, h))
                if bbox_acc is not None:
                    _update_bbox(bbox_acc, p1[0], p1[1])
                    _update_bbox(bbox_acc, p2[0], p2[1])

            elif t == "LWPOLYLINE":
                raw_pts = list(e.get_points("xyb"))
                if not raw_pts:
                    continue
                ocs = e.ocs()
                elev = float(getattr(a, "elevation", 0.0) or 0.0)
                closed = bool(e.is_closed)
                out_pts: List[Tuple[float, float]] = []
                n_pts = len(raw_pts)
                seg_count = n_pts if closed else n_pts - 1
                first_w = _xform_pt(m, ocs.to_wcs(Vec3(raw_pts[0][0], raw_pts[0][1], elev)))
                out_pts.append(first_w)
                for idx in range(seg_count):
                    x0, y0, bulge = raw_pts[idx]
                    x1, y1, _ = raw_pts[(idx + 1) % n_pts]
                    if abs(bulge) > 1e-5:
                        # Tessellate in OCS then transform to WCS so mirroring/rotation is exact
                        arc_ocs = _arc_points_from_bulge((x0, y0), (x1, y1), bulge, segments=8)
                        arc_wcs = [_xform_pt(m, ocs.to_wcs(Vec3(px, py, elev))) for px, py in arc_ocs]
                        out_pts.extend(arc_wcs)
                        # Also store arc record for door-swing / curved wall detection
                        p_start = out_pts[-len(arc_wcs) - 1]
                        p_mid = arc_wcs[len(arc_wcs) // 2]
                        p_end = arc_wcs[-1]
                        _append_arc_from_3pts(arcs, p_start, p_mid, p_end, layer, lt, f"{h}#b{idx}")
                    else:
                        pw = _xform_pt(m, ocs.to_wcs(Vec3(x1, y1, elev)))
                        out_pts.append(pw)
                if closed and len(out_pts) > 1 and out_pts[-1] == out_pts[0]:
                    out_pts.pop()
                if len(out_pts) >= 2:
                    polylines.append((out_pts, closed, layer, lt, h))
                    if bbox_acc is not None:
                        for px, py in out_pts:
                            _update_bbox(bbox_acc, px, py)

            elif t == "POLYLINE":
                if not e.is_2d_polyline:
                    issues["3d_polyline"] += 1
                    continue
                verts = list(e.vertices)
                if not verts:
                    continue
                ocs = e.ocs()
                closed = bool(e.is_closed)
                out_pts = []
                n_pts = len(verts)
                seg_count = n_pts if closed else n_pts - 1
                v0 = verts[0].dxf.location
                out_pts.append(_xform_pt(m, ocs.to_wcs(v0)))
                for idx in range(seg_count):
                    va = verts[idx]
                    vb = verts[(idx + 1) % n_pts]
                    bulge = float(getattr(va.dxf, "bulge", 0.0) or 0.0)
                    la, lb = va.dxf.location, vb.dxf.location
                    if abs(bulge) > 1e-5:
                        arc_ocs = _arc_points_from_bulge((la.x, la.y), (lb.x, lb.y), bulge, segments=8)
                        arc_wcs = [_xform_pt(m, ocs.to_wcs(Vec3(px, py, la.z))) for px, py in arc_ocs]
                        out_pts.extend(arc_wcs)
                        p_start = out_pts[-len(arc_wcs) - 1]
                        p_mid = arc_wcs[len(arc_wcs) // 2]
                        p_end = arc_wcs[-1]
                        _append_arc_from_3pts(arcs, p_start, p_mid, p_end, layer, lt, f"{h}#b{idx}")
                    else:
                        out_pts.append(_xform_pt(m, ocs.to_wcs(lb)))
                if closed and len(out_pts) > 1 and out_pts[-1] == out_pts[0]:
                    out_pts.pop()
                if len(out_pts) >= 2:
                    polylines.append((out_pts, closed, layer, lt, h))
                    if bbox_acc is not None:
                        for px, py in out_pts:
                            _update_bbox(bbox_acc, px, py)

            elif t == "ARC":
                try:
                    ocs = e.ocs()
                    c_local = Vec3(a.center)
                    r_local = float(a.radius)
                    sa = math.radians(float(a.start_angle))
                    ea = math.radians(float(a.end_angle))
                    sweep = (ea - sa) % (2.0 * math.pi)
                    if sweep < 1e-5:
                        sweep = 2.0 * math.pi
                    ma = sa + 0.5 * sweep
                    p_s = _xform_pt(m, ocs.to_wcs(c_local + Vec3(r_local * math.cos(sa), r_local * math.sin(sa), 0)))
                    p_m = _xform_pt(m, ocs.to_wcs(c_local + Vec3(r_local * math.cos(ma), r_local * math.sin(ma), 0)))
                    p_e = _xform_pt(m, ocs.to_wcs(c_local + Vec3(r_local * math.cos(ea), r_local * math.sin(ea), 0)))
                    _append_arc_from_3pts(arcs, p_s, p_m, p_e, layer, lt, h)
                    if bbox_acc is not None:
                        for px, py in (p_s, p_m, p_e):
                            _update_bbox(bbox_acc, px, py)
                except Exception:
                    issues["bad_arc"] += 1

            elif t == "CIRCLE":
                try:
                    c_pt = _xform_pt(m, e.ocs().to_wcs(a.center))
                    rad = round(m.transform_direction(Vec3(float(a.radius), 0, 0)).magnitude * scale_to_mm, 4)
                    circles.append((c_pt[0], c_pt[1], rad, layer, lt, h))
                    if bbox_acc is not None:
                        _update_bbox(bbox_acc, c_pt[0] - rad, c_pt[1] - rad)
                        _update_bbox(bbox_acc, c_pt[0] + rad, c_pt[1] + rad)
                except Exception:
                    issues["bad_circle"] += 1

            elif t in ("TEXT", "MTEXT", "ATTRIB"):
                raw_txt = e.plain_text() if hasattr(e, "plain_text") else getattr(a, "text", "")
                s = decode_cad_text(raw_txt)
                if not s:
                    continue
                if t == "MTEXT":
                    pt = _xform_pt(m, a.insert)
                    h_raw = float(getattr(a, "char_height", 200.0) or 200.0)
                    rot_local = float(getattr(a, "rotation", 0.0) or 0.0)
                    if a.hasattr("text_direction"):
                        td = a.text_direction
                        if math.hypot(td.x, td.y) > 1e-6:
                            rot_local = math.degrees(math.atan2(td.y, td.x))
                else:
                    p_raw = a.insert
                    if (getattr(a, "halign", 0) or getattr(a, "valign", 0)) and a.hasattr("align_point"):
                        p_raw = a.align_point
                    pt = _xform_pt(m, e.ocs().to_wcs(p_raw))
                    h_raw = float(getattr(a, "height", 200.0) or 200.0)
                    rot_local = float(getattr(a, "rotation", 0.0) or 0.0)
                dir_vec = m.transform_direction(Vec3(math.cos(math.radians(rot_local)), math.sin(math.radians(rot_local)), 0))
                rot_world = round(math.degrees(math.atan2(dir_vec.y, dir_vec.x)) % 360.0, 2)
                h_world = round(h_raw * m.transform_direction(Vec3(0, 1, 0)).magnitude * scale_to_mm, 2)
                texts.append((s, pt[0], pt[1], h_world, rot_world, layer, h))
                if bbox_acc is not None:
                    _update_bbox(bbox_acc, pt[0], pt[1])

            elif t == "DIMENSION":
                try:
                    meas = float(e.get_measurement()) * scale_to_mm if hasattr(e, "get_measurement") else None
                except Exception:
                    meas = getattr(a, "actual_measurement", None)
                    if meas is not None:
                        meas = float(meas) * scale_to_mm
                ov = decode_cad_text(getattr(a, "text", "") or "")
                p1 = _xform_pt(m, a.defpoint2) if a.hasattr("defpoint2") else None
                p2 = _xform_pt(m, a.defpoint3) if a.hasattr("defpoint3") else None
                tp = _xform_pt(m, a.text_midpoint) if a.hasattr("text_midpoint") else None
                dp = _xform_pt(m, a.defpoint) if a.hasattr("defpoint") else None
                try:
                    dim_factor = abs(float(e.override().get("dimlfac", 1.0)))
                except (TypeError, ValueError, AttributeError, KeyError):
                    dim_factor = 1.0
                dimensions.append(
                    {
                        "handle": h,
                        "layer": layer,
                        "dimtype": int(getattr(a, "dimtype", 0) or 0) & 0x0F,
                        "dimlfac": dim_factor,
                        "measurement": round(meas, 3) if meas is not None else None,
                        "text": ov,
                        "p1": p1,
                        "p2": p2,
                        "defpoint": dp,
                        "text_pos": tp,
                    }
                )
                if bbox_acc is not None:
                    for q in (p1, p2, tp):
                        if q is not None:
                            _update_bbox(bbox_acc, q[0], q[1])

            elif t == "HATCH":
                try:
                    ocs = e.ocs()
                    elev = float(getattr(a, "elevation", Vec3(0, 0, 0)).z) if a.hasattr("elevation") else 0.0
                    loops: List[List[Tuple[float, float]]] = []
                    flags = []
                    for bp in e.paths:
                        pts_loop: List[Tuple[float, float]] = []
                        bp_name = type(bp).__name__
                        if bp_name == "PolylinePath":
                            verts = list(bp.vertices)
                            for idx, (vx, vy, bulge) in enumerate(verts):
                                if idx == 0:
                                    pts_loop.append(_xform_pt(m, ocs.to_wcs(Vec3(vx, vy, elev))))
                                if idx + 1 < len(verts) or bp.is_closed:
                                    nx, ny, _ = verts[(idx + 1) % len(verts)]
                                    if abs(bulge) > 1e-5:
                                        for ax, ay in _arc_points_from_bulge((vx, vy), (nx, ny), bulge, segments=6):
                                            pts_loop.append(_xform_pt(m, ocs.to_wcs(Vec3(ax, ay, elev))))
                                    else:
                                        pts_loop.append(_xform_pt(m, ocs.to_wcs(Vec3(nx, ny, elev))))
                        else:
                            for edge in getattr(bp, "edges", ()):
                                et = type(edge).__name__
                                if et == "LineEdge":
                                    if not pts_loop:
                                        pts_loop.append(_xform_pt(m, ocs.to_wcs(Vec3(edge.start[0], edge.start[1], elev))))
                                    pts_loop.append(_xform_pt(m, ocs.to_wcs(Vec3(edge.end[0], edge.end[1], elev))))
                                elif et == "ArcEdge":
                                    cx, cy = edge.center
                                    r = edge.radius
                                    sa = math.radians(edge.start_angle)
                                    ea = math.radians(edge.end_angle)
                                    sweep = (ea - sa) % (2.0 * math.pi)
                                    if not getattr(edge, "ccw", True):
                                        sweep = -((sa - ea) % (2.0 * math.pi))
                                    for k in range(7):
                                        ang = sa + sweep * (k / 6.0)
                                        pts_loop.append(_xform_pt(m, ocs.to_wcs(Vec3(cx + r * math.cos(ang), cy + r * math.sin(ang), elev))))
                        if len(pts_loop) >= 3:
                            loops.append(pts_loop)
                            flags.append(int(bp.path_type_flags))
                            if bbox_acc is not None:
                                for px, py in pts_loop:
                                    _update_bbox(bbox_acc, px, py)
                    if loops:
                        hatches.append(
                            {
                                "handle": h,
                                "layer": layer,
                                "pattern": decode_cad_text(getattr(a, "pattern_name", "") or ""),
                                "solid_fill": bool(getattr(a, "solid_fill", 0)),
                                "loops": loops,
                                "path_type_flags": flags,
                            }
                        )
                except Exception:
                    issues["bad_hatch"] += 1

            elif t in ("SOLID", "3DFACE"):
                try:
                    raw_v = [a.vtx0, a.vtx1, a.vtx2, a.vtx3] if a.hasattr("vtx3") else [a.vtx0, a.vtx1, a.vtx2]
                    if t == "SOLID" and len(raw_v) == 4:
                        # AutoCAD SOLID bowtie order: 0, 1, 3, 2
                        raw_v = [raw_v[0], raw_v[1], raw_v[3], raw_v[2]]
                    ocs = e.ocs() if t == "SOLID" else None
                    pts_s = [_xform_pt(m, ocs.to_wcs(v) if ocs else v) for v in raw_v]
                    # Remove consecutive duplicate vertex (triangular SOLID has vtx2 == vtx3)
                    dedup_s = [pts_s[0]]
                    for q in pts_s[1:]:
                        if q != dedup_s[-1]:
                            dedup_s.append(q)
                    if len(dedup_s) >= 3:
                        solids.append((dedup_s, layer, h))
                        if bbox_acc is not None:
                            for px, py in dedup_s:
                                _update_bbox(bbox_acc, px, py)
                except Exception:
                    issues["bad_solid"] += 1

            elif t == "LEADER":
                try:
                    pts_l = [_xform_pt(m, v) for v in e.vertices]
                    if len(pts_l) >= 2:
                        leaders.append({"handle": h, "layer": layer, "points": pts_l, "text": ""})
                        if bbox_acc is not None:
                            for px, py in pts_l:
                                _update_bbox(bbox_acc, px, py)
                except Exception:
                    issues["bad_leader"] += 1

            elif t == "MLEADER":
                try:
                    ctx = getattr(e, "context", None)
                    txt = ""
                    if ctx and getattr(ctx, "mtext", None):
                        txt = decode_cad_text(getattr(ctx.mtext, "default_content", "") or "")
                    for ld in getattr(ctx, "leaders", ()) or ():
                        for line_data in getattr(ld, "lines", ()) or ():
                            pts_l = [_xform_pt(m, v) for v in getattr(line_data, "vertices", ()) or ()]
                            if len(pts_l) >= 2:
                                leaders.append({"handle": h, "layer": layer, "points": pts_l, "text": txt})
                                if bbox_acc is not None:
                                    for px, py in pts_l:
                                        _update_bbox(bbox_acc, px, py)
                except Exception:
                    issues["bad_mleader"] += 1

            elif t == "ACAD_PROXY_ENTITY":
                issues["proxy_in_model"] += 1
                try:
                    ve = list(e.virtual_entities())
                    if ve:
                        walk(ve, m, layer, lt, h + "~/", stack, bbox_acc)
                except Exception:
                    pass
            elif t not in ("ATTDEF", "SEQEND", "VERTEX"):
                unhandled_counts[t] += 1

    walk(doc.modelspace(), Matrix44(), "0", "CONTINUOUS", "", (), None)

    observed_layers = {decode_cad_text(x.dxf.name) for x in doc.layers}
    for tup in lines:
        observed_layers.add(tup[4])
    for tup in polylines:
        observed_layers.add(tup[2])
    for tup in arcs:
        observed_layers.add(tup[7])
    for tup in circles:
        observed_layers.add(tup[3])
    for tup in texts:
        observed_layers.add(tup[5])
    for ins_d in inserts:
        observed_layers.add(ins_d["layer"])
    for dim_d in dimensions:
        observed_layers.add(dim_d["layer"])
    for h_d in hatches:
        observed_layers.add(h_d["layer"])
    for s_tup in solids:
        observed_layers.add(s_tup[1])
    for ld_d in leaders:
        observed_layers.add(ld_d["layer"])
    raw_layers = sorted(observed_layers)
    normalized_layers = sorted({normalize_layer_name(x) for x in raw_layers})

    result = {
        "meta": {
            "file": str(path),
            "sha256": digest,
            "dxfversion": doc.dxfversion,
            "insunits": unit_code,
            "unit_policy": unit_src,
            "scale_to_mm": scale_to_mm,
            "entity_counts": dict(types_count),
            "unhandled_entities": dict(unhandled_counts),
            "top_blocks": blocks_count.most_common(30),
            "issues": dict(issues),
            "proxies": proxy_info,
            "layers": raw_layers,
            "normalized_layers": normalized_layers,
        },
        "lines": lines,
        "polylines": polylines,
        "arcs": arcs,
        "circles": circles,
        "texts": texts,
        "dimensions": dimensions,
        "hatches": hatches,
        "solids": solids,
        "leaders": leaders,
        "inserts": inserts,
    }

    if cache_file is not None:
        with gzip.open(cache_file, "wb", compresslevel=2) as fh:
            pickle.dump(result, fh, protocol=pickle.HIGHEST_PROTOCOL)

    return result


def _append_arc_from_3pts(
    arcs: list,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    layer: str,
    lt: str,
    handle: str,
) -> None:
    """Fit circumcircle to 3 transformed arc points (start, mid, end)."""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-6:
        return
    ux = ((x1 * x1 + y1 * y1) * (y2 - y3) + (x2 * x2 + y2 * y2) * (y3 - y1) + (x3 * x3 + y3 * y3) * (y1 - y2)) / d
    uy = ((x1 * x1 + y1 * y1) * (x3 - x2) + (x2 * x2 + y2 * y2) * (x1 - x3) + (x3 * x3 + y3 * y3) * (x2 - x1)) / d
    r = math.hypot(x1 - ux, y1 - uy)
    if r < 1.0 or r > 500000.0:
        return
    a1 = math.degrees(math.atan2(y1 - uy, x1 - ux)) % 360.0
    a3 = math.degrees(math.atan2(y3 - uy, x3 - ux)) % 360.0
    arcs.append((round(ux, 3), round(uy, 3), round(r, 3), round(a1, 2), round(a3, 2), p1, p3, layer, lt, handle))
