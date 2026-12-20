"""General parser for competition instruction.md specifications.

Supports arbitrary axis labels (composite like D-1, 2-A, 1/01, 1/0A), swapped or
descending axes (e.g. X=A->B, Y=4->3), explicit CAD coordinates, basement origin offsets,
and explicit elevation listings when provided.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class AxisSpec:
    origin_floor: str  # e.g. '首层', '地下室'
    origin_axes: Tuple[str, str]  # (x_origin_axis, y_origin_axis)
    x_pair: Tuple[str, str]  # (from_axis, to_axis) along +X
    y_pair: Tuple[str, str]  # (from_axis, to_axis) along +Y
    x_span_mm: float
    y_span_mm: float
    explicit_cad_origin_mm: Optional[Tuple[float, float]] = None
    # If origin is in basement (e.g. D-1/D-A) and ground floor has secondary mapping
    ground_alt_origin_axes: Optional[Tuple[str, str]] = None
    ground_alt_origin_global_mm: Optional[Tuple[float, float]] = None
    ground_alt_x_pair: Optional[Tuple[str, str]] = None
    ground_alt_y_pair: Optional[Tuple[str, str]] = None
    ground_alt_x_span_mm: Optional[float] = None
    ground_alt_y_span_mm: Optional[float] = None
    explicit_elevations_mm: Dict[str, float] = field(default_factory=dict)
    use_struct_slab_elev: bool = False
    raw_notes: str = ""


def _parse_span_chain_mm(md: str, start: str, end: str) -> Optional[float]:
    """Parse 'A 至 B 轴间距 NNNN 毫米' chains (used in e.g. sample 001)."""
    edges: Dict[str, Tuple[str, float]] = {}
    for a, b, val in re.findall(r"([^\s，,。；;（(]+)\s+至\s+([^\s，,。；;）)]+)\s+轴间距\s*([\d.]+)\s*毫米", md):
        edges[a] = (b, float(val))
    for a, b, val in re.findall(r"([^\s，,。；;（(]+)\s+至\s+([^\s，,。；;）)]+)\s+轴间距\s*([\d.]+)\s*米", md):
        edges[a] = (b, float(val) * 1000.0)
    cur = start
    total = 0.0
    visited = set()
    while cur != end and cur in edges and cur not in visited:
        visited.add(cur)
        nxt, dist = edges[cur]
        total += dist
        cur = nxt
    if cur == end and total > 0:
        return total
    return None


def _extract_elevations_from_md(md: str) -> Dict[str, float]:
    """Extract explicitly stated floor finished-surface elevations from instruction.md, if any."""
    elevs: Dict[str, float] = {}
    # Pattern 1: "首层、二层、三层完成面标高依次为 0、3.9、7.2 米"
    m = re.search(r"((?:[首一二三四五六七八九十负地下室屋顶闷顶机房\d]+层[、,，]?)+)(?:建筑)?完成面标高依次为\s*([\d.\-、,，\s]+)\s*米", md)
    if m:
        names = [x.strip() for x in re.split(r"[、,，]", m.group(1)) if x.strip()]
        vals = [float(x) * 1000.0 for x in re.findall(r"-?\d+(?:\.\d+)?", m.group(2))]
        if len(names) == len(vals):
            for n, v in zip(names, vals):
                elevs[n] = round(v, 1)
    # Pattern 2: "闷顶层为 10.5 米，最高屋脊为 12.055 米"
    for name, val in re.findall(r"([闷顶屋顶屋面机房女儿墙地下室负一层首层一二三四五六七八九十\d最高屋脊]+(?:层|屋脊|屋面)?)\s*(?:标高)?为\s*(-?\d+(?:\.\d+)?)\s*米", md):
        name = name.strip()
        if any(k in name for k in ("层", "屋脊", "屋面", "顶", "地下")):
            elevs.setdefault(name, round(float(val) * 1000.0, 1))
    return elevs


def parse_instruction(md: str) -> AxisSpec:
    """Parse coordinate origin, positive X/Y axis pairs, spans, and any explicit elevations."""
    # 1. Origin floor & axes
    m_orig = re.search(
        r"以\s*([^\s，,。；;]*?(?:首层|地下室|一层|底层)[^\s，,。；;]*?平面)\s*([^\s轴]+)\s*轴与\s*([^\s轴]+)\s*轴的交点为平面原点",
        md,
    )
    if not m_orig:
        raise ValueError("Cannot parse origin axes from instruction.md")
    origin_floor_phrase, orig_a, orig_b = m_orig.group(1), m_orig.group(2), m_orig.group(3)
    origin_floor = "地下室" if "地下室" in origin_floor_phrase else "首层"

    # 2. Explicit CAD coordinates if stated
    explicit_cad: Optional[Tuple[float, float]] = None
    m_cad = re.search(r"坐标为\s*[（(]\s*(-?[\d.]+)\s*[,，]\s*(-?[\d.]+)\s*[)）]\s*毫米", md)
    if m_cad:
        explicit_cad = (float(m_cad.group(1)), float(m_cad.group(2)))

    # 3. Positive X and Y direction clauses (match up to period/newline, keep parentheticals)
    m_sec = re.search(r"##\s*轴线和标高\s*\n(.*?)(?=\n##|\Z)", md, re.S)
    axis_md = m_sec.group(1) if m_sec else md

    mx = re.search(r"正\s*X\s*由\s*([^\s轴]+)\s*轴指向\s*([^\s轴]+)\s*轴([^。\n]*)", axis_md)
    my = re.search(r"正\s*Y\s*由\s*([^\s轴]+)\s*轴指向\s*([^\s轴]+)\s*轴([^。\n]*)", axis_md)
    if not mx or not my:
        raise ValueError("Cannot parse positive X/Y axis directions from instruction.md")

    x_pair = (mx.group(1), mx.group(2))
    y_pair = (my.group(1), my.group(2))

    def get_span(clause: str, pair: Tuple[str, str]) -> float:
        m_m = re.search(r"两轴间距\s*([\d.]+)\s*米", clause)
        if m_m:
            return float(m_m.group(1)) * 1000.0
        m_mm = re.search(r"两轴间距\s*([\d.]+)\s*毫米", clause)
        if m_mm:
            return float(m_mm.group(1))
        chain = _parse_span_chain_mm(md, pair[0], pair[1])
        if chain is not None:
            return chain
        raise ValueError(f"Cannot parse span for axis pair {pair}")

    x_span = get_span(mx.group(3), x_pair)
    y_span = get_span(my.group(3), y_pair)

    # Ensure origin_axes ordered as (x_origin, y_origin)
    if orig_a == x_pair[0] and orig_b == y_pair[0]:
        origin_axes = (orig_a, orig_b)
    elif orig_b == x_pair[0] and orig_a == y_pair[0]:
        origin_axes = (orig_b, orig_a)
    else:
        origin_axes = (x_pair[0], y_pair[0])

    # 4. Optional alternate ground-floor mapping (e.g., preliminary 005 basement origin)
    alt_orig_axes = None
    alt_orig_global = None
    alt_x_pair = None
    alt_y_pair = None
    alt_x_span = None
    alt_y_span = None
    m_alt = re.search(
        r"首层建筑平面\s*([^\s轴]+)\s*轴与\s*([^\s轴]+)\s*轴交点坐标为\s*[（(]\s*(-?[\d.]+)\s*[,，]\s*(-?[\d.]+)\s*[)）]\s*米",
        md,
    )
    if m_alt:
        alt_orig_axes = (m_alt.group(1), m_alt.group(2))
        alt_orig_global = (float(m_alt.group(3)) * 1000.0, float(m_alt.group(4)) * 1000.0)
        m_ax = re.search(r"首层由\s*([^\s轴]+)\s*轴指向\s*([^\s轴]+)\s*轴", mx.group(3))
        if m_ax:
            alt_x_pair = (m_ax.group(1), m_ax.group(2))
            alt_x_span = x_span
        m_ay = re.search(r"首层由\s*([^\s轴]+)\s*轴指向\s*([^\s轴]+)\s*轴[，,]?\s*两轴间距\s*([\d.]+)\s*米", my.group(3))
        if m_ay:
            alt_y_pair = (m_ay.group(1), m_ay.group(2))
            alt_y_span = float(m_ay.group(3)) * 1000.0

    # Extract special notes section if present
    m_notes = re.search(r"##\s*本题图纸说明\s*\n(.*?)(?=\n##|\Z)", md, re.S)
    raw_notes = m_notes.group(1).strip() if m_notes else ""

    return AxisSpec(
        origin_floor=origin_floor,
        origin_axes=origin_axes,
        x_pair=x_pair,
        y_pair=y_pair,
        x_span_mm=x_span,
        y_span_mm=y_span,
        explicit_cad_origin_mm=explicit_cad,
        ground_alt_origin_axes=alt_orig_axes,
        ground_alt_origin_global_mm=alt_orig_global,
        ground_alt_x_pair=alt_x_pair,
        ground_alt_y_pair=alt_y_pair,
        ground_alt_x_span_mm=alt_x_span,
        ground_alt_y_span_mm=alt_y_span,
        explicit_elevations_mm=_extract_elevations_from_md(axis_md),
        use_struct_slab_elev=bool(re.search(r"结构板面.*采用.*结构标高", md)),
        raw_notes=raw_notes,
    )
