"""
animation.py
------------
Synchronized 3D molecular + energy-surface GIF animations for polyalanine (PA)
helix pairs, linking real-space helix configurations (via ``xyzrender``) with
angular heatmaps, sequential radial E(r) profiles, and periodic axial zeta scans.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
import io
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import matplotlib.lines as mlines
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .analysis import (
    build_energy_table,
    extract_energy_minimums,
    extract_zeta_profile,
    get_screw_dir,
)
from .config import INTERACTION_CMAPS, PLOT_PARAMS, REPO_ROOT, get_colors
from .plotting import _draw_zeta_panel

__all__ = [
    "animate_angular_heatmap",
    "animate_ER_profiles",
    "animate_zeta_energy",
]

# ======================================================================
# Constants & view matrices
# ======================================================================

DEFAULT_PA_XYZ = REPO_ROOT / "data" / "PA" / "D_PA19.xyz"
PA_SCREW_STEP_DEG = 20.0
PA_SCREW_PITCH_ANG = 1.4882
PA_RESIDUE_TWIST_DEG = 100.0
PA_UNIT_RESIDUES = 18

BASE_HEIGHT = 440
ZETA_BASE_HEIGHT = 560
BASE_DPI = 150

INTERACTION_ACCENTS = {
    "EP": "#1f5a99",
    "EA": "#2b7a4b",
    "OP": "#6a3d9a",
    "OA": "#c95b1e",
}

# Proper rotation matrices (det = +1 -> preserve D/L chirality in every view)
_VIEW_MATRICES = {
    "side":       np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
    "top":        np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0,  0.0]]),
    "horizontal": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0,  1.0]]),
}

_VIEW_ALIASES = {
    "side": "side",
    "vertical": "side",
    "top": "top",
    "endon": "top",
    "end-on": "top",
    "end_on": "top",
    "horizontal": "horizontal",
    "both": "both",
    "top_side": "both",
    "side_top": "both",
    "all": "both",
}

_FONT_CACHE: dict[tuple[int, bool, bool], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

# ======================================================================
# Internal utilities
# ======================================================================


def _require_xyzrender():
    """Import xyzrender/xyzgraph/networkx lazily with a clear error message."""
    try:
        import networkx as nx
        from xyzgraph import build_graph
        from xyzrender import build_config
        from xyzrender.gif import _fixed_viewport, _render_frames
    except ImportError as exc:
        raise ImportError(
            "chimorse.animation requires 'xyzrender', 'xyzgraph', and 'networkx'. "
            "Install them in your environment (e.g. `pip install xyzrender`)."
        ) from exc
    return nx, build_graph, build_config, _fixed_viewport, _render_frames


# ----------------------------------------------------------------------


def _normalize_interaction(interaction: str) -> str:
    inter = str(interaction).strip().upper()
    if inter not in INTERACTION_ACCENTS:
        raise ValueError(
            f"Invalid interaction {interaction!r}. Expected one of {sorted(INTERACTION_ACCENTS)}."
        )
    return inter


# ----------------------------------------------------------------------


def _normalize_view(view: str) -> str:
    key = str(view).strip().lower()
    if key not in _VIEW_ALIASES:
        raise ValueError(
            f"Invalid view {view!r}. Use 'side' (vertical), 'top' (end-on), or 'both'."
        )
    return _VIEW_ALIASES[key]


# ----------------------------------------------------------------------


def _normalize_res_scale(resolution: float | int, base_height: int = BASE_HEIGHT) -> float:
    val = float(resolution)
    if val <= 0:
        raise ValueError("resolution must be positive")
    # Accept either a scale multiplier (e.g. 1.0, 1.5, 2.0) or target pixel height (e.g. 660)
    return val / float(base_height) if val > 10.0 else val


# ----------------------------------------------------------------------


def _sc(value: float, res_scale: float) -> int:
    return max(1, int(round(value * res_scale)))


# ----------------------------------------------------------------------


def _resolve_cmap(colors, interaction: str):
    if colors is None:
        return get_colors()[interaction]
    if isinstance(colors, Mapping):
        return mpl.pyplot.get_cmap(colors[interaction])
    return mpl.pyplot.get_cmap(colors)


# ----------------------------------------------------------------------


def _resolve_xyz_path(xyz_path: str | Path | None) -> Path:
    path = Path(xyz_path).expanduser() if xyz_path is not None else DEFAULT_PA_XYZ
    if not path.is_file():
        raise FileNotFoundError(
            f"Polyalanine structure file not found at: {path}. "
            "Pass `xyz_path=...` pointing to D_PA19.xyz."
        )
    return path


# ----------------------------------------------------------------------


def _resolve_output_path(
    save: bool | None,
    save_path: str | Path | None,
    default_name: str,
    interaction: str,
) -> Path | None:
    if save is False:
        return None
    if save_path is not None:
        p = Path(save_path).expanduser()
        if p.suffix.lower() == ".gif":
            p.parent.mkdir(parents=True, exist_ok=True)
            return p
        p.mkdir(parents=True, exist_ok=True)
        return p / default_name
    if save is True:
        out_dir = Path("Figures") / "animations" / interaction
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir / default_name
    return None


# ----------------------------------------------------------------------


def _encode_gif_bytes(
    frames: list[Image.Image],
    fps: int = 12,
    durations: list[int] | None = None,
) -> bytes:
    rgb_frames = []
    for fr in frames:
        bg = Image.new("RGB", fr.size, (255, 255, 255))
        bg.paste(fr, mask=fr.split()[3] if fr.mode == "RGBA" else None)
        rgb_frames.append(bg.quantize(colors=256, method=Image.Quantize.FASTOCTREE))

    dur = durations if durations is not None else int(round(1000 / fps))
    buf = io.BytesIO()
    rgb_frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=rgb_frames[1:],
        duration=dur,
        loop=0,
        optimize=True,
        disposal=2,
    )
    return buf.getvalue()


# ----------------------------------------------------------------------


def _finalize_gif(
    frames: list[Image.Image],
    *,
    fps: int,
    durations: list[int] | None = None,
    show: bool,
    out_path: Path | None,
) -> Path | None:
    if not show and out_path is None:
        return None

    gif_bytes = _encode_gif_bytes(frames, fps=fps, durations=durations)

    if out_path is not None:
        out_path.write_bytes(gif_bytes)

    if show:
        try:
            from IPython.display import HTML, display

            b64 = base64.b64encode(gif_bytes).decode("ascii")
            max_w = 980 if (frames and frames[0].width > int(frames[0].height * 2.15)) else 820
            display(
                HTML(
                    f"<img src='data:image/gif;base64,{b64}' "
                    f"style='max-width:{max_w}px;border:1px solid #eee;'/>"
                )
            )
        except ImportError:
            pass

    return out_path


# ======================================================================
# Drawing & typography helpers
# ======================================================================


def _get_font(size: int, bold: bool = False, italic: bool = False):
    key = (size, bold, italic)
    if key not in _FONT_CACHE:
        weight = "bold" if bold else "normal"
        style = "italic" if italic else "normal"
        for family in ("STIXGeneral", "DejaVu Serif", "DejaVu Sans"):
            try:
                font_path = font_manager.findfont(
                    font_manager.FontProperties(family=family, weight=weight, style=style)
                )
                _FONT_CACHE[key] = ImageFont.truetype(font_path, size=size)
                break
            except Exception:
                continue
        else:
            _FONT_CACHE[key] = ImageFont.load_default()
    return _FONT_CACHE[key]


# ----------------------------------------------------------------------


def _draw_rich_text(
    draw: ImageDraw.ImageDraw,
    center_xy: tuple[float, float],
    tokens: list[tuple[str, str]],
    *,
    res_scale: float,
    fill: str = "#222222",
    size: int = 30,
) -> None:
    sz = _sc(size, res_scale)
    fonts = {
        "main": _get_font(sz),
        "bold": _get_font(sz, bold=True),
        "italic": _get_font(sz, italic=True),
        "sub": _get_font(max(8, int(round(sz * 0.68)))),
    }
    widths = [
        draw.textbbox((0, 0), txt, font=fonts[kind])[2]
        - draw.textbbox((0, 0), txt, font=fonts[kind])[0]
        for txt, kind in tokens
    ]
    x, y = center_xy[0] - sum(widths) / 2.0, center_xy[1]
    for (txt, kind), w in zip(tokens, widths):
        dy = sz * 0.24 if kind == "sub" else 0.0
        draw.text((x, y + dy), txt, fill=fill, font=fonts[kind], anchor="lm")
        x += w


# ----------------------------------------------------------------------


def _draw_dashed(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str,
    *,
    res_scale: float,
    width: int = 3,
    dash: float = 12.0,
    gap: float = 9.0,
) -> None:
    w_s = _sc(width, res_scale)
    d_s, g_s = dash * res_scale, gap * res_scale
    dist = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    if dist < 1e-6:
        return
    ux, uy = (p1[0] - p0[0]) / dist, (p1[1] - p0[1]) / dist
    d = 0.0
    while d < dist:
        d_end = min(d + d_s, dist)
        draw.line(
            [(p0[0] + ux * d, p0[1] + uy * d), (p0[0] + ux * d_end, p0[1] + uy * d_end)],
            fill=color,
            width=w_s,
        )
        d += d_s + g_s


# ----------------------------------------------------------------------


def _draw_double_arrow(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str,
    *,
    res_scale: float,
    width: int = 3,
    head: float = 11.0,
) -> None:
    w_s = _sc(width, res_scale)
    h_s = head * res_scale
    dist = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    if dist < 1e-6:
        return
    ux, uy = (p1[0] - p0[0]) / dist, (p1[1] - p0[1]) / dist
    px, py = -uy, ux
    draw.line(
        [(p0[0] + ux * h_s * 0.7, p0[1] + uy * h_s * 0.7), (p1[0] - ux * h_s * 0.7, p1[1] - uy * h_s * 0.7)],
        fill=color,
        width=w_s,
    )
    for (x, y), sgn in ((p0, 1.0), (p1, -1.0)):
        draw.polygon(
            [
                (x, y),
                (x + sgn * ux * h_s + px * h_s * 0.5, y + sgn * uy * h_s + py * h_s * 0.5),
                (x + sgn * ux * h_s - px * h_s * 0.5, y + sgn * uy * h_s - py * h_s * 0.5),
            ],
            fill=color,
        )


# ----------------------------------------------------------------------


def _stamp_marker_dot(
    base_img: Image.Image,
    data_to_px,
    x_val: float,
    y_val: float,
    *,
    res_scale: float,
    glow: bool = False,
) -> Image.Image:
    w, h = base_img.size
    out = base_img.copy()
    ov = Image.new("RGBA", (w * 2, h * 2), (255, 255, 255, 0))
    draw = ImageDraw.Draw(ov)

    px, py = data_to_px(x_val, y_val)
    px2, py2 = px * 2.0, py * 2.0

    if glow:
        rg = _sc(22, res_scale)
        draw.ellipse([px2 - rg, py2 - rg, px2 + rg, py2 + rg], fill=(230, 57, 70, 60))

    r1, r2, r3 = _sc(14, res_scale), _sc(12, res_scale), _sc(9, res_scale)
    draw.ellipse([px2 - r1, py2 - r1, px2 + r1, py2 + r1], fill="#111111")
    draw.ellipse([px2 - r2, py2 - r2, px2 + r2, py2 + r2], fill="white")
    draw.ellipse([px2 - r3, py2 - r3, px2 + r3, py2 + r3], fill="#e63946")

    out.alpha_composite(ov.resize((w, h), Image.Resampling.LANCZOS))
    return out


# ======================================================================
# Polyalanine geometry & molecular rendering helpers
# ======================================================================


def _load_aligned_helix(xyz_path: Path) -> tuple[list[str], np.ndarray]:
    """Load D_PA19.xyz and align its helical axis along +x (preserving chirality)."""
    df = pd.read_csv(xyz_path, skiprows=2, sep=r"\s+", names=["atom", "x", "y", "z"])
    atoms = df["atom"].tolist()
    coords = df[["x", "y", "z"]].to_numpy(dtype=float)
    coords -= coords.mean(axis=0)

    _, _, vt = np.linalg.svd(coords, full_matrices=False)
    if np.linalg.det(vt) < 0:
        vt[-1] *= -1
    helix = coords @ vt.T

    # Orient N-terminus at -x and C-terminus at +x via proper 180° rotation around y
    if helix[0, 0] > helix[-1, 0]:
        helix[:, 0] *= -1
        helix[:, 2] *= -1
    return atoms, helix


# ----------------------------------------------------------------------


def _make_pair_templates(helix_D: np.ndarray, interaction: str) -> tuple[np.ndarray, np.ndarray]:
    """Build (helix1_base, helix2_base) matching EP, EA, OP, or OA chirality and polarity."""
    h1 = helix_D.copy()
    h2 = helix_D.copy()
    if interaction[0] == "O":  # opposite handedness: mirror z -> -z (D -> L)
        h2[:, 2] *= -1
    if interaction[1] == "A":  # antiparallel: proper 180° rotation around y
        h2[:, 0] *= -1
        h2[:, 2] *= -1
    return h1, h2


# ----------------------------------------------------------------------


def _build_disjoint_pair_graph(atoms: list[str], h1: np.ndarray, h2: np.ndarray):
    """Build disjoint molecular graphs so no spurious inter-helix bonds ever form."""
    nx, build_graph, _, _, _ = _require_xyzrender()
    g1 = build_graph(list(zip(atoms, [tuple(p) for p in h1])))
    g2 = build_graph(list(zip(atoms, [tuple(p) for p in h2])))
    g2 = nx.relabel_nodes(g2, {n: n + len(atoms) for n in g2.nodes()})
    return nx.compose(g1, g2)


# ----------------------------------------------------------------------


def _build_periodic_pa_helix(
    atoms_in: list[str],
    helix_in: np.ndarray,
    n_res: int = 3 * PA_UNIT_RESIDUES,
    pitch: float = PA_SCREW_PITCH_ANG,
    twist_deg: float = PA_RESIDUE_TWIST_DEG,
) -> tuple[list[str], np.ndarray]:
    """Tile one interior PA residue with exact screw periodicity (3 translational unit cells)."""
    n_idx = [i for i, a in enumerate(atoms_in) if a == "N"]
    ca = helix_in[np.array(n_idx[1:-1]) + 1]
    A = np.column_stack([2 * ca[:, 1], 2 * ca[:, 2], np.ones(len(ca))])
    cy, cz, _ = np.linalg.lstsq(A, ca[:, 1] ** 2 + ca[:, 2] ** 2, rcond=None)[0]

    mid = len(n_idx) // 2
    i0, i1 = n_idx[mid], n_idx[mid + 1]
    res_atoms = atoms_in[i0:i1]
    res_xyz = helix_in[i0:i1].copy()
    res_xyz[:, 0] -= res_xyz[:, 0].mean()
    res_xyz[:, 1] -= cy
    res_xyz[:, 2] -= cz

    all_atoms: list[str] = []
    all_xyz: list[np.ndarray] = []
    half = (n_res - 1) / 2.0
    for k in range(n_res):
        th = np.deg2rad(k * twist_deg)
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(th), -np.sin(th)], [0.0, np.sin(th), np.cos(th)]])
        all_atoms.extend(res_atoms)
        all_xyz.append((res_xyz @ Rx.T) + np.array([(k - half) * pitch, 0.0, 0.0]))
    return all_atoms, np.vstack(all_xyz)


# ----------------------------------------------------------------------


def _render_pair_frames(
    atoms: list[str],
    h1_base: np.ndarray,
    h2_base: np.ndarray,
    pair_graph,
    scan: pd.DataFrame,
    *,
    view: str,
    canvas_size: int,
    fixed_span: float | None = None,
) -> tuple[list[Image.Image], dict]:
    _, _, build_config, _fixed_viewport, _render_frames = _require_xyzrender()
    M = _VIEW_MATRICES[view]
    symbols = atoms + atoms
    frames = []

    for _, row in scan.iterrows():
        t1, t2 = np.deg2rad(row["phi1"]), np.deg2rad(row["phi2"])
        Rx1 = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(t1), -np.sin(t1)], [0.0, np.sin(t1), np.cos(t1)]])
        Rx2 = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(t2), -np.sin(t2)], [0.0, np.sin(t2), np.cos(t2)]])
        pos1 = (h1_base @ Rx1.T) + np.array([0.0, float(row["r_eq"]), 0.0])
        pos2 = h2_base @ Rx2.T
        frames.append({"symbols": symbols, "positions": np.vstack([pos1, pos2]) @ M.T})

    cfg = _fixed_viewport(frames, 
                          build_config(
                              "default", orient=False, 
                              canvas_size=canvas_size, 
                            #   bond_width=20, atom_scale=4
                              ))
    if fixed_span is not None:
        cfg.fixed_span = float(fixed_span)
        if view == "top":
            cfg.fixed_center = (cfg.fixed_center[0], -1.0)
    elif view == "side":
        cfg.fixed_span *= 1.28
        cfg.fixed_center = (cfg.fixed_center[0], cfg.fixed_center[1] + 0.5)
    elif view == "top":
        cfg.fixed_span *= 1.22
        cfg.fixed_center = (cfg.fixed_center[0], cfg.fixed_center[1] - 0.6)
    else:  # horizontal
        cfg.fixed_span *= 1.18
        cfg.fixed_center = (cfg.fixed_center[0] + 1.2, cfg.fixed_center[1] + 0.3)

    pil_frames = [Image.open(io.BytesIO(b)).convert("RGBA") for b in _render_frames(pair_graph, frames, cfg)]
    all_x = np.concatenate([f["positions"][:, 0] for f in frames])
    vp = {
        "scale": (cfg.canvas_size - 2 * cfg.padding) / cfg.fixed_span,
        "fixed_span": cfg.fixed_span,
        "cx": cfg.fixed_center[0],
        "cy": cfg.fixed_center[1],
        "w": cfg.canvas_size,
        "h": cfg.canvas_size,
        "x_lo": min(float(h1_base[:, 0].min()), float(h2_base[:, 0].min())),
        "x_hi": max(float(h1_base[:, 0].max()), float(h2_base[:, 0].max())),
        "x_screen_lo": float(all_x.min()) - 0.48,
        "x_screen_hi": float(all_x.max()) + 0.48,
        "radius": float(np.sqrt(h1_base[:, 1] ** 2 + h1_base[:, 2] ** 2).max()),
    }
    return pil_frames, vp


# ----------------------------------------------------------------------


def _format_header_tokens(
    interaction: str,
    phi1: float,
    phi2: float,
    e_val: float | None,
    *,
    show_energy: bool = True,
) -> list[tuple[str, str]]:
    tokens = [
        (f"{interaction}   ", "bold"),
        ("φ", "italic"), ("1", "sub"), (f" = {int(round(phi1)):3d}°   ", "main"),
        ("φ", "italic"), ("2", "sub"), (f" = {int(round(phi2)):3d}°", "main"),
    ]
    if show_energy and e_val is not None:
        e_str = f"−{abs(e_val):.2f}" if e_val < 0 else f"+{e_val:.2f}"
        tokens += [("   ", "main"), ("E", "italic"), (f" = {e_str} eV", "main")]
    return tokens


def _crop_panel_x(img: Image.Image, vp: dict, pad_left_px: int, pad_right_px: int) -> Image.Image:
    w, h = img.size
    px_lo = vp["w"] / 2.0 + vp["scale"] * (vp["x_screen_lo"] - vp["cx"])
    px_hi = vp["w"] / 2.0 + vp["scale"] * (vp["x_screen_hi"] - vp["cx"])
    x0 = max(0, int(np.floor(px_lo)) - pad_left_px)
    x1 = min(w, int(np.ceil(px_hi)) + pad_right_px)
    return img.crop((x0, 0, x1, h))


def _add_pair_overlay(
    img: Image.Image,
    *,
    phi1: float,
    phi2: float,
    r_val: float,
    e_val: float | None,
    view: str,
    vp: dict,
    interaction: str,
    res_scale: float,
    color: str,
    r_sub: str | None = "eq",
    show_energy: bool = True,
    show_header: bool = True,
) -> Image.Image:
    w, h = img.size
    out = img.copy()
    ov = Image.new("RGBA", (w * 2, h * 2), (255, 255, 255, 0))
    draw = ImageDraw.Draw(ov)

    def p2(x, y):
        return (
            (vp["w"] / 2.0 + vp["scale"] * (x - vp["cx"])) * 2.0,
            (vp["h"] / 2.0 - vp["scale"] * (y - vp["cy"])) * 2.0,
        )

    r_tokens = (
        [("R", "italic"), (r_sub, "sub"), (f" = {r_val:.2f} Å", "main")]
        if r_sub
        else [("r", "italic"), (f" = {r_val:.2f} Å", "main")]
    )

    if view == "side":
        y_lo, y_hi = vp["x_lo"] - 1.5, vp["x_hi"] + 1.0
        _draw_dashed(draw, p2(0.0, y_lo), p2(0.0, y_hi), "#666666", res_scale=res_scale)
        _draw_dashed(draw, p2(r_val, y_lo), p2(r_val, y_hi), color, res_scale=res_scale)
        a0, a1 = p2(0.0, y_lo - 1.8), p2(r_val, y_lo - 1.8)
        _draw_double_arrow(draw, a0, a1, color, res_scale=res_scale)
        _draw_rich_text(
            draw, ((a0[0] + a1[0]) / 2.0, a0[1] + _sc(34, res_scale)),
            r_tokens, res_scale=res_scale, fill=color, size=32,
        )
    elif view == "top":
        c2, c1 = p2(0.0, 0.0), p2(r_val, 0.0)
        rd, rw = _sc(9, res_scale), _sc(3, res_scale)
        draw.ellipse([c2[0] - rd, c2[1] - rd, c2[0] + rd, c2[1] + rd], fill="#666666", outline="white", width=rw)
        draw.ellipse([c1[0] - rd, c1[1] - rd, c1[0] + rd, c1[1] + rd], fill=color, outline="white", width=rw)
        a0, a1 = p2(0.0, -vp["radius"] - 1.8), p2(r_val, -vp["radius"] - 1.8)
        _draw_dashed(draw, c2, a0, "#666666", res_scale=res_scale, width=2, dash=8, gap=6)
        _draw_dashed(draw, c1, a1, color, res_scale=res_scale, width=2, dash=8, gap=6)
        _draw_double_arrow(draw, a0, a1, color, res_scale=res_scale)
        _draw_rich_text(
            draw, ((a0[0] + a1[0]) / 2.0, a0[1] + _sc(36, res_scale)),
            r_tokens, res_scale=res_scale, fill=color, size=32,
        )
    else:  # horizontal
        x_lo, x_hi = vp["x_lo"] - 1.2, vp["x_hi"] + 2.2
        _draw_dashed(draw, p2(x_lo, 0.0), p2(x_hi, 0.0), "#666666", res_scale=res_scale)
        _draw_dashed(draw, p2(x_lo, r_val), p2(x_hi, r_val), color, res_scale=res_scale)
        ax_x = x_hi - 0.3
        _draw_double_arrow(draw, p2(ax_x, 0.0), p2(ax_x, r_val), color, res_scale=res_scale)
        _, y_bot = p2(0.0, -vp["radius"] - 2.6)
        _draw_rich_text(
            draw, (w, min(2 * h - _sc(42, res_scale), y_bot)),
            r_tokens, res_scale=res_scale, fill=color, size=32,
        )

    if show_header:
        tokens = _format_header_tokens(interaction, phi1, phi2, e_val, show_energy=show_energy)
        _draw_rich_text(draw, (w, _sc(34, res_scale)), tokens, res_scale=res_scale, fill="#222222", size=30)

    out.alpha_composite(ov.resize((w, h), Image.Resampling.LANCZOS))
    return out


# ======================================================================
# 1. Angular heatmap animation
# ======================================================================


def _render_base_heatmap(
    E_full: np.ndarray,
    mode_key: str,
    phi2_fixed: int,
    interaction: str,
    cmap,
    plot_dpi: int,
    *,
    compact: bool = False,
) -> tuple[Image.Image, callable]:
    with mpl.rc_context(PLOT_PARAMS):
        fig_h = BASE_HEIGHT / BASE_DPI
        fig_w = fig_h * (0.87 if compact else 0.92)
        fig = Figure(figsize=(fig_w, fig_h), dpi=plot_dpi, facecolor="white")
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)

        im = ax.imshow(E_full, origin="lower", aspect="equal", cmap=cmap, extent=[0, 360, 0, 360])

        s = get_screw_dir(interaction)
        p1 = np.linspace(0.0, 360.0, 361)
        if mode_key == "phi":
            p2 = np.full_like(p1, float(phi2_fixed % 360))
        elif mode_key == "chi":
            p2 = (-s * p1) % 360.0
        else:  # psi
            p2_min, p1_min = np.unravel_index(np.argmin(E_full), E_full.shape)
            chi_min = (int(p1_min) - s * int(p2_min)) % 360
            p2 = (s * (p1 - chi_min)) % 360.0

        xs, ys = [], []
        for i in range(len(p1)):
            if i > 0 and abs(p2[i] - p2[i - 1]) > 180.0:
                xs.append(np.nan)
                ys.append(np.nan)
            xs.append(p1[i])
            ys.append(p2[i])
        ax.plot(xs, ys, color="white", lw=1.6, ls="--", alpha=0.9, zorder=3)
        ax.plot(xs, ys, color="#111111", lw=0.75, ls="--", alpha=0.7, zorder=4)

        ticks = [0, 120, 240, 360]
        ax.set_xlabel(r"$\varphi_1$ (°)", fontsize=11)
        ax.set_ylabel(r"$\varphi_2$ (°)", fontsize=11)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.tick_params(direction="in", width=0.6, labelsize=9.5, top=True, right=True)
        for sp in ax.spines.values():
            sp.set_linewidth(0.7)
            sp.set_color("#444444")

        cax = make_axes_locatable(ax).append_axes("top", size="5.5%", pad=0.08)
        cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
        cax.xaxis.set_ticks_position("top")
        cbar.ax.tick_params(direction="in", width=0.5, labelsize=8.5)
        cbar.outline.set_linewidth(0.5)
        cbar.outline.set_color("#666666")
        cbar.ax.set_ylabel("E (eV)", rotation=0, ha="right", va="center", labelpad=5, fontsize=9.5)

        fig.subplots_adjust(left=0.18 if compact else 0.20, right=0.96 if compact else 0.95, bottom=0.14, top=0.84)
        fig.canvas.draw()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=plot_dpi, facecolor="white")
        base_img = Image.open(buf).convert("RGBA")
        img_h = base_img.height
        trans = ax.transData

        def data_to_px(x_val, y_val):
            dx, dy = trans.transform((x_val, y_val))
            return float(dx), float(img_h - dy)

        return base_img, data_to_px


# ----------------------------------------------------------------------


def animate_angular_heatmap(
    df: pd.DataFrame,
    interaction: str = "EP",
    *,
    mode: str = "phi",
    phi2: int = 180,
    view: str = "side",
    top_scale: float = 1.0,
    screw_step: float = PA_SCREW_STEP_DEG,
    n_frames: int = 72,
    fps: int = 12,
    resolution: float = 1.5,
    colors=None,
    xyz_path: str | Path | None = None,
    show: bool = True,
    save: bool | None = None,
    save_path: str | Path | None = None,
) -> Path | None:
    """Animate two polyalanine helices synchronized with the E_min(phi1, phi2) heatmap.

    Parameters
    ----------
    df : pandas.DataFrame
        Reference or fitted pair-energy table (``zero_zeta=True``; if ``zeta`` is
        present, ``zeta == 0`` rows are selected automatically).
    interaction : {'EP', 'EA', 'OP', 'OA'}, default 'EP'
        Interaction symmetry class (controls handedness, polarity, and palette).
    mode : {'phi', 'chi', 'psi'}, default 'phi'
        Angular scan trajectory:
        - ``'phi'`` (or ``'phi1'``): Helix 1 rotates ``0° -> 360°`` at fixed ``phi2``.
        - ``'chi'``: Diagonal scan across the energy bands (``psi = 0°``).
        - ``'psi'``: Diagonal scan along the global-minimum valley.
    phi2 : int, default 180
        Fixed azimuthal angle (degrees) of Helix 2 when ``mode='phi'``.
    view : {'side', 'top', 'both', 'horizontal'}, default 'side'
        Camera perspective on the helix pair:
        - ``'side'`` (or ``'vertical'``): vertical side view + heatmap (2 panels).
        - ``'top'`` (or ``'endon'``): end-on top view + heatmap (2 panels).
        - ``'both'``: 3-panel layout (left: top view, middle: side view, right: heatmap).
    top_scale : float, default 1.0
        Relative zoom of the top view compared to the side view when ``view='both'``
        (``1.0`` = exact 1:1 physical Ångström scale; e.g. ``1.2`` zooms top view by 20%).
    screw_step : float, default 20.0
        Helical screw-symmetry step in degrees.
    n_frames : int, default 72
        Number of animation frames per 360° cycle.
    fps : int, default 12
        Playback frame rate.
    resolution : float, default 1.5
        Resolution multiplier (``1.0`` = 440 px, ``1.5`` = 660 px HD, ``2.0`` = 880 px)
        or target pixel height if ``> 10``.
    colors : mapping or colormap, optional
        Custom colormap(s); defaults to ``chimorse.config.get_colors()``.
    xyz_path : path-like, optional
        Path to ``D_PA19.xyz`` (defaults to ``data/PA/D_PA19.xyz``).
    show : bool, default True
        Display the animated GIF inline in Jupyter.
    save : bool, optional
        Explicitly enable/disable saving to disk. When ``None`` (default), saves
        whenever ``save_path`` is provided.
    save_path : path-like, optional
        Output directory (e.g. ``ctx.dir()``) or full ``.gif`` file path.
    """
    inter = _normalize_interaction(interaction)
    view_key = _normalize_view(view)
    mode_raw = str(mode).strip().lower()
    if mode_raw in ("phi", "phi1"):
        mode_key = "phi"
    elif mode_raw in ("chi", "psi"):
        mode_key = mode_raw
    else:
        raise ValueError(f"Invalid mode {mode!r}. Expected 'phi', 'chi', or 'psi'.")

    res_scale = _normalize_res_scale(resolution, BASE_HEIGHT)
    canvas_size = int(round(BASE_HEIGHT * res_scale))
    plot_dpi = int(round(BASE_DPI * res_scale))
    cmap = _resolve_cmap(colors, inter)
    accent = INTERACTION_ACCENTS[inter]

    work = df[df["zeta"] == 0].drop(columns=["zeta"]) if "zeta" in df.columns else df
    df_min = extract_energy_minimums(work, r_max=12, interpolate=False)
    _, E_full = build_energy_table(work, df_min.pivot_table(index="phi2", columns="phi1", values="e"), screw_step)
    _, R_full = build_energy_table(work, df_min.pivot_table(index="phi2", columns="phi1", values="r"), screw_step)

    s = get_screw_dir(inter)
    p1 = np.round(np.linspace(0, 360, n_frames, endpoint=False)).astype(int) % 360
    phi2_mod = int(round(phi2)) % 360
    if mode_key == "phi":
        p2 = np.full_like(p1, phi2_mod)
    elif mode_key == "chi":
        p2 = (-s * p1) % 360
    else:
        p2_min, p1_min = np.unravel_index(np.argmin(E_full), E_full.shape)
        chi_min = (int(p1_min) - s * int(p2_min)) % 360
        p2 = (s * (p1 - chi_min)) % 360

    scan = pd.DataFrame({"phi1": p1, "phi2": p2, "r_eq": R_full[p2, p1], "e_min": E_full[p2, p1]})

    atoms, helix_D = _load_aligned_helix(_resolve_xyz_path(xyz_path))
    h1_base, h2_base = _make_pair_templates(helix_D, inter)
    pair_graph = _build_disjoint_pair_graph(atoms, h1_base, h2_base)

    base_hm, data_to_px = _render_base_heatmap(
        E_full, mode_key, phi2_mod, inter, cmap, plot_dpi, compact=(view_key == "both")
    )
    hm_frames = [
        _stamp_marker_dot(base_hm, data_to_px, row["phi1"], row["phi2"], res_scale=res_scale)
        for _, row in scan.iterrows()
    ]

    combo_frames = []
    if view_key == "both":
        if top_scale <= 0:
            raise ValueError("top_scale must be positive")
        side_frames, side_vp = _render_pair_frames(
            atoms, h1_base, h2_base, pair_graph, scan, view="side", canvas_size=canvas_size
        )
        top_frames, top_vp = _render_pair_frames(
            atoms,
            h1_base,
            h2_base,
            pair_graph,
            scan,
            view="top",
            canvas_size=canvas_size,
            fixed_span=side_vp["fixed_span"] / float(top_scale),
        )
        pad_outer = _sc(12, res_scale)
        pad_inner = _sc(8, res_scale)
        pad_hm = _sc(4, res_scale)

        for i, (_, row) in enumerate(scan.iterrows()):
            top_ov = _add_pair_overlay(
                top_frames[i],
                phi1=row["phi1"],
                phi2=row["phi2"],
                r_val=row["r_eq"],
                e_val=row["e_min"],
                view="top",
                vp=top_vp,
                interaction=inter,
                res_scale=res_scale,
                color=accent,
                show_header=False,
            )
            side_ov = _add_pair_overlay(
                side_frames[i],
                phi1=row["phi1"],
                phi2=row["phi2"],
                r_val=row["r_eq"],
                e_val=row["e_min"],
                view="side",
                vp=side_vp,
                interaction=inter,
                res_scale=res_scale,
                color=accent,
                show_header=False,
            )
            left = _crop_panel_x(top_ov, top_vp, pad_outer, pad_inner)
            mid = _crop_panel_x(side_ov, side_vp, pad_inner, pad_hm)
            right = hm_frames[i]

            mol_w = left.width + mid.width
            total_w = mol_w + right.width
            total_h = max(left.height, mid.height, right.height)
            combo = Image.new("RGBA", (total_w, total_h), "white")
            combo.paste(left, (0, 0))
            combo.paste(mid, (left.width, 0))
            combo.paste(right, (mol_w, 0))

            # Draw one unified header centered above the combined (top + side) molecular panels
            hdr_h2 = _sc(110, res_scale)
            hdr_ov = Image.new("RGBA", (mol_w * 2, hdr_h2), (255, 255, 255, 0))
            hdr_draw = ImageDraw.Draw(hdr_ov)
            tokens = _format_header_tokens(inter, row["phi1"], row["phi2"], row["e_min"], show_energy=True)
            _draw_rich_text(hdr_draw, (mol_w, _sc(34, res_scale)), tokens, res_scale=res_scale, fill="#222222", size=30)
            combo.alpha_composite(hdr_ov.resize((mol_w, hdr_h2 // 2), Image.Resampling.LANCZOS), (0, 0))
            combo_frames.append(combo)
    else:
        mol_frames, vp = _render_pair_frames(
            atoms, h1_base, h2_base, pair_graph, scan, view=view_key, canvas_size=canvas_size
        )
        for i, (_, row) in enumerate(scan.iterrows()):
            left = _add_pair_overlay(
                mol_frames[i],
                phi1=row["phi1"],
                phi2=row["phi2"],
                r_val=row["r_eq"],
                e_val=row["e_min"],
                view=view_key,
                vp=vp,
                interaction=inter,
                res_scale=res_scale,
                color=accent,
            )
            right = hm_frames[i]
            combo = Image.new("RGBA", (left.width + right.width, max(left.height, right.height)), "white")
            combo.paste(left, (0, 0))
            combo.paste(right, (left.width, 0))
            combo_frames.append(combo)

    view_tag = {"side": "vertical", "top": "endon", "both": "top_side", "horizontal": "horizontal"}[view_key]
    mode_tag = f"phi1_phi2_{phi2_mod}" if (mode_key == "phi" and phi2_mod != 180) else ("phi1" if mode_key == "phi" else mode_key)
    default_name = f"{inter}_{mode_tag}_{view_tag}_heatmap.gif"
    out_path = _resolve_output_path(save, save_path, default_name, inter)
    return _finalize_gif(combo_frames, fps=fps, show=show, out_path=out_path)


# ======================================================================
# 2. Sequential radial E(r) profiles animation
# ======================================================================


def _render_base_er_axes(r_min: float, r_max: float, e_min: float, e_max: float, plot_dpi: int):
    with mpl.rc_context(PLOT_PARAMS):
        fig_h = BASE_HEIGHT / BASE_DPI
        fig = Figure(figsize=(fig_h * 1.02, fig_h), dpi=plot_dpi, facecolor="white")
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)

        r_pad = (r_max - r_min) * 0.08
        e_span = e_max - e_min
        ax.set_xlim(r_min - r_pad, r_max + r_pad)
        ax.set_ylim(e_min - e_span * 0.14, e_max + e_span * 0.14)

        ax.axhline(0, color="gray", lw=0.6, ls=":", alpha=0.75, zorder=0)
        ax.set_xlabel("Pair Distance (Å)", fontsize=11)
        ax.set_ylabel("Binding Energy (eV)", fontsize=11)
        ax.tick_params(direction="in", width=0.5, labelsize=9.5, top=True, right=True)
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)
            sp.set_color("#666666")

        fig.subplots_adjust(left=0.21, right=0.95, bottom=0.14, top=0.90)
        fig.canvas.draw()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=plot_dpi, facecolor="white")
        base_img = Image.open(buf).convert("RGBA")
        img_h = base_img.height
        trans = ax.transData

        def data_to_px(r_v, e_v):
            dx, dy = trans.transform((r_v, e_v))
            return float(dx), float(img_h - dy)

        return base_img, data_to_px


# ----------------------------------------------------------------------


def _draw_multi_er_frame(
    base_img: Image.Image,
    data_to_px,
    completed_curves: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int]]],
    active_curve: tuple[np.ndarray, np.ndarray, tuple[int, int, int]] | None,
    *,
    res_scale: float,
) -> Image.Image:
    w, h = base_img.size
    out = base_img.copy()
    ov = Image.new("RGBA", (w * 2, h * 2), (255, 255, 255, 0))
    draw = ImageDraw.Draw(ov)

    w_done, w_act = _sc(4, res_scale), _sc(5, res_scale)
    for r_arr, e_arr, rgb in completed_curves:
        pts = [(data_to_px(rv, ev)[0] * 2.0, data_to_px(rv, ev)[1] * 2.0) for rv, ev in zip(r_arr, e_arr)]
        if len(pts) >= 2:
            draw.line(pts, fill=(*rgb, 185), width=w_done, joint="curve")

    if active_curve is not None:
        r_sub, e_sub, rgb = active_curve
        pts = [(data_to_px(rv, ev)[0] * 2.0, data_to_px(rv, ev)[1] * 2.0) for rv, ev in zip(r_sub, e_sub)]
        if len(pts) >= 2:
            draw.line(pts, fill=(*rgb, 255), width=w_act, joint="curve")
        px2, py2 = pts[-1]
        r1, r2, r3 = _sc(14, res_scale), _sc(12, res_scale), _sc(9, res_scale)
        draw.ellipse([px2 - r1, py2 - r1, px2 + r1, py2 + r1], fill="#111111")
        draw.ellipse([px2 - r2, py2 - r2, px2 + r2, py2 + r2], fill="white")
        draw.ellipse([px2 - r3, py2 - r3, px2 + r3, py2 + r3], fill="#e63946")

    out.alpha_composite(ov.resize((w, h), Image.Resampling.LANCZOS))
    return out


# ----------------------------------------------------------------------


def _normalize_angle_pairs(
    phi1: int | float | Sequence[int | float],
    phi2: int | float | Sequence[int | float],
) -> list[tuple[int, int]]:
    p1_list = [int(round(phi1))] if isinstance(phi1, (int, float, np.number)) else [int(round(x)) for x in phi1]
    if not p1_list:
        raise ValueError("phi1 must contain at least one angle")

    if isinstance(phi2, (int, float, np.number)):
        p2_list = [int(round(phi2))] * len(p1_list)
    else:
        p2_list = [int(round(x)) for x in phi2]
        if len(p2_list) == 1 and len(p1_list) > 1:
            p2_list = p2_list * len(p1_list)
        elif len(p2_list) != len(p1_list):
            raise ValueError(
                f"phi1 ({len(p1_list)} values) and phi2 ({len(p2_list)} values) must have matching lengths"
            )
    return [(a % 360, b % 360) for a, b in zip(p1_list, p2_list)]


# ----------------------------------------------------------------------


def animate_ER_profiles(
    df: pd.DataFrame,
    interaction: str = "EP",
    *,
    phi1: int | float | Sequence[int | float] = (0, 30, 60, 90, 165),
    phi2: int | float | Sequence[int | float] = 0,
    screw_step: float = PA_SCREW_STEP_DEG,
    sweep_frames: int = 32,
    trans_frames: int = 6,
    fps: int = 12,
    resolution: float = 1.5,
    xyz_path: str | Path | None = None,
    show: bool = True,
    save: bool | None = None,
    save_path: str | Path | None = None,
) -> Path | None:
    """Animate vertical polyalanine helices sweeping r while building persistent E(r) profiles.

    Parameters
    ----------
    df : pandas.DataFrame
        Pair-energy table (``zero_zeta=True``; if ``zeta`` is present, ``zeta == 0``
        rows are selected automatically).
    interaction : {'EP', 'EA', 'OP', 'OA'}, default 'EP'
        Interaction symmetry class.
    phi1 : number or sequence of numbers, default (0, 30, 60, 90, 165)
        Azimuthal angle(s) of Helix 1 (degrees), one per E(r) curve.
    phi2 : number or sequence of numbers, default 0
        Azimuthal angle(s) of Helix 2 (degrees); a scalar is broadcast across ``phi1``.
    screw_step : float, default 20.0
        Helical screw step (degrees), used to fold ``phi2 >= screw_step`` onto the
        stored reference grid.
    sweep_frames : int, default 32
        Number of radial steps per E(r) curve.
    trans_frames : int, default 6
        Number of smooth transition frames between consecutive orientations.
    fps : int, default 12
        Playback frame rate.
    resolution : float, default 1.5
        Resolution multiplier (``1.0``, ``1.5``, ``2.0``) or target pixel height.
    xyz_path : path-like, optional
        Path to ``D_PA19.xyz`` (defaults to ``data/PA/D_PA19.xyz``).
    show : bool, default True
        Display the animated GIF inline in Jupyter.
    save : bool, optional
        Explicitly enable/disable saving to disk.
    save_path : path-like, optional
        Output directory (e.g. ``ctx.dir()``) or full ``.gif`` file path.
    """
    inter = _normalize_interaction(interaction)
    configs = _normalize_angle_pairs(phi1, phi2)
    res_scale = _normalize_res_scale(resolution, BASE_HEIGHT)
    canvas_size = int(round(BASE_HEIGHT * res_scale))
    plot_dpi = int(round(BASE_DPI * res_scale))

    work = df[df["zeta"] == 0].drop(columns=["zeta"]) if "zeta" in df.columns else df
    s_dir = get_screw_dir(inter)
    step_int = int(round(screw_step))

    pal = mpl.pyplot.get_cmap(INTERACTION_CMAPS[inter])
    shades = np.linspace(0.88, 0.42, len(configs)) if len(configs) > 1 else np.array([0.78])
    curve_colors = [tuple(int(round(c * 255)) for c in pal(v)[:3]) for v in shades]

    curves = []
    for (p1, p2), rgb in zip(configs, curve_colors):
        k_shift = p2 // step_int if step_int > 0 else 0
        p2_eff = p2 % step_int if step_int > 0 else p2
        p1_eff = (p1 - s_dir * k_shift * step_int) % 360
        sub = work[(work["phi1"] == p1_eff) & (work["phi2"] == p2_eff)].sort_values("r")
        if sub.empty:
            raise ValueError(
                f"No E(r) profile found in dataframe for (phi1={p1}, phi2={p2}) "
                f"[reduced to ({p1_eff}, {p2_eff})]."
            )
        r_g = np.linspace(float(sub["r"].min()), float(sub["r"].max()), sweep_frames)
        e_g = np.interp(r_g, sub["r"].to_numpy(dtype=float), sub["e"].to_numpy(dtype=float))
        curves.append({"phi1": p1, "phi2": p2, "r": r_g, "e": e_g, "rgb": rgb})

    frame_ms = int(round(1000 / fps))
    timeline, durations = [], []
    for k, c in enumerate(curves):
        if k > 0 and trans_frames > 0:
            prev = curves[k - 1]
            for t in np.linspace(0.0, 1.0, trans_frames + 2)[1:-1]:
                timeline.append({
                    "kind": "transition",
                    "k": k,
                    "phi1": prev["phi1"] + t * (c["phi1"] - prev["phi1"]),
                    "phi2": prev["phi2"] + t * (c["phi2"] - prev["phi2"]),
                    "r_eq": prev["r"][-1] + t * (c["r"][0] - prev["r"][-1]),
                    "e_min": None,
                    "step": None,
                })
                durations.append(frame_ms)
        for s in range(sweep_frames):
            timeline.append({
                "kind": "sweep",
                "k": k,
                "phi1": float(c["phi1"]),
                "phi2": float(c["phi2"]),
                "r_eq": float(c["r"][s]),
                "e_min": float(c["e"][s]),
                "step": s,
            })
            durations.append(350 if (s == sweep_frames - 1 and k < len(curves) - 1) else frame_ms)

    last = curves[-1]
    timeline.append({
        "kind": "final",
        "k": len(curves) - 1,
        "phi1": float(last["phi1"]),
        "phi2": float(last["phi2"]),
        "r_eq": float(last["r"][-1]),
        "e_min": float(last["e"][-1]),
        "step": sweep_frames - 1,
    })
    durations.append(1400)

    atoms, helix_D = _load_aligned_helix(_resolve_xyz_path(xyz_path))
    h1_base, h2_base = _make_pair_templates(helix_D, inter)
    pair_graph = _build_disjoint_pair_graph(atoms, h1_base, h2_base)

    mol_frames, vp = _render_pair_frames(
        atoms, h1_base, h2_base, pair_graph, pd.DataFrame(timeline), view="side", canvas_size=canvas_size
    )
    base_er, er_d2p = _render_base_er_axes(
        min(float(c["r"].min()) for c in curves),
        max(float(c["r"].max()) for c in curves),
        min(float(c["e"].min()) for c in curves),
        max(float(c["e"].max()) for c in curves),
        plot_dpi,
    )

    combo_frames = []
    for i, item in enumerate(timeline):
        k = item["k"]
        c = curves[k]
        done = [(curves[j]["r"], curves[j]["e"], curves[j]["rgb"]) for j in range(k)]

        if item["kind"] == "transition":
            left = _add_pair_overlay(
                mol_frames[i],
                phi1=item["phi1"],
                phi2=item["phi2"],
                r_val=item["r_eq"],
                e_val=None,
                view="side",
                vp=vp,
                interaction=inter,
                res_scale=res_scale,
                color="#666666",
                r_sub=None,
                show_energy=False,
            )
            right = _draw_multi_er_frame(base_er, er_d2p, done, None, res_scale=res_scale)
        elif item["kind"] == "final":
            col_hex = "#{:02x}{:02x}{:02x}".format(*c["rgb"])
            left = _add_pair_overlay(
                mol_frames[i],
                phi1=item["phi1"],
                phi2=item["phi2"],
                r_val=item["r_eq"],
                e_val=item["e_min"],
                view="side",
                vp=vp,
                interaction=inter,
                res_scale=res_scale,
                color=col_hex,
                r_sub=None,
                show_energy=True,
            )
            right = _draw_multi_er_frame(
                base_er, er_d2p, done + [(c["r"], c["e"], c["rgb"])], None, res_scale=res_scale
            )
        else:
            s = item["step"]
            col_hex = "#{:02x}{:02x}{:02x}".format(*c["rgb"])
            left = _add_pair_overlay(
                mol_frames[i],
                phi1=item["phi1"],
                phi2=item["phi2"],
                r_val=item["r_eq"],
                e_val=item["e_min"],
                view="side",
                vp=vp,
                interaction=inter,
                res_scale=res_scale,
                color=col_hex,
                r_sub=None,
                show_energy=True,
            )
            right = _draw_multi_er_frame(
                base_er, er_d2p, done, (c["r"][: s + 1], c["e"][: s + 1], c["rgb"]), res_scale=res_scale
            )

        combo = Image.new("RGBA", (left.width + right.width, max(left.height, right.height)), "white")
        combo.paste(left, (0, 0))
        combo.paste(right, (left.width, 0))
        combo_frames.append(combo)

    default_name = f"{inter}_ER_{len(configs)}configs_vertical.gif"
    out_path = _resolve_output_path(save, save_path, default_name, inter)
    return _finalize_gif(combo_frames, fps=fps, durations=durations, show=show, out_path=out_path)


# ======================================================================
# 3. Periodic axial height-shift (zeta) animation
# ======================================================================


def _mask_periodic_window(
    img: Image.Image,
    vp: dict,
    *,
    y_half: float,
    res_scale: float,
    fade_px: float = 34.0,
) -> Image.Image:
    arr = np.array(img, dtype=np.float32)
    py_top = vp["h"] / 2.0 - vp["scale"] * (y_half - vp["cy"])
    py_bot = vp["h"] / 2.0 - vp["scale"] * (-y_half - vp["cy"])
    fade = fade_px * res_scale
    ys = np.arange(img.height, dtype=np.float32)
    mask = (np.clip((ys - py_top) / fade, 0.0, 1.0) * np.clip((py_bot - ys) / fade, 0.0, 1.0))[:, None, None]
    arr[:, :, :3] = arr[:, :, :3] * mask + 255.0 * (1.0 - mask)
    arr[:, :, 3] = 255.0
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


# ----------------------------------------------------------------------


def _add_zeta_overlay(
    img: Image.Image,
    row: pd.Series,
    vp: dict,
    *,
    z_period: float,
    interaction: str,
    accent: str,
    res_scale: float,
    y_half: float = 16.0,
) -> Image.Image:
    w, h = img.size
    out = _mask_periodic_window(img, vp, y_half=y_half, res_scale=res_scale)
    ov = Image.new("RGBA", (w * 2, h * 2), (255, 255, 255, 0))
    draw = ImageDraw.Draw(ov)

    def p2(x, y):
        return (
            (vp["w"] / 2.0 + vp["scale"] * (x - vp["cx"])) * 2.0,
            (vp["h"] / 2.0 - vp["scale"] * (y - vp["cy"])) * 2.0,
        )

    r_val, z_val, e_val = float(row["r"]), float(row["zeta_total"]), float(row["e"])

    _draw_dashed(draw, p2(0.0, -y_half + 0.3), p2(0.0, y_half - 0.3), "#666666", res_scale=res_scale)
    _draw_dashed(draw, p2(r_val, -y_half + 0.3), p2(r_val, y_half - 0.3), accent, res_scale=res_scale)

    a0, a1 = p2(0.0, -y_half - 1.8), p2(r_val, -y_half - 1.8)
    _draw_double_arrow(draw, a0, a1, accent, res_scale=res_scale)
    _draw_rich_text(
        draw, ((a0[0] + a1[0]) / 2.0, a0[1] + _sc(36, res_scale)),
        [("r", "italic"), (f" = {r_val:.2f} Å", "main")],
        res_scale=res_scale, fill=accent, size=34,
    )

    y0_bar = -y_half + 2.2
    y1_bar = y0_bar + (z_val / z_period) * (2.0 * y_half - 4.4)
    x_bar = r_val + 6.0
    p_base, p_curr = p2(x_bar, y0_bar), p2(x_bar, y1_bar)
    _draw_dashed(draw, p2(r_val, y0_bar), p_base, "#999999", res_scale=res_scale, width=2, dash=6, gap=5)
    head_s = 11.0 * res_scale
    if abs(p_base[1] - p_curr[1]) > head_s * 1.3:
        draw.line([p_base, p_curr], fill=accent, width=_sc(3, res_scale))
        x1, y1 = p_curr
        draw.polygon([(x1, y1), (x1 - head_s * 0.5, y1 + head_s), (x1 + head_s * 0.5, y1 + head_s)], fill=accent)
    _draw_rich_text(
        draw, (p_base[0] + _sc(42, res_scale), (p_base[1] + p_curr[1]) / 2.0),
        [("ζ", "italic")], res_scale=res_scale, fill=accent, size=32,
    )

    e_str = f"−{abs(e_val):.2f}" if e_val < 0 else f"+{e_val:.2f}"
    _draw_rich_text(
        draw,
        (w, _sc(42, res_scale)),
        [
            (f"{interaction}   ", "bold"),
            ("ζ", "italic"), (f" = {z_val:5.2f} Å   ", "main"),
            ("E", "italic"), (f" = {e_str} eV", "main"),
        ],
        res_scale=res_scale,
        fill="#222222",
        size=32,
    )
    out.alpha_composite(ov.resize((w, h), Image.Resampling.LANCZOS))
    crop_x = int(w * 0.12)
    return out.crop((crop_x, 0, w - crop_x, h))


# ----------------------------------------------------------------------


def _render_base_zeta_panel(
    df_z: pd.DataFrame,
    interaction: str,
    phi1: float,
    phi2: float,
    cmap_obj,
    plot_dpi: int,
    *,
    show_best: bool = False,
):
    with mpl.rc_context(PLOT_PARAMS):
        fig_h = ZETA_BASE_HEIGHT / BASE_DPI
        fig = Figure(figsize=(fig_h * 0.80, fig_h), dpi=plot_dpi, facecolor="white")
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)

        norm, zeta_step = _draw_zeta_panel(
            ax,
            df_z,
            interaction=interaction,
            phi1=phi1,
            phi2=phi2,
            cmap=cmap_obj,
            show_zeta_labels=True,
        )

        if not show_best and len(ax.collections) > 1:
            ax.collections[1].set_visible(False)
            leg_circle = mlines.Line2D(
                [0], [0], marker="o", color="w",
                markerfacecolor=cmap_obj(0.75), markersize=6,
                markeredgecolor="k", markeredgewidth=0.4, linewidth=0,
                label=fr"$\varphi_1={phi1:g}°, \varphi_2={phi2:g}°$",
            )
            ax.legend(
                handles=[leg_circle],
                loc="upper right",
                frameon=True,
                framealpha=0.9,
                edgecolor="none",
                fontsize=8.5,
                borderpad=0.3,
            )
            ax.get_legend().set_zorder(30)

        ax.set_ylabel(fr"Height Displacement $\zeta$ ($L_{{E}}$ = {zeta_step:.2f} Å)", labelpad=20, fontsize=10.5)
        ax.set_xlabel("Pair Distance (Å)", fontsize=10.5)

        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap_obj)
        sm.set_array([])
        cax = make_axes_locatable(ax).append_axes("top", size="3.5%", pad=0.10)
        cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cax.xaxis.set_ticks_position("top")
        cbar.ax.tick_params(direction="in", width=0.5, labelsize=9.0)
        cbar.outline.set_linewidth(0.5)
        cbar.outline.set_color("gray")
        cbar.ax.set_ylabel("E (eV)", rotation=0, ha="right", va="center", labelpad=5, fontsize=9.5)

        fig.subplots_adjust(left=0.25, right=0.95, bottom=0.12, top=0.87)
        fig.canvas.draw()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=plot_dpi, facecolor="white")
        base_img = Image.open(buf).convert("RGBA")
        img_h = base_img.height
        trans = ax.transData

        def data_to_px(r_v, z_v):
            dx, dy = trans.transform((r_v, z_v))
            return float(dx), float(img_h - dy)

        return base_img, data_to_px


# ----------------------------------------------------------------------


def animate_zeta_energy(
    df_z: pd.DataFrame,
    interaction: str = "EP",
    *,
    phi1: float = 0.0,
    phi2: float = 0.0,
    stride: int = 3,
    show_best: bool = False,
    fps: int = 12,
    resolution: float = 1.5,
    colors=None,
    xyz_path: str | Path | None = None,
    show: bool = True,
    save: bool | None = None,
    save_path: str | Path | None = None,
) -> Path | None:
    """Animate two periodic vertical polyalanine helices shifting along zeta and breathing in r.

    Parameters
    ----------
    df_z : pandas.DataFrame
        Full pair-energy table including ``zeta`` (loaded with ``zero_zeta=False``).
    interaction : {'EP', 'EA', 'OP', 'OA'}, default 'EP'
        Interaction symmetry class.
    phi1, phi2 : float, default 0.0
        Fixed azimuthal orientation angles (degrees) for the zeta profile.
    stride : int, default 3
        Frame subsampling stride along the extracted zeta profile.
    show_best : bool, default False
        Whether to show the global ``r_best`` triangles alongside the single-orientation
        circles on the right panel.
    fps : int, default 12
        Playback frame rate.
    resolution : float, default 1.5
        Resolution multiplier (``1.0``, ``1.5``, ``2.0``) or target pixel height.
    colors : mapping or colormap, optional
        Custom colormap(s); defaults to ``chimorse.config.get_colors()``.
    xyz_path : path-like, optional
        Path to ``D_PA19.xyz`` (defaults to ``data/PA/D_PA19.xyz``).
    show : bool, default True
        Display the animated GIF inline in Jupyter.
    save : bool, optional
        Explicitly enable/disable saving to disk.
    save_path : path-like, optional
        Output directory (e.g. ``ctx_z.dir()``) or full ``.gif`` file path.
    """
    if "zeta" not in df_z.columns:
        raise ValueError(
            "animate_zeta_energy requires a 'zeta' column (load data with zero_zeta=False)."
        )
    if stride < 1:
        raise ValueError("stride must be >= 1")

    _, _, build_config, _, _render_frames = _require_xyzrender()

    inter = _normalize_interaction(interaction)
    res_scale = _normalize_res_scale(resolution, ZETA_BASE_HEIGHT)
    zeta_height = int(round(ZETA_BASE_HEIGHT * res_scale))
    plot_dpi = int(round(BASE_DPI * res_scale))
    cmap = _resolve_cmap(colors, inter)
    accent = INTERACTION_ACCENTS[inter]

    traj_df, _ = extract_zeta_profile(df_z, phi1=phi1, phi2=phi2)
    if traj_df.empty:
        raise ValueError(f"No zeta profile data found for {inter} at phi1={phi1}, phi2={phi2}.")
    traj_scan = traj_df.iloc[::stride].reset_index(drop=True)
    z_period = PA_UNIT_RESIDUES * PA_SCREW_PITCH_ANG

    atoms, helix_D = _load_aligned_helix(_resolve_xyz_path(xyz_path))
    p_atoms, p_helix_D = _build_periodic_pa_helix(atoms, helix_D)
    h1_p, h2_p = _make_pair_templates(p_helix_D, inter)
    p_graph = _build_disjoint_pair_graph(p_atoms, h1_p, h2_p)

    M_vert = _VIEW_MATRICES["side"]
    t1, t2 = np.deg2rad(phi1), np.deg2rad(phi2)
    h1_rot = h1_p @ np.array([[1.0, 0.0, 0.0], [0.0, np.cos(t1), -np.sin(t1)], [0.0, np.sin(t1), np.cos(t1)]]).T
    h2_rot = h2_p @ np.array([[1.0, 0.0, 0.0], [0.0, np.cos(t2), -np.sin(t2)], [0.0, np.sin(t2), np.cos(t2)]]).T

    p_symbols = p_atoms + p_atoms
    z_frames = []
    for _, row in traj_scan.iterrows():
        z_shift = float(row["zeta_total"]) - z_period / 2.0
        pos = np.vstack([h1_rot + [z_shift, float(row["r"]), 0.0], h2_rot]) @ M_vert.T
        z_frames.append({"symbols": p_symbols, "positions": pos})

    r_mid = 0.5 * (float(traj_scan["r"].min()) + float(traj_scan["r"].max()))
    z_cfg = build_config("default", orient=False, 
                         canvas_size=zeta_height, 
                        #  bond_width=20, atom_scale=4
                         )
    z_cfg.auto_orient = False
    z_cfg.fixed_span = 45.0
    z_cfg.fixed_center = (r_mid / 2.0 + 1.4, 0.4)

    z_mol_frames = [Image.open(io.BytesIO(b)).convert("RGBA") for b in _render_frames(p_graph, z_frames, z_cfg)]
    z_vp = {
        "scale": (z_cfg.canvas_size - 2 * z_cfg.padding) / z_cfg.fixed_span,
        "cx": z_cfg.fixed_center[0],
        "cy": z_cfg.fixed_center[1],
        "w": z_cfg.canvas_size,
        "h": z_cfg.canvas_size,
    }

    base_z, z_d2p = _render_base_zeta_panel(
        df_z, inter, phi1, phi2, cmap, plot_dpi, show_best=show_best
    )

    combo_frames = []
    for i, (_, row) in enumerate(traj_scan.iterrows()):
        left = _add_zeta_overlay(
            z_mol_frames[i], row, z_vp, z_period=z_period, interaction=inter, accent=accent, res_scale=res_scale
        )
        right = _stamp_marker_dot(
            base_z, z_d2p, float(row["r"]), float(row["zeta_total"]), res_scale=res_scale, glow=True
        )
        combo = Image.new("RGBA", (left.width + right.width, max(left.height, right.height)), "white")
        combo.paste(left, (0, 0))
        combo.paste(right, (left.width, 0))
        combo_frames.append(combo)

    default_name = f"{inter}_zeta_phi1_{int(round(phi1))}_phi2_{int(round(phi2))}_vertical.gif"
    out_path = _resolve_output_path(save, save_path, default_name, inter)
    return _finalize_gif(combo_frames, fps=fps, show=show, out_path=out_path)
