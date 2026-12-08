"""figkit -- standalone helpers for compact, publication-grade multi-panel matplotlib figures
(rc + type scale, palette, square panels, alignment, letters, legends, common panel types,
save).  No project imports.

    import figkit as fk
    with fk.style():
        fig = plt.figure(figsize=(fk.WIDTH['double'], 2.4))
        ...
        fk.finalize(fig, letters=[(axA, 'A'), (axB, 'B')])
        fk.save(fig, 'figs/publication/Figure7')
"""
import contextlib
import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

# ---------------------------------------------------------------- type scale / rc
BASE_RC = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'Nimbus Sans', 'DejaVu Sans'],
    'mathtext.fontset': 'stixsans',
    'legend.frameon': False,
    'axes.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': False,
    'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'xtick.major.size': 3, 'ytick.major.size': 3,
    'xtick.direction': 'out', 'ytick.direction': 'out',
    'lines.linewidth': 1.2,
    'figure.dpi': 120,
    'savefig.dpi': 600,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
}
TYPE = {   # the ONE type scale, font sizes (pt) at FINAL print size
    'font.size': 10, 'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'legend.fontsize': 9,
}
LETTER = dict(fontsize=12.5, fontweight='bold', va='top')
NOTE_FS = 8.5          # in-panel annotations; never below MIN_FS
MIN_FS = 6.0           # smallest legible text at print size
WIDTH = {'single': 3.5, 'onehalf': 5.5, 'double': 7.2}   # inches

# ---------------------------------------------------------------- colours
OKABE = {'black': '#000000', 'orange': '#E69F00', 'sky': '#56B4E9', 'green': '#009E73',
         'yellow': '#F0E442', 'blue': '#0072B2', 'vermillion': '#D55E00',
         'purple': '#CC79A7', 'gray': '#999999'}
CYCLE = [OKABE[k] for k in ('blue', 'vermillion', 'green', 'orange', 'purple', 'sky')]
# semantic colours: fix ONE dict per project (condition -> colour) and reuse it in every
# figure; e.g. {'control': '#000000', 'treated': OKABE['vermillion'], ...}
SEMANTIC = {}
REF_GREY = '0.35'      # reference lines / their labels (f_target, chance, 0)
BAND_GREY = dict(color='k', alpha=0.06, lw=0, zorder=0)   # shaded phase (pre-training)


@contextlib.contextmanager
def style(**extra):
    rc = {**BASE_RC, **TYPE, 'axes.prop_cycle': plt.cycler(color=CYCLE), **extra}
    with plt.rc_context(rc):
        yield


def despine(ax, left=False, bottom=False):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if left:
        ax.spines['left'].set_visible(False); ax.set_yticks([])
    if bottom:
        ax.spines['bottom'].set_visible(False); ax.set_xticks([])


# ---------------------------------------------------------------- geometry
def _rend(fig):
    fig.canvas.draw()
    return fig.canvas.get_renderer(), fig.transFigure.inverted()


def tight_fig(fig, ax):
    """An axes' full extent (ticks, labels, title) in figure fractions."""
    r, inv = _rend(fig)
    return ax.get_tightbbox(r).transformed(inv)


def square(fig, axes, side_in=None, ref=None, anchor='top'):
    """Make `axes` the same square (inches `side_in`, or `ref`'s box) keeping each top
    (anchor='top') or centre.  Use instead of set_box_aspect when panels must also match
    in SIZE across a row -- box_aspect alone squares each panel inside its own cell."""
    fw, fh = fig.get_size_inches()
    if side_in is None:
        p = ref.get_position()
        side_in = min(p.width * fw, p.height * fh)
    w, h = side_in / fw, side_in / fh
    for a in axes:
        a.set_box_aspect(None)
        a.set_aspect('auto')                  # imshow's 'equal' would re-shrink the box
        p = a.get_position(original=True)     # the cell, not an aspect-shrunk active box
        x0 = p.x0 + (p.width - w) / 2
        y0 = p.y1 - h if anchor == 'top' else p.y0 + (p.height - h) / 2
        a.set_position([x0, y0, w, h])


def match_boxes(axes, ref, align='center'):
    """Give `axes` ref's width/height (e.g. a colourbar-shrunk panel), tops kept."""
    pb = ref.get_position()
    for a in axes:
        p = a.get_position()
        x0 = pb.x0 if align == 'left' else p.x0 + p.width / 2 - pb.width / 2
        a.set_position([x0, p.y1 - pb.height, pb.width, pb.height])


def align(axes, edge='top', to=None):
    """Snap one edge ('top'|'bottom'|'left'|'right') of every axes to `to` (fig frac) or to
    the first axes' edge.  Sizes are kept, so this moves, never stretches."""
    pos = [a.get_position() for a in axes]
    get = {'top': lambda p: p.y1, 'bottom': lambda p: p.y0,
           'left': lambda p: p.x0, 'right': lambda p: p.x1}[edge]
    v = get(pos[0]) if to is None else to
    for a, p in zip(axes, pos):
        dx = v - get(p) if edge in ('left', 'right') else 0
        dy = v - get(p) if edge in ('top', 'bottom') else 0
        a.set_position([p.x0 + dx, p.y0 + dy, p.width, p.height])


def distribute(fig, axes, x0, x1, gap=None):
    """Spread a row of axes between fig-fractions x0..x1 with EQUAL tight-bbox gaps (so
    y-label widths do not make the spacing look uneven).  Widths are kept."""
    r, inv = _rend(fig)
    tb = [a.get_tightbbox(r).transformed(inv) for a in axes]
    pos = [a.get_position() for a in axes]
    lpad = [p.x0 - b.x0 for p, b in zip(pos, tb)]           # label space left of each frame
    full = [b.width for b in tb]
    g = (x1 - x0 - sum(full)) / max(len(axes) - 1, 1) if gap is None else gap
    x = x0
    for a, p, l, w in zip(axes, pos, lpad, full):
        a.set_position([x + l, p.y0, p.width, p.height])
        x += w + g


def attach_strip(fig, ax, width_in=0.48, gap_in=0.2, sharey=True):
    """A narrow summary strip (end-point dots, paired lines) glued to `ax`'s right side, same
    height and y range.  Returns the new axes (no y labels, no left spine)."""
    fw, _ = fig.get_size_inches()
    p = ax.get_position()
    s = fig.add_axes([p.x1 + gap_in / fw, p.y0, width_in / fw, p.height],
                     sharey=ax if sharey else None)
    s.tick_params(axis='y', left=False, labelleft=False)
    s.spines['left'].set_visible(False)
    despine(s)
    return s


def cbar_right(fig, ax, mappable, label, gap_in=0.06, width_in=0.08, **kw):
    """Slim colourbar exactly as tall as `ax`, ticks small, no outline."""
    fw, _ = fig.get_size_inches()
    p = ax.get_position()
    cax = fig.add_axes([p.x1 + gap_in / fw, p.y0, width_in / fw, p.height])
    cb = fig.colorbar(mappable, cax=cax, **kw)
    cb.set_label(label, labelpad=2)
    cb.ax.tick_params(labelsize=plt.rcParams['ytick.labelsize'] - 1, length=2)
    cb.ax.minorticks_off(); cb.outline.set_visible(False)
    try:
        cb.solids.set_alpha(1.0)
    except AttributeError:
        pass
    return cb


def ax_in(fig, x, y, w, h, **kw):
    """Axes placed in INCHES with y measured from the TOP of the figure -- the easiest way to
    hand-build an irregular layout (stacked traces, 3-D/polar panels, insets).  kw -> add_axes
    (projection='3d'|'polar', sharex=...)."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes([x / fw, 1 - (y + h) / fh, w / fw, h / fh], **kw)


def grid(fig, rows, side, x0=0.02, x1=0.99, top_in=0.12, vgap_in=0.62, cbars=None):
    """Rows of SQUARE panels (`side` in) whose columns align across rows, with equal visual
    gaps between columns (per-column label widths and colourbars measured from the drawn
    figure).  rows = [[ax, ...], ...]; cbars = {(row, col): (mappable, label, ticks)} adds a
    slim colourbar right of that panel and reserves its real width.  Returns the colourbars.
    Draw ALL content before calling.  Prints a warning when the columns do not fit."""
    cbars = cbars or {}
    extra = {}
    if cbars:                                    # dry run: measure each colourbar's overhang
        _grid_place(fig, rows, side, x0, x1, top_in, vgap_in, {})
        r, inv = _rend(fig)
        for (i, j), (m, lab, t) in cbars.items():
            a = rows[i][j]; cb = cbar_right(fig, a, m, lab, ticks=t)
            extra[(i, j)] = (cb.ax.get_tightbbox(r).transformed(inv).x1
                             - a.get_position().x1) * fig.get_size_inches()[0] + 0.05
            cb.remove()
    _grid_place(fig, rows, side, x0, x1, top_in, vgap_in, extra)
    return [cbar_right(fig, rows[i][j], m, lab, ticks=t) for (i, j), (m, lab, t) in cbars.items()]


def _grid_place(fig, rows, side, x0, x1, top_in, vgap_in, extra):
    fw, fh = fig.get_size_inches()
    ncol = max(len(r) for r in rows)
    for i, row in enumerate(rows):
        y = 1 - (top_in + side + i * (side + vgap_in)) / fh
        for a in row:
            a.set_position([0, y, side / fw, side / fh])
    r, inv = _rend(fig)
    lpad, rpad = [0] * ncol, [0] * ncol
    for i, row in enumerate(rows):
        for j, a in enumerate(row):
            tb, p = a.get_tightbbox(r).transformed(inv), a.get_position()
            lpad[j] = max(lpad[j], p.x0 - tb.x0)
            rpad[j] = max(rpad[j], tb.x1 - p.x1 + extra.get((i, j), 0) / fw)
    w = side / fw
    g = (x1 - x0 - sum(lpad) - sum(rpad) - ncol * w) / max(ncol - 1, 1)
    if g < 0.12 / fw:
        print(f'figkit.grid: columns do not fit (gap {g * fw:.2f} in) -> smaller side, fewer '
              f'columns, or put colourbar panels in the same column')
    x = x0
    for j in range(ncol):
        for row in rows:
            if j < len(row):
                p = row[j].get_position(); row[j].set_position([x + lpad[j], p.y0, w, p.height])
        x += lpad[j] + w + rpad[j] + g


def marginals(fig, ax, size_in=0.24, gap_in=0.04):
    """Top + right marginal axes glued to `ax` (joint plot).  Returns (top, right): shared
    x / y, no spines toward the data, tick labels off."""
    fw, fh = fig.get_size_inches()
    p = ax.get_position()
    top = fig.add_axes([p.x0, p.y1 + gap_in / fh, p.width, size_in / fh], sharex=ax)
    right = fig.add_axes([p.x1 + gap_in / fw, p.y0, size_in / fw, p.height], sharey=ax)
    for a in (top, right):
        for s in a.spines.values():
            s.set_visible(False)
        a.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    return top, right


def ridgeline(ax, xs, curves, labels, cmap='viridis', height=1.7, header=None):
    """Joy plot: curves (list of y arrays on grid xs, top row first) offset by 1, filled with a
    sequential colour per row and a white edge so overlaps stay readable.  Row labels on the
    y axis; `header` (e.g. 'Gain') goes above them instead of a rotated y label."""
    cm = plt.get_cmap(cmap); n = len(curves)
    for k, y in enumerate(curves):
        y = np.asarray(y, float); y = y / np.nanmax(y) * height; base = n - 1 - k
        c = cm(0.1 + 0.8 * k / max(n - 1, 1))
        ax.fill_between(xs, base, base + y, color=c, alpha=0.9, lw=0, zorder=2 * k)
        ax.plot(xs, base + y, color='w', lw=0.8, zorder=2 * k + 1)
    ax.set_yticks(np.arange(n)[::-1], labels); ax.set_ylim(-0.1, n - 1 + height + 0.1)
    ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False); despine(ax)
    if header:
        ax.text(-0.03, 1.0, header, transform=ax.transAxes, ha='right', va='top',
                fontsize=plt.rcParams['axes.labelsize'])


def sig_bracket(ax, x0, x1, y, p, h=None):
    """Significance bracket between groups x0..x1 at data height y: *** / ** / * / n.s."""
    h = h if h is not None else 0.03 * np.diff(ax.get_ylim())[0]
    s = '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 0.05 else 'n.s.'
    ax.plot([x0, x0, x1, x1], [y, y + h, y + h, y], color='k', lw=0.7)
    ax.text((x0 + x1) / 2, y + h, s, ha='center', va='bottom', fontsize=NOTE_FS)


def annotate_cells(ax, M, fmt='{:.2f}', thresh=None, fs=6.5, strip0=True):
    """Write each finite cell value of an imshow'd matrix, white on dark cells (|v| > thresh,
    default half the max |value|); '.4' instead of '0.4' when strip0."""
    M = np.asarray(M, float); thresh = thresh if thresh is not None else 0.5 * np.nanmax(np.abs(M))
    for (i, j), v in np.ndenumerate(M):
        if np.isfinite(v):
            s = fmt.format(v)
            if strip0:
                s = s.replace('0.', '.', 1)
            ax.text(j, i, s, ha='center', va='center', fontsize=fs,
                    color='w' if abs(v) > thresh else 'k')


def hide_axis(ax):
    """axis('off') AND empty tick lists -- layout_check still measures ticks of an axis that
    is merely switched off (dendrograms, colour strips)."""
    ax.axis('off'); ax.set_xticks([]); ax.set_yticks([])


def smooth_edge(X, w):
    """Boxcar smoothing along the last axis with EDGE padding: np.convolve(mode='same')
    zero-pads, so every learning curve then dives at both ends."""
    X = np.atleast_2d(np.asarray(X, float)); k = np.ones(w) / w
    return np.array([np.convolve(np.pad(r, (w // 2, w - 1 - w // 2), mode='edge'), k, 'valid')
                     for r in X])


def morlet_power(x, fs, freqs, cycles=6):
    """Morlet-wavelet power (len(freqs) x len(x)) with reflect padding (no edge blow-up).
    Use instead of a spectrogram whose window is longer than the rhythm it should resolve."""
    P = []
    for f0 in freqs:
        sd = cycles / (2 * np.pi * f0); tt = np.arange(-4 * sd, 4 * sd, 1 / fs)
        wl = np.exp(2j * np.pi * f0 * tt - tt ** 2 / (2 * sd ** 2)); wl /= np.abs(wl).sum()
        pad = len(wl); xp = np.pad(x, pad, mode='reflect')
        P.append(np.abs(np.convolve(xp, wl, 'same')[pad:-pad]) ** 2)
    return np.array(P)


# ---------------------------------------------------------------- letters / legends
def letter(fig, ax, s, pad=0.006, dy=0.012):
    """Panel letter left of the axes' y label and level with the top of its title/frame."""
    b = tight_fig(fig, ax)
    t = fig.text(max(b.x0 - pad, 0.002), min(b.y1 + dy, 0.999), s, ha='right', **LETTER)
    fig._panel_anchors = getattr(fig, '_panel_anchors', []) + [(s, ax, t)]
    return t


def letters(fig, pairs, row_tol=0.06, col_tol=0.03):
    """Place every letter, then snap letters of one ROW to a common y and letters of one
    COLUMN to a common x -- the single most visible sign of a hand-assembled figure."""
    ts = [letter(fig, a, s) for a, s in pairs]
    _snap([t for t in ts], axis=1, tol=row_tol, fn=max)
    _snap([t for t in ts], axis=0, tol=col_tol, fn=min)
    return ts


def _snap(ts, axis, tol, fn):
    groups = []
    for t in sorted(ts, key=lambda t: t.get_position()[axis]):
        v = t.get_position()[axis]
        if groups and abs(v - groups[-1][0]) < tol:
            groups[-1][1].append(t)
        else:
            groups.append([v, [t]])
    for _, g in groups:
        v = fn(t.get_position()[axis] for t in g)
        for t in g:
            x, y = t.get_position()
            t.set_position((v, y) if axis == 0 else (x, v))


def legend_above(fig, axes, handles, labels, pad=0.02, x=None, ncol=None, **kw):
    """One figure legend centred over `axes` (default x = centre of their span), just above
    the highest tight bbox.  Prefer this over per-panel legends when panels share a key."""
    r, inv = _rend(fig)
    tb = [a.get_tightbbox(r).transformed(inv) for a in axes]
    if x is None:
        x = 0.5 * (min(b.x0 for b in tb) + max(b.x1 for b in tb))
    opts = dict(loc='lower center', ncol=ncol or len(labels), handlelength=1.3,
                handletextpad=0.4, columnspacing=1.0, frameon=False)
    opts.update(kw)
    return fig.legend(handles, labels, bbox_to_anchor=(x, max(b.y1 for b in tb) + pad),
                      **opts)


def line_handles(colors, lw=1.8, **kw):
    return [Line2D([], [], color=c, lw=lw, **kw) for c in colors]


def label_lines(ax, xs, ys, texts, colors, dx=3, **kw):
    """Direct labels at curve ends (instead of a legend) -- use when there is room right of
    the data; layout_check flags them if they collide."""
    for x, y, s, c in zip(xs, ys, texts, colors):
        ax.annotate(s, (x, y), xytext=(dx, 0), textcoords='offset points', va='center',
                    color=c, fontsize=kw.pop('fontsize', NOTE_FS), **kw)


def ref_line(ax, y, text=None, side='right', **kw):
    """Dashed horizontal reference (f_target, chance) with a white-haloed label on it."""
    ax.axhline(y, color=REF_GREY, lw=0.7, ls='--', zorder=1, **kw)
    if text:
        ax.text(0.98 if side == 'right' else 0.02, y, text, transform=ax.get_yaxis_transform(),
                ha=side, va='bottom', fontsize=NOTE_FS, color=REF_GREY, zorder=6,
                path_effects=[pe.withStroke(linewidth=1.8, foreground='white')])


# ---------------------------------------------------------------- common panel types
def mean_sem(X, axis=0):
    X = np.asarray(X, float)
    n = np.sum(np.isfinite(X), axis=axis)
    mu = np.nanmean(X, axis=axis)
    se = np.nanstd(X, axis=axis, ddof=1) / np.sqrt(np.maximum(n, 1))
    return mu, se, n


def band(ax, x, X, color, lw=1.0, alpha=0.25, ls='-', label=None):
    """Mean line + SEM band over the rows of X (seeds x time)."""
    mu, se, _ = mean_sem(X)
    ax.fill_between(x, mu - se, mu + se, color=color, alpha=alpha, lw=0)
    return ax.plot(x, mu, color=color, lw=lw, ls=ls, label=label)[0]


def phase_band(ax, x0, x1, text=None, y=0.66):
    """Grey band for a phase (pre-training) with a rotated label inside it."""
    ax.axvspan(x0, x1, **BAND_GREY)
    ax.axvline(x1, color='k', lw=0.6, ls=':', alpha=0.6)
    if text:
        ax.text((x0 + x1) / 2, y, text, transform=ax.get_xaxis_transform(), rotation=90,
                ha='center', va='center', fontsize=NOTE_FS, color=REF_GREY)


def dashes_offset(j, on=3, off=3):
    """Dash pattern with phase offset j*on -- two IDENTICAL curves (paired phase) then
    alternate colours instead of one hiding the other."""
    return (j * on, (on, off))


def paired_delta(ax, x, D, color='k', ylabel='Δ', test=True):
    """Per-seed differences (grey) + mean +- SEM (black), 0 line, Wilcoxon on the row means.
    Returns (mean per seed, p)."""
    for row in D:
        ax.plot(x, row, color='0.75', lw=0.5, zorder=1)
    mu, se, _ = mean_sem(D)
    ax.errorbar(x, mu, se, color=color, lw=1.2, marker='o', ms=2.5, capsize=1.5,
                elinewidth=0.8, zorder=3)
    ax.axhline(0, color='k', lw=0.6, ls=':')
    ax.set_ylabel(ylabel)
    d, p = np.nanmean(D, 1), np.nan
    if test and len(d) > 1:
        from scipy.stats import wilcoxon
        p = wilcoxon(d).pvalue
    return d, p


def paired_strip(ax, a, b, colors, labels=('On', 'Off'), jitter=0.0):
    """Two conditions per seed: grey pairing lines + coloured dots (an end-point strip)."""
    a, b = np.asarray(a), np.asarray(b)
    for u, v in zip(a, b):
        ax.plot([0, 1], [u, v], color='0.75', lw=0.6, zorder=1)
    rng = np.random.default_rng(0)
    for k, (v, c) in enumerate(zip((a, b), colors)):
        ax.scatter(k + jitter * rng.standard_normal(len(v)), v, s=12, color=c, lw=0, zorder=3)
    ax.set_xlim(-0.5, 1.5)
    ax.set_xticks([0, 1], labels)


def bars_points(ax, groups, colors, labels, ylabel=None, width=0.62):
    """Mean bar (light) + per-run points; the honest small-n summary."""
    rng = np.random.default_rng(0)
    for k, (g, c) in enumerate(zip(groups, colors)):
        g = np.asarray(g, float)
        ax.bar(k, np.nanmean(g), width, color=c, alpha=0.35, lw=0)
        ax.scatter(k + 0.12 * rng.standard_normal(len(g)), g, s=8, color=c, lw=0, zorder=3)
    ax.set_xticks(range(len(groups)), labels)
    if ylabel:
        ax.set_ylabel(ylabel)


def scale_bar(ax, length, text, x1=0.97, y=0.06, lw=1.6, fs=8):
    """Horizontal scale bar in data-x / axes-y coords at the right of the axes."""
    tr = ax.get_xaxis_transform()
    lo, hi = ax.get_xlim()
    xe = lo + x1 * (hi - lo)
    ax.plot([xe - length, xe], [y, y], transform=tr, color='k', lw=lw, solid_capstyle='butt',
            clip_on=False)
    ax.text(xe - length / 2, y + 0.03, text, transform=tr, ha='center', va='bottom',
            fontsize=fs)


def kfmt(ax, axis='x', ticks=None):
    """0 / 2.5k / 5k style ticks."""
    a = ax.xaxis if axis == 'x' else ax.yaxis
    if ticks is not None:
        a.set_ticks(ticks)
    t = a.get_ticklocs()
    a.set_ticks(t, [('0' if v == 0 else (f'{v / 1000:g}k' if abs(v) >= 1000 else f'{v:g}'))
                    for v in t])


def image_panel(ax, path, dpi=200):
    """Show an existing figure file (png/jpg, or pdf page 0 via PyMuPDF) as a panel."""
    img = load_image(path, dpi)
    ax.imshow(img, interpolation='lanczos')
    ax.set_axis_off()
    return img.shape[1] / img.shape[0]


def load_image(path, dpi=200):
    if path.lower().endswith('.pdf'):
        import fitz
        pg = fitz.open(path)[0]
        pix = pg.get_pixmap(dpi=dpi, alpha=False)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
    return plt.imread(path)


# ---------------------------------------------------------------- finish / save
def finalize(fig, letters_=None, check=True, **check_kw):
    """Letters (row/column snapped), then the layout check.  Returns the issue list."""
    if letters_:
        letters(fig, letters_)
    if check:
        from layout_check import check_layout, report
        issues = check_layout(fig, **check_kw)
        report(issues)
        return issues
    return []


def save(fig, path, dpi=600, panels=False, exts=('png', 'pdf')):
    """png + pdf with bbox_inches='tight'; panels=True also crops each lettered panel."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.canvas.draw()
    for ext in exts:
        fig.savefig(f'{path}.{ext}', dpi=dpi, bbox_inches='tight')
    if panels:
        save_panels(fig, path, dpi)
    return f'{path}.png'


def save_panels(fig, path, dpi=600, pad=0.015):
    """Crop every lettered panel (axes nearest to its letter + everything they own)."""
    anchors = getattr(fig, '_panel_anchors', [])
    if not anchors:
        return []
    out = f'{path}_panels'
    os.makedirs(out, exist_ok=True)
    r, _ = _rend(fig)
    owner = {id(a): [a] for _, a, _ in anchors}
    for ax in fig.axes:
        if id(ax) in owner:
            continue
        p = ax.get_position()
        j = min(anchors, key=lambda t: _gap(p, t[1].get_position()))
        owner[id(j[1])].append(ax)
    for _, _, t in anchors:
        t.set_visible(False)
    paths = []
    for s, a, _ in anchors:
        bb = Bbox.union([x.get_tightbbox(r) for x in owner[id(a)]])
        d = fig.dpi
        box = Bbox.from_extents(bb.x0 / d - pad, bb.y0 / d - pad, bb.x1 / d + pad,
                                bb.y1 / d + pad)
        f = os.path.join(out, f'{s}.png')
        fig.savefig(f, dpi=dpi, bbox_inches=box)
        paths.append(f)
    for _, _, t in anchors:
        t.set_visible(True)
    return paths


def _gap(b1, b2):
    dx = max(b1.x0 - b2.x1, b2.x0 - b1.x1, 0.0)
    dy = max(b1.y0 - b2.y1, b2.y0 - b1.y1, 0.0)
    return np.hypot(dx, dy)
