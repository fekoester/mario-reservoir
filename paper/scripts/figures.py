#!/usr/bin/env python
"""
Draws every figure of the paper from paper/data (see collect.py) and the saved runs.

    python paper/scripts/figures.py            # all figures -> paper/figures/
    python paper/scripts/figures.py memory     # one figure

Video frames are cut from the original render of the focus run (2026-11-20) with ffmpeg;
set VIDEO to its path if it is not at the default location.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch, Rectangle

from mario_reservoir.reservoir import make_reservoir, smw_reservoir_config
from mario_reservoir.smw.env import ACTION_NAMES, CHANNEL_NAMES

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'paper' / 'data'
FIG = ROOT / 'paper' / 'figures'
WEIGHTS = ROOT / 'agents' / 'reservoir_v1' / 'weights'
VIDEO = Path(os.environ.get('VIDEO', Path.home() / 'Work/EchoMario/outputs/smw_student_focus_YoshiIsland2.mp4'))
TRAIN = ('YoshiIsland1', 'YoshiIsland2', 'DonutPlains1', 'Forest1', 'DonutPlains5', 'YoshiIsland4', 'DonutPlains4')
TEST = ('Forest5', 'VanillaDome3', 'VanillaDome5', 'ChocolateIsland2', 'Bridges2', 'Forest3', 'YoshiIsland3')
SHORT = {'YoshiIsland1': 'YI1', 'YoshiIsland2': 'YI2', 'YoshiIsland3': 'YI3', 'YoshiIsland4': 'YI4',
         'DonutPlains1': 'DP1', 'DonutPlains4': 'DP4', 'DonutPlains5': 'DP5', 'Forest1': 'FI1', 'Forest3': 'FI3',
         'Forest5': 'FI5', 'VanillaDome3': 'VD3', 'VanillaDome5': 'VD5', 'ChocolateIsland2': 'CI2', 'Bridges2': 'BR2'}
RUNS = ('focus', 'rescue', 'rescue_tall')
LABEL = {'focus': 'DAgger', 'rescue': 'DAgger + rescues', 'rescue_tall': 'DAgger + rescues, 22×24 view'}
# categorical slots 1-3 of the validated reference palette (light mode), fixed order
COLOR = {'focus': '#2a78d6', 'rescue': '#eb6834', 'rescue_tall': '#1baf7a'}
INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#9a9893', '#e4e3df'
HOP = '#8a8984'
CH_COLOR = {'solid': '#8c6239', 'platform': '#d9a75a', 'coin': '#eda100', 'enemy': '#e34948', 'item': '#008300'}
PRETTY = {'idle': 'none', 'right': '→', 'right_run': '→ run', 'jump': 'jump', 'right_jump': '→ jump',
          'right_run_jump': '→ run jump', 'left': '←', 'left_jump': '← jump'}
COL1, COL2 = 3.37, 7.0  # REVTeX column and page widths (inches)
STEP_S = 1 / 30  # one env step = 2 frames

plt.rcParams.update({
    'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'font.family': 'serif', 'mathtext.fontset': 'cm', 'axes.edgecolor': INK2,
    'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})


def panel(ax, letter: str) -> None:
    ax.text(-0.02, 1.02, f'({letter})', transform=ax.transAxes, ha='right', va='bottom', fontsize=8, fontweight='bold')


def results(run: str) -> dict:
    return json.loads((WEIGHTS / run / 'results.json').read_text())


def episode(run: str, level: str) -> dict:
    d = np.load(DATA / 'episodes' / f'{run}_{level}.npz')
    return {k: d[k] for k in d.files}


def grid_of(ep: dict, t: int) -> np.ndarray:
    r, c = int(ep['rows']), int(ep['cols'])
    return ep['obs'][t, : r * c * 5].astype(np.float32).reshape(r, c, 5)


def grid_rgb(g: np.ndarray) -> np.ndarray:
    img = np.ones(g.shape[:2] + (3,)) * np.array([0.95, 0.95, 0.94])
    for k, name in enumerate(CHANNEL_NAMES):  # later channels (sprites) drawn over tiles
        rgb = np.array([int(CH_COLOR[name][i:i + 2], 16) / 255 for i in (1, 3, 5)])
        img[g[..., k] > 0] = rgb
    return img


def video_frame(n: int, out: Path, crop: str | None = None) -> np.ndarray:
    """Frame n of the original video (frame n = state after n env steps)."""
    if not out.exists():
        vf = f'select=eq(n\\,{n})' + (f',crop={crop}' if crop else '')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(VIDEO), '-vf', vf, '-frames:v', '1', str(out)], check=True)
    return plt.imread(out)


# ----------------------------------------------------------------------------------------------- figures
def fig_input() -> None:
    """Game frame next to the tile grid the reservoir receives at the same step."""
    t = 72
    ep = episode('focus', 'YoshiIsland2')
    game = video_frame(t, FIG / 'frame_yi2_step072_game.png', crop='512:448:20:60')
    g = grid_of(ep, t)
    fig, axes = plt.subplots(1, 2, figsize=(COL1, 1.55), gridspec_kw={'width_ratios': [512 / 448, 20 / 16], 'wspace': 0.06})
    ax = axes[0]
    ax.imshow(game)
    ax.set_axis_off()
    ax.set_title('emulator screen', color=INK2, fontsize=7)
    panel(ax, 'a')
    ax = axes[1]
    ax.imshow(grid_rgb(g), interpolation='nearest')
    r, c = int(ep['rows_above']), int(ep['cols_behind'])
    ax.add_patch(Rectangle((c - 0.5, r - 1.5), 1, 2, fill=False, ec=INK, lw=1.2))
    ax.set_xticks(np.arange(-0.5, g.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, g.shape[0], 1), minor=True)
    ax.grid(which='minor', color='white', lw=0.5)
    ax.tick_params(which='both', length=0, labelbottom=False, labelleft=False)
    for s in ax.spines.values():
        s.set_visible(False)
    vx, vy, ground, power = ep['obs'][t, -4:].astype(float)
    ax.set_title('reservoir input (16×20×5)', color=INK2, fontsize=7)
    ax.text(0.5, -0.04, f'+ $v_x$={vx:+.2f}, $v_y$={vy:+.2f}, ground={ground:.0f}, power={power:.0f}',
            transform=ax.transAxes, ha='center', va='top', color=INK2, fontsize=6.5)
    names = {'solid': 'solid (all sides)', 'platform': 'platform (top only)'}
    handles = [Patch(color=CH_COLOR[n], label=names.get(n, n)) for n in CHANNEL_NAMES] + [Patch(fill=False, ec=INK, label='Mario')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.06), ncol=3, handlelength=0.9,
               columnspacing=0.8, handletextpad=0.4, fontsize=6.5)
    panel(ax, 'b')
    fig.savefig(FIG / 'fig_input.pdf')
    plt.close(fig)


def fig_video() -> None:
    """Two full frames of the original explanatory video."""
    for n, name in ((80, 'frame_yi2_step080_full.png'), (1060, 'frame_yi2_finish_full.png')):
        video_frame(n, FIG / name)


def seed_runs(run: str) -> list[dict]:
    """Results of one DAgger variant for every reservoir seed: seed 0 is the saved run, seeds 1-4 in weights/seeds."""
    first = {'focus': 'focus8'}.get(run, run)
    out = [results(first)] if (WEIGHTS / first / 'results.json').exists() else [results(run)]
    name = {'focus': 'dagger'}.get(run, run)
    for d in sorted((WEIGHTS / 'seeds').glob(f'{name}_s*')):
        if (d / 'results.json').exists() and len(json.loads((d / 'results.json').read_text())['iterations']) == 8:
            out.append(json.loads((d / 'results.json').read_text()))
    return out


def fig_training() -> None:
    """(a) What the training buys: progress against the number of teacher labels, round by round.
    (b) What the reservoir contributes: fair comparison of feature maps."""
    hop = json.loads((DATA / 'baselines.json').read_text())['hop']
    hop_tr = np.mean([hop[lv]['progress'] for lv in TRAIN])
    hop_te = np.mean([hop[lv]['progress'] for lv in TEST])
    fig, (ax, axb) = plt.subplots(1, 2, figsize=(COL2, 2.55), gridspec_kw={'width_ratios': [1.0, 1.0], 'wspace': 0.78})
    end_label = {'focus': 'DAgger', 'rescue': '+ rescues', 'rescue_tall': '+ rescues, 22×24'}
    ends = {}
    for run in RUNS:
        runs = seed_runs(run)
        x = np.array([[it['samples'] / 1000 for it in r['iterations']] for r in runs]).mean(0)
        tr = np.array([[it['train']['progress'] for it in r['iterations']] for r in runs])
        te = np.array([[it['test']['progress'] for it in r['iterations']] for r in runs])
        col = COLOR[run]
        ax.fill_between(x, tr.mean(0) - tr.std(0), tr.mean(0) + tr.std(0), color=col, alpha=0.16, lw=0)
        ax.plot(x, tr.mean(0), '-o', color=col, lw=1.6, ms=3)
        ax.plot(x, te.mean(0), '--', color=col, lw=1.0, alpha=0.9)
        ends[run] = (x[-1], tr.mean(0)[-1])
    # direct labels at the line ends (nudged apart where they would overlap)
    # labels in the free margin right of the data (reference lines stop where the data stop)
    xr = 16.6
    margin = {'rescue_tall': 0.305, 'rescue': 0.262}
    for run, yt in margin.items():
        ax.text(xr, yt, end_label[run], color=COLOR[run], fontsize=6.8, va='center', ha='left')
        ax.plot([ends[run][0] + 0.15, xr - 0.15], [ends[run][1], yt], color=COLOR[run], lw=0.5, alpha=0.6)
    ax.text(2.4, 0.326, end_label['focus'], color=COLOR['focus'], fontsize=6.8, va='center', ha='center')
    ax.hlines(hop_tr, 0, 16.2, color=HOP, lw=0.9)
    ax.text(xr, hop_tr, 'bunny-hop', color=INK2, fontsize=6.6, va='center', ha='left')
    ax.hlines(hop_te, 0, 16.2, color=HOP, lw=0.9, ls='--')
    ax.text(xr, hop_te, 'bunny-hop,\nheld-out', color=INK2, fontsize=6.3, va='center', ha='left')
    ax.text(15.8, 0.07, 'held-out levels (dashed)', color=INK2, fontsize=6.6, va='top', ha='right')
    ax.set_xlim(0, 22.5)
    ax.set_ylim(0, 0.5)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xlabel('teacher labels collected (thousands)')
    ax.set_ylabel('progress on training levels')
    ax.grid(axis='y', color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    panel(ax, 'a')
    draw_ablation(axb)
    panel(axb, 'b')
    fig.savefig(FIG / 'fig_training.pdf')
    plt.close(fig)

def fig_levels() -> None:
    """Progress per level: mean over the five reservoirs (best round of each), spread and single reservoirs."""
    hop = json.loads((DATA / 'baselines.json').read_text())['hop']
    teacher = json.loads((DATA / 'teacher.json').read_text()) if (DATA / 'teacher.json').exists() else {}
    levels = list(TRAIN) + list(TEST)

    def per_level(r: dict, lv: str) -> float:
        it = r['iterations'][r['best_iteration']]
        return (it['train'] if lv in TRAIN else it['test'])['per_level'][lv]

    fig, ax = plt.subplots(figsize=(COL2, 2.15))
    n = len(RUNS) + 1
    w = 0.8 / n
    x = np.arange(len(levels)) + 0.6 * (np.arange(len(levels)) >= len(TRAIN))
    for i, run in enumerate(RUNS):
        vals = np.array([[per_level(r, lv) for lv in levels] for r in seed_runs(run)])
        xs = x - 0.4 + w * (i + 0.5)
        ax.bar(xs, vals.mean(0), w * 0.86, color=COLOR[run], label=f'{LABEL[run]} (mean of {len(vals)})', zorder=2)
        ax.errorbar(xs, vals.mean(0), yerr=vals.std(0), fmt='none', ecolor=INK2, elinewidth=0.6, capsize=1.2, zorder=3)
        for v in vals:
            ax.scatter(xs, v, s=2.5, color=INK, alpha=0.45, lw=0, zorder=4)
    ax.bar(x - 0.4 + w * (len(RUNS) + 0.5), [hop[lv]['progress'] for lv in levels], w * 0.86, color=HOP,
           label='bunny-hop', zorder=2)
    if teacher:
        ax.scatter(x, [teacher[lv]['progress'] for lv in levels], marker='_', s=140, color=INK, lw=1.4, zorder=5,
                   label='look-ahead teacher')
    ax.axvline(len(TRAIN) - 0.2, color=MUTED, lw=0.6)
    ax.text(len(TRAIN) / 2 - 0.5, 1.1, 'training levels', ha='center', color=INK2)
    ax.text(len(TRAIN) + 0.6 + len(TEST) / 2 - 0.5, 1.1, 'held-out levels (never labelled)', ha='center', color=INK2)
    ax.set_xticks(x, [SHORT[lv] for lv in levels])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('progress (fraction of level)')
    ax.grid(axis='y', color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=5, handlelength=1.2, columnspacing=1.0)
    fig.savefig(FIG / 'fig_levels.pdf')
    plt.close(fig)

def level_map(ep: dict) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Rebuilds the level from the agent's own input grids (world tile coordinates)."""
    R, C, ra, cb = (int(ep[k]) for k in ('rows', 'cols', 'rows_above', 'cols_behind'))
    tops = (ep['y'] + 24) // 16 - ra
    lefts = (ep['x'] + 8) // 16 - cb
    x0, x1 = int(lefts.min()), int(lefts.max()) + C
    y0, y1 = int(tops.min()), int(tops.max()) + R
    static = np.zeros((y1 - y0, x1 - x0, 5), np.float32)
    enemy_seen = np.zeros((y1 - y0, x1 - x0), np.float32)
    for t in range(len(ep['obs'])):
        g = grid_of(ep, t)
        sl = (slice(tops[t] - y0, tops[t] - y0 + R), slice(lefts[t] - x0, lefts[t] - x0 + C))
        static[sl][..., :3] = np.maximum(static[sl][..., :3], g[..., :3])
        enemy_seen[sl] += g[..., 3]
    return static, enemy_seen, (x0, y0)


def fig_episode() -> None:
    run, level = 'focus', 'YoshiIsland2'
    ep = episode(run, level)
    weights = np.load(WEIGHTS / run / 'readout.npy')
    T = len(ep['obs'])
    t = np.arange(T) * STEP_S
    static, enemy_seen, (x0, y0) = level_map(ep)
    fig = plt.figure(figsize=(COL2, 4.4))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.2, 0.95, 1.0], hspace=0.45)
    # (a) the level as the agent saw it, with Mario's path
    ax = fig.add_subplot(gs[0])
    img = grid_rgb(static)
    ax.imshow(img, interpolation='nearest', aspect='auto', extent=(x0 - 0.5, x0 + static.shape[1] - 0.5,
                                                                  y0 + static.shape[0] - 0.5, y0 - 0.5))
    ey, ex = np.nonzero(enemy_seen > 0)
    ax.scatter(ex + x0, ey + y0, s=1.2, color=CH_COLOR['enemy'], alpha=0.35, lw=0, label='enemy positions over time')
    mx, my = (ep['x'] + 8) / 16, (ep['y'] + 16) / 16
    ax.plot(mx, my, color=COLOR['focus'], lw=1.1, label="Mario's path")
    jumps = np.nonzero(np.isin(ep['action'], [3, 4, 5, 7]) & ~np.isin(np.roll(ep['action'], 1), [3, 4, 5, 7]))[0]
    ax.scatter(mx[jumps], my[jumps], s=9, color=INK, marker='^', lw=0, zorder=3, label='jump pressed')
    ax.set_ylim(y0 + static.shape[0] - 0.5, max(y0 - 0.5, my.min() - 3))
    ax.set_xlim(x0, x0 + static.shape[1])
    ax.set_xlabel('level position (tiles)')
    ax.set_ylabel('height (tiles)')
    ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=3, handlelength=1.5, borderaxespad=0.2)
    panel(ax, 'a')
    # (b) readout scores of the 8 button combinations
    ax = fig.add_subplot(gs[1])
    q = ep['q']
    rel = q - q.max(axis=1, keepdims=True)
    ax.imshow(rel.T, aspect='auto', cmap='Blues_r', vmin=-0.6, vmax=0, interpolation='nearest',
              extent=(0, T * STEP_S, len(ACTION_NAMES) - 0.5, -0.5))
    ax.scatter(t[::4], ep['action'][::4], s=1.5, color=COLOR['rescue'], lw=0, label='chosen (held for 4 steps)')
    ax.set_yticks(range(len(ACTION_NAMES)), [PRETTY[a] for a in ACTION_NAMES])
    ax.set_ylabel('readout score')
    ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2, markerscale=4)
    panel(ax, 'b')
    # (c) the 48 neurons with the largest readout weights
    ax = fig.add_subplot(gs[2])
    states = ep['states'].astype(np.float32)
    top = np.argsort(-np.abs(weights[:-1]).max(axis=1))[:48]
    leak = make_reservoir(results(run)['config'], ep['obs'].shape[1]).leak
    top = top[np.argsort(leak[top])]  # slow neurons at the top
    lim = np.percentile(np.abs(states[:, top]), 99)
    im = ax.imshow(states[:, top].T, aspect='auto', cmap='RdBu_r', norm=TwoSlopeNorm(0, -lim, lim),
                   interpolation='nearest', extent=(0, T * STEP_S, 47.5, -0.5))
    ax.set_yticks([0, 47], [f'leak {leak[top[0]]:.2f}', f'leak {leak[top[-1]]:.2f}'])
    ax.set_xlabel('time (s)')
    ax.set_ylabel('48 key neurons')
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label('state $x_i$', fontsize=7)
    cb.ax.tick_params(labelsize=6)
    panel(ax, 'c')
    for a in fig.axes[1:3]:
        a.set_xlim(0, T * STEP_S)
    fig.savefig(FIG / 'fig_episode.pdf')
    plt.close(fig)


def _states(config: dict, obs_list: list[np.ndarray]) -> list[np.ndarray]:
    res = make_reservoir(config, obs_list[0].shape[1])
    out = []
    for obs in obs_list:
        res.reset()
        out.append(np.stack([res.step(o) for o in obs.astype(np.float32)]))
    return out


def fig_memory() -> None:
    """Fading memory: how long a single dropped input frame stays visible in the reservoir state."""
    cache = DATA / 'memory.json'
    base = smw_reservoir_config(3000, 0)
    single = json.loads(json.dumps(base))
    single['reservoir']['leak_rate_min'] = None
    single['reservoir']['leak_rate_max'] = None
    L = 150  # 5 s
    if not cache.exists():
        rng = np.random.default_rng(0)
        # perturbation moments: 6 random steps in every focus/rescue episode long enough to follow 5 s
        eps = [episode(run, lv)['obs'].astype(np.float32) for run in ('focus', 'rescue') for lv in TRAIN + TEST]
        eps = [o for o in eps if len(o) > L + 60]
        out = {'L': L, 'n_moments': 0}
        for name, cfg in (('multi', base), ('single', single)):
            res = make_reservoir(cfg, eps[0].shape[1])
            leak = np.broadcast_to(np.asarray(res.leak, np.float32), (3000,))
            q = np.quantile(leak, [1 / 3, 2 / 3])
            groups = {'all': np.ones(3000, bool), 'fast': leak > q[1], 'medium': (leak > q[0]) & (leak <= q[1]),
                      'slow': leak <= q[0]}
            curves = {g: np.zeros(L) for g in groups}
            n = 0
            for o in eps:
                for t0 in rng.choice(np.arange(30, len(o) - L), size=6, replace=False):
                    res.reset()
                    for tt in range(t0):
                        res.step(o[tt])
                    saved = res.x.copy()
                    a = np.stack([res.step(o[tt]) for tt in range(t0, t0 + L)])
                    res.x = saved
                    b = np.stack([res.step(np.zeros_like(o[t0]) if tt == t0 else o[tt]) for tt in range(t0, t0 + L)])
                    d = np.abs(a - b)
                    for g, msk in groups.items():
                        if msk.any():
                            curves[g] += d[:, msk].mean(1) / d[0, msk].mean()
                    n += 1
            out[name] = {g: (c / n).tolist() for g, c in curves.items()}
            out['n_moments'] = n
            if name == 'multi':
                out['leak'] = leak.tolist()
                out['leak_q'] = q.tolist()
        cache.write_text(json.dumps(out))
    m = json.loads(cache.read_text())
    ts = np.arange(m['L']) * STEP_S
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.0), gridspec_kw={'wspace': 0.5, 'width_ratios': [0.85, 1, 1]})
    ax = axes[0]
    ax.hist(m['leak'], bins=np.geomspace(0.05, 1, 25), color=COLOR['focus'], ec='white', lw=0.4)
    ax.set_xscale('log')
    ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1], ['0.05', '0.1', '0.2', '0.5', '1'])
    ax.set_xlabel(r'leak rate $\lambda_i$')
    ax.set_ylabel('neurons')
    panel(ax, 'a')
    ax = axes[1]
    ax.semilogy(ts, m['multi']['all'], color=COLOR['focus'], lw=1.5, label=r'$\lambda_i\in[0.05,1]$ (used)')
    ax.semilogy(ts, m['single']['all'], color=HOP, lw=1.5, ls='--', label=r'$\lambda=0.5$ (control)')
    ax.set_ylim(1e-4, 2)
    ax.set_xlabel('time after drop (s)')
    ax.set_ylabel(r'$\langle|\Delta x_i|\rangle$ / initial')
    ax.legend(loc='upper right', handlelength=1.8, borderaxespad=0)
    ax.grid(axis='y', color=GRID, lw=0.5)
    panel(ax, 'b')
    ax = axes[2]
    lo, hi = m['leak_q']
    for g, col, lab in (('fast', COLOR['rescue'], rf'fast ($\lambda>{hi:.2f}$)'), ('medium', COLOR['rescue_tall'], 'medium'),
                        ('slow', COLOR['focus'], rf'slow ($\lambda<{lo:.2f}$)')):
        ax.semilogy(ts, m['multi'][g], color=col, lw=1.5, label=lab)
    ax.set_ylim(1e-4, 2)
    ax.set_xlabel('time after drop (s)')
    ax.legend(loc='upper right', handlelength=1.6, borderaxespad=0)
    ax.grid(axis='y', color=GRID, lw=0.5)
    panel(ax, 'c')
    fig.savefig(FIG / 'fig_memory.pdf')
    plt.close(fig)

def fig_schematic_parts() -> None:
    """Bitmaps used inside the TikZ overview (Fig. 1): the game crop and the matching input grid."""
    t = 72
    ep = episode('focus', 'YoshiIsland2')
    video_frame(t, FIG / 'frame_yi2_step072_game.png', crop='512:448:20:60')
    g = grid_of(ep, t)
    img = grid_rgb(g)
    big = np.kron(img, np.ones((12, 12, 1)))  # 12 px per tile with 1 px white gaps
    big[::12, :, :] = 1.0
    big[:, ::12, :] = 1.0
    r, c = int(ep['rows_above']), int(ep['cols_behind'])
    y0, x0 = (r - 1) * 12, c * 12
    big[y0:y0 + 24, x0:x0 + 2] = 0
    big[y0:y0 + 24, x0 + 11:x0 + 13] = 0
    big[y0:y0 + 2, x0:x0 + 12] = 0
    big[y0 + 23:y0 + 25, x0:x0 + 12] = 0
    plt.imsave(FIG / 'schematic_grid.png', np.clip(big, 0, 1))


def draw_ablation(ax) -> None:
    """Fair comparison of feature maps (best setup: rescues + 22x24 view, five reservoirs each)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ablation_stats import summary  # noqa: PLC0415

    s = summary()
    rows = [('reservoir (proposed)', 'proposed reservoir', True),
            ('no recurrence (leaks 0.05-1)', 'no recurrence', True),
            ('one leak rate (0.5)', 'one leak rate', True),
            ('reservoir, intended weighting', 'sample weights', True),
            ('no memory (leak 1, no recurrence)', 'no memory', False),
            ('no reservoir (input only)', 'no reservoir', False)]
    rows = [r for r in rows if r[0] in s]
    hop = json.loads((DATA / 'starts_hop.json').read_text())
    hop0 = np.mean([hop[lv]['0'] for lv in TRAIN])
    hops = np.mean([[v for d, v in hop[lv].items() if d != '0'] for lv in TRAIN])
    y = np.arange(len(rows))[::-1].astype(float)
    y[[i for i, r in enumerate(rows) if not r[2]]] -= 0.5  # gap between the two groups
    for yi, (key, _, mem) in zip(y, rows):
        v = s[key]
        col = COLOR['rescue_tall'] if mem else INK2
        ax.scatter(v['best'], np.full(len(v['best']), yi + 0.15), s=7, color=col, alpha=0.4, lw=0)
        ax.errorbar(v['best'].mean(), yi + 0.15, xerr=v['best'].std() if v['n'] > 1 else None, fmt='D', ms=4,
                    color=col, elinewidth=1, capsize=2)
        if len(v['shifted']):
            ax.errorbar(v['shifted'].mean(), yi - 0.15, xerr=v['shifted'].std() if len(v['shifted']) > 1 else None,
                        fmt='o', ms=3.6, mfc='white', color=col, elinewidth=0.8, capsize=1.5)
    ax.axvline(hop0, color=HOP, lw=0.9)
    ax.axvline(hops, color=HOP, lw=0.9, ls='--')
    top = y.max() + 0.55
    from matplotlib.transforms import blended_transform_factory  # noqa: PLC0415

    above = blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(hop0, 1.015, 'bunny-hop', color=INK2, fontsize=6.4, va='bottom', ha='left', transform=above)
    ax.text(hops, 1.015, 'shifted', color=INK2, fontsize=6.4, va='bottom', ha='right', transform=above)
    ax.set_yticks(y, [r[1] for r in rows], fontsize=6.9)
    for tick, (_, _, mem) in zip(ax.get_yticklabels(), rows):
        tick.set_color(INK if mem else INK2)
    ax.set_ylim(y.min() - 0.6, top + 0.55)
    ax.set_xlim(0.2, 0.5)
    ax.set_xlabel('progress on training levels')
    ax.errorbar([], [], fmt='D', ms=4, color=INK2, label='best round')
    ax.errorbar([], [], fmt='o', ms=3.6, mfc='white', color=INK2, label='shifted starts')
    ax.legend(loc='lower right', handletextpad=0.3, borderaxespad=0.1, fontsize=6.5, labelspacing=0.3)
    ax.grid(axis='x', color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    gm = y[[i for i, r in enumerate(rows) if r[2]]]
    gn = y[[i for i, r in enumerate(rows) if not r[2]]]
    label_col = blended_transform_factory(ax.transAxes, ax.transData)
    for g, txt, col in ((gm, 'with memory', COLOR['rescue_tall']), (gn, 'without memory', INK2)):
        ax.text(-0.03, g.max() + 0.48, txt, fontsize=6.6, color=col, style='italic', va='center', ha='right',
                transform=label_col)


FIGURES = {'input': fig_input, 'video': fig_video, 'training': fig_training, 'levels': fig_levels,
           'episode': fig_episode, 'memory': fig_memory, 'schematic': fig_schematic_parts}

if __name__ == '__main__':
    FIG.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
        print('done', name)
