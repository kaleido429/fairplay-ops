"""README용 그림 생성.

figures/window.png          윈도우 설명: 영상 1개의 프레임 → 윈도우 → 확률 → 영상 점수
figures/threshold_seed.png  분할 시드에 따른 홀드아웃 적발 수 변동
figures/full_cv.png         전체 영상 중첩 교차검증: 규칙·임계값 방식별 재현율과 오탐률

입력은 저장소에 있는 요약 파일이다.
  pipeline/full_cv_summary.json, threshold/threshold_check.json, figures/window_example.json
window_example.json은 예시 영상 1개의 값이다. --db <fairplay.db>를 주면 DB에서 다시 뽑는다.

  python figures/plot_figures.py
  python figures/plot_figures.py --db pipeline/fairplay.db
"""
import argparse
import json
import math
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
EXAMPLE = "cheats/931e1f76-6012-4c05-83f6-c8f9e177bab9.webm"
WINDOW, STEP = 150, 30

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8f8e88", "#e7e6e1"
BASE, BLUE, PALE = "#a3a29b", "#2a78d6", "#dcdbd5"
plt.rcParams.update({
    "font.family": ["Segoe UI", "Malgun Gothic", "DejaVu Sans"],
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.unicode_minus": False,
})
DOT = 95          # 점 크기 (pt^2)
DOT_IN = 0.153    # 점 지름 (inch)


def clean(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, labelsize=10)
    ax.set_yticks([])
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)


def stack(vals, min_dx):
    """가까운 값끼리 겹치지 않게 위로 쌓는다. [(값, 층)] 반환."""
    placed = []
    for v in sorted(vals):
        lvl = 0
        while any(l == lvl and abs(v - x) < min_dx for x, l in placed):
            lvl += 1
        placed.append((v, lvl))
    return placed


def dot_row(ax, base, vals, color, pitch):
    """한 줄: 값 1개 = 점 1개. pitch는 층 사이 간격(데이터 단위)."""
    x0, x1 = ax.get_xlim()
    width_in = ax.figure.get_figwidth() * ax.get_position().width
    min_dx = (x1 - x0) * DOT_IN / width_in * 0.5
    ax.hlines(base - 0.14, x0, x1, color=GRID, lw=1)
    for v, lvl in stack(vals, min_dx):
        ax.scatter(v, base + pitch * lvl, s=DOT, color=color, edgecolor=SURFACE, lw=1.5,
                   zorder=3, clip_on=False)


def header(fig, title, note, x=0.03):
    fig.text(x, 0.945, title, fontsize=15, fontweight="bold")
    fig.text(0.975, 0.892, note, fontsize=10, color=MUTED, ha="right", va="baseline")


# ---------- 그림 1: 윈도우 설명 ----------
def export_example(db):
    c = sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True)
    vid, fps, n = c.execute("SELECT video_id, fps, n_frames FROM videos WHERE filename = ?",
                            (EXAMPLE,)).fetchone()
    speed = [round(math.hypot(dx, dy), 4) for dx, dy in
             c.execute("SELECT dx, dy FROM frames WHERE video_id = ? ORDER BY frame", (vid,))]
    wins = [{"start_frame": s, "prob": round(p, 6)} for s, p in
            c.execute("SELECT start_frame, prob FROM windows WHERE video_id = ? ORDER BY start_frame", (vid,))]
    thr = dict(c.execute("SELECT rule, value FROM thresholds WHERE method = 'avg20'"))
    data = {"filename": EXAMPLE, "fps": fps, "n_frames": n, "window": WINDOW, "step": STEP,
            "thresholds_avg20": thr, "speed": speed, "windows": wins}
    (OUT / "window_example.json").write_text(json.dumps(data), encoding="utf-8")
    print("exported window_example.json from", db)


def step_title(ax, num, title, sub):
    ax.annotate(f"{num}  {title}", xy=(0, 1), xycoords="axes fraction", xytext=(0, 24),
                textcoords="offset points", fontsize=10.5, fontweight="bold", color=INK2)
    ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(0, 8),
                textcoords="offset points", fontsize=10.5, color=MUTED)


def fig_window():
    d = json.loads((OUT / "window_example.json").read_text(encoding="utf-8"))
    speed = np.array(d["speed"])
    starts = np.array([w["start_frame"] for w in d["windows"]])
    probs = np.array([w["prob"] for w in d["windows"]])
    n, fps, thr = len(speed), d["fps"], d["thresholds_avg20"]
    pmax, pmean = probs.max(), probs.mean()

    fig = plt.figure(figsize=(12, 7.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.25, 1.0, 1.5], left=0.07, right=0.745,
                          top=0.79, bottom=0.08, hspace=0.62)
    a1, a2, a3 = (fig.add_subplot(gs[i]) for i in range(3))
    xticks = list(range(0, n, WINDOW))
    for ax in (a1, a2, a3):
        ax.set_xlim(-8, n + 8)
        ax.set_xticks(xticks)
        ax.axvspan(0, WINDOW, color=BLUE, alpha=0.09, lw=0, zorder=0)
        clean(ax)
    a1.tick_params(labelbottom=False)
    a2.tick_params(labelbottom=False)

    # 1) 프레임별 조준 속도
    a1.plot(np.arange(n), speed, color=INK2, lw=1.1)
    a1.set_ylim(0, speed.max() * 1.08)
    a1.set_yticks([0, 5, 10], ["0", "5", "10"])
    step_title(a1, "1", "AIM SPEED, FRAME BY FRAME",
               f"how far the crosshair moved in each frame (px) · {n} frames ≈ {n / fps:.0f} s of play")

    # 2) 윈도우: 150프레임씩, 30프레임 간격으로 겹치게 자른다. 5줄에 나눠 그리면 겹치지 않는다.
    lanes = WINDOW // STEP
    for i, s in enumerate(starts):
        y = lanes - 1 - i % lanes
        a2.barh(y, WINDOW, left=s, height=0.72, color=BLUE if i == 0 else PALE,
                edgecolor=SURFACE, lw=2, zorder=2)
        a2.text(s + WINDOW / 2, y, "window 1" if i == 0 else str(i + 1),
                ha="center", va="center", fontsize=9, zorder=3,
                color="white" if i == 0 else INK2, fontweight="bold" if i == 0 else "normal")
    a2.set_ylim(-0.6, lanes - 0.4)
    a2.grid(False)
    step_title(a2, "2", "CUT INTO OVERLAPPING WINDOWS",
               f"{len(starts)} windows · each {WINDOW} frames (≈{WINDOW / fps:.0f} s) · "
               f"the next one starts {STEP} frames (≈{STEP / fps:.0f} s) later")

    # 3) 윈도우마다 확률 1개
    a3.axhline(pmax, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    a3.axhline(pmean, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    a3.scatter(starts + WINDOW / 2, probs, s=DOT, color=BLUE, edgecolor=SURFACE, lw=1.5,
               zorder=3, clip_on=False)
    a3.set_ylim(-0.06, 1.06)
    a3.set_yticks([0, 0.5, 1.0], ["0", "0.5", "1.0"])
    a3.set_xlabel(f"frame ({fps} fps) · each dot sits at the middle of its window", fontsize=10)
    step_title(a3, "3", "THE MODEL SCORES EVERY WINDOW",
               "each window → 105 summary statistics → XGBoost → probability of cheating")

    # 4) 영상 점수: 최댓값 또는 평균
    rx = a3.get_position().x1 + 0.018
    ry = a3.get_position()
    y_of = lambda v: ry.y0 + (v + 0.06) / 1.12 * ry.height
    pt = 1 / 72 / fig.get_figheight()
    fig.text(rx, ry.y1 + 24 * pt, "4  ONE SCORE PER VIDEO", fontsize=10.5, fontweight="bold",
             color=INK2)
    fig.text(rx, ry.y1 + 8 * pt, "two ways to combine the windows", fontsize=10.5, color=MUTED)
    for val, name, t in ((pmax, "window-max rule: highest window", thr["max"]),
                         (pmean, "video-mean rule: mean of all windows", thr["mean"])):
        dec = 4 if val > 0.99 else 2
        verdict = "flagged" if val > t else "not flagged"
        cmp = ">" if val > t else "<"
        fig.text(rx, y_of(val), f"{val:.{dec}f}", fontsize=15, fontweight="bold", va="center")
        fig.text(rx, y_of(val) - 0.026, f"{name}\n{cmp} threshold {t:.{dec}f} → {verdict}",
                 fontsize=10, color=INK2, va="top", linespacing=1.4)

    fig.text(0.07, 0.945, "What is a window? One video is scored many times, then reduced to one score",
             fontsize=15, fontweight="bold")
    fig.text(0.07, 0.905, "real example: one cheat video from the holdout set",
             fontsize=10.5, color=MUTED)
    fig.savefig(OUT / "window.png", dpi=200)
    plt.close(fig)


# ---------- 그림 2: 분할 시드에 따른 홀드아웃 적발 수 ----------
def fig_threshold_seed():
    d = json.loads((ROOT / "threshold" / "threshold_check.json").read_text(encoding="utf-8"))
    n_cheat, n_normal, n_seeds = d["n_cheat"], d["n_normal"], d["n_seeds"]
    rows = [("Window max", d["pmax"]), ("Video mean", d["pmean"])]

    fig = plt.figure(figsize=(12, 5.6))
    ax = fig.add_axes([0.20, 0.13, 0.775, 0.50])
    ax.set_xlim(0, n_cheat)
    ax.set_xticks([0, 10, 20, 30, 40, n_cheat], ["0", "10", "20", "30", "40", str(n_cheat)])
    clean(ax)
    gap = 2.3
    for r, (name, v) in enumerate(rows):
        base = (len(rows) - 1 - r) * gap
        tp, fp = v["tp_by_seed"], v["fp_by_seed"]
        dot_row(ax, base, tp, BASE, 0.25)
        ax.text(-1.1, base + 0.30, name, ha="right", va="center", fontsize=12, fontweight="bold")
        ax.text(-1.1, base - 0.04, f"{min(tp)}–{max(tp)} caught", ha="right", va="center",
                fontsize=10.5, color=INK2)
        ax.text(-1.1, base - 0.36, f"false positives {min(fp)}–{max(fp)} of {n_normal}",
                ha="right", va="center", fontsize=10, color=MUTED)
        # 분할 20회 평균 임계값을 썼을 때
        avg = v["tp_avg"]
        ax.vlines(avg, base - 0.44, base - 0.14, color=BLUE, lw=2.5, zorder=4)
        ax.text(avg, base - 0.52, f"averaged threshold: {avg}", ha="center", va="top",
                fontsize=10, color=INK2)
    ax.set_ylim(-0.95, gap + 1.75)
    ax.set_xlabel(f"holdout cheat videos caught (of {n_cheat})", fontsize=10)

    lo, hi = min(rows[0][1]["tp_by_seed"]), max(rows[0][1]["tp_by_seed"])
    x0 = ax.get_position().x0
    t = fig.text(x0, 0.745, f"{lo}–{hi}", fontsize=30, color=INK, fontweight="bold")
    fig.canvas.draw()
    w = t.get_window_extent().width / fig.bbox.width
    fig.text(x0 + w + 0.014, 0.752, f"of {n_cheat} cheat videos caught by the window-max rule,\n"
             "depending only on which split seed set the threshold",
             fontsize=10.5, color=INK2, linespacing=1.4)
    header(fig, "Same model, same videos: the split seed alone moves the result",
           f"threshold = highest normal-video score from one CV split · {n_seeds} seeds · "
           "1 dot = 1 seed · blue mark = threshold averaged over all seeds")
    fig.savefig(OUT / "threshold_seed.png", dpi=200)
    plt.close(fig)


# ---------- 그림 3: 전체 영상 중첩 교차검증 ----------
def fig_full_cv():
    s = json.loads((ROOT / "pipeline" / "full_cv_summary.json").read_text(encoding="utf-8"))
    per = s["per_seed"]
    n_cheat, n_normal = s["cheats"], s["videos"] - s["cheats"]
    rows = [("max", "avg", "Window max", "averaged threshold"),
            ("max", "single", "Window max", "single-split threshold"),
            ("mean", "avg", "Video mean", "averaged threshold"),
            ("mean", "single", "Video mean", "single-split threshold")]
    panels = [("RECALL", f"cheat videos caught, of {n_cheat}", "recall", 100,
               [0, 25, 50, 75, 100], lambda x: f"{x:.0f}%"),
              ("FALSE POSITIVE RATE", f"normal videos flagged, of {n_normal}", "fpr", 1.5,
               [0, 0.5, 1.0, 1.5], lambda x: f"{x:.1f}%")]

    fig = plt.figure(figsize=(12, 6.6))
    gs = fig.add_gridspec(1, 2, left=0.215, right=0.975, top=0.655, bottom=0.07, wspace=0.13)
    gap = 1.45
    for i, (name, sub, key, xmax, ticks, fmt) in enumerate(panels):
        ax = fig.add_subplot(gs[i])
        ax.set_xlim(0, xmax)
        ax.set_xticks(ticks, [fmt(t) for t in ticks])
        clean(ax)
        for r, (rule, method, l1, l2) in enumerate(rows):
            base = (len(rows) - 1 - r) * gap
            vals = [p[key] * 100 for p in per if p["rule"] == rule and p["method"] == method]
            dot_row(ax, base, vals, BLUE if r == 0 else BASE, 0.27)
            m = float(np.mean(vals))
            ax.vlines(m, base - 0.30, base - 0.14, color=INK, lw=2, zorder=4)
            ax.text(m, base - 0.36, f"mean {fmt(m)}", ha="center", va="top", fontsize=10,
                    color=INK2)
            if i == 0:
                ax.text(-0.04 * xmax, base + 0.24, l1, ha="right", va="center", fontsize=12,
                        fontweight="bold" if r == 0 else "normal")
                ax.text(-0.04 * xmax, base - 0.14, l2, ha="right", va="center", fontsize=10.5,
                        color=INK2)
        ax.set_ylim(-0.85, (len(rows) - 1) * gap + 1.0)
        x0 = ax.get_position().x0
        tn = fig.text(x0, 0.842, name, fontsize=10.5, color=INK2, fontweight="bold")
        best = [p[key] * 100 for p in per if p["rule"] == "max" and p["method"] == "avg"]
        fig.canvas.draw()
        fig.text(x0 + tn.get_window_extent().width / fig.bbox.width + 0.012, 0.842, sub,
                 fontsize=10.5, color=MUTED)
        t = fig.text(x0, 0.715, fmt(np.mean(best)), fontsize=30, color=INK, fontweight="bold")
        fig.canvas.draw()
        fig.text(x0 + t.get_window_extent().width / fig.bbox.width + 0.014, 0.722,
                 "window max +\naveraged threshold", fontsize=10.5, color=INK2, linespacing=1.4)
    header(fig, f"All {s['videos']} videos, nested cross-validation: four ways to make the call",
           f"5-fold · threshold set inside training folds only · {s['outer_seeds']} split seeds · "
           "1 dot = 1 seed")
    fig.savefig(OUT / "full_cv.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", help="fairplay.db 경로. 주면 window_example.json을 다시 만든다.")
    args = ap.parse_args()
    if args.db:
        export_example(args.db)
    fig_window()
    fig_threshold_seed()
    fig_full_cv()
    print("saved:", sorted(p.name for p in OUT.glob("*.png")))
