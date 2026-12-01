"""A short explainer of the music-rec project, animated with Manim (the engine behind 3Blue1Brown's videos).

Two versions share one set of scenes:
  Explainer  silent, with a caption line          manim -r 1920,1080 --fps 30 video/explainer.py Explainer --media_dir video/media
  Narrated   voiced, timed to the narration       python video/synthesize.py && manim ... video/explainer.py Narrated ...

Every number on screen is a measured result from this project; the "space of music" picture is a sketch.
"""
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from manim import *

config.background_color = "#0e0e10"
FONT = "Helvetica Neue"
SOFT = "#c9c9c9"
AUDIO = Path(__file__).parent / "audio"


def T(text, size=32, color=WHITE, **kw):
    return Text(text, font=FONT, font_size=size, color=color, **kw)


class Explainer(Scene):
    NARRATE = False

    # ---------- a beat is one narrated line (or, silently, one caption) and the animation that goes with it
    @contextmanager
    def beat(self, key, caption=None, hold=2.4, pad=0.35):
        if self.NARRATE:
            self.add_sound(str(AUDIO / f"{key}.wav"))
            length = self.durations[key]
        else:
            if caption:
                self.caption(caption)
            length = None
        self._start = self.renderer.time
        t0 = self.renderer.time
        yield
        if self.NARRATE:
            left = t0 + length + pad - self.renderer.time
        else:
            left = hold if caption else 0.2
        if left > 0.05:
            self.wait(left)

    def until(self, seconds):
        """Wait until this many seconds into the current beat (narrated version only)."""
        left = self._start + seconds - self.renderer.time
        if self.NARRATE and left > 0.05:
            self.wait(left)

    def caption(self, text):
        new = T(text, 28, SOFT)
        if new.width > 12.4:  # never let a caption run off the frame
            new.scale_to_fit_width(12.4)
        new.to_edge(DOWN, buff=0.55)
        old = getattr(self, "_cap", None)
        anims = [FadeIn(new, shift=UP * 0.15)]
        if old is not None:
            anims.append(FadeOut(old, shift=UP * 0.15))
        self.play(*anims, run_time=0.6)
        self._cap = new

    def wipe(self):
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.7)
        self._cap = None

    def construct(self):
        self.durations = json.loads((AUDIO / "durations.json").read_text()) if self.NARRATE else {}
        self._start = 0.0
        self.title()
        self.ratings()
        self.what_predicts()
        self.space()
        self.scale_and_songs()
        self.did_not_work()
        self.app()
        self.outro()

    # ---------- 1
    def title(self):
        t = T("Teaching a machine your taste in music", 46, weight=BOLD)
        s = T("one day of experiments", 28, BLUE_B).next_to(t, DOWN, buff=0.4)
        with self.beat("title", hold=0):
            self.play(Write(t), run_time=1.8)
            self.play(FadeIn(s, shift=UP * 0.2))
            if not self.NARRATE:
                self.wait(1.4)
        self.wipe()

    # ---------- 2
    def ratings(self):
        counts = [14, 26, 42, 75, 121, 227, 208, 198, 82, 18]  # this listener's RateYourMusic ratings, 1 to 10
        w, gap, h = 0.62, 0.16, 3.6
        bars = VGroup()
        for i, c in enumerate(counts):
            b = Rectangle(width=w, height=h * c / max(counts), stroke_width=0, fill_color=BLUE, fill_opacity=0.9)
            b.move_to(RIGHT * i * (w + gap), aligned_edge=DOWN)
            bars.add(b)
        bars.move_to(ORIGIN + UP * 0.5)
        base = bars.get_bottom()[1]
        for b in bars:
            b.align_to(base * UP, DOWN)
        labels = VGroup(*[T(str(i + 1), 24, SOFT).next_to(b, DOWN, buff=0.15) for i, b in enumerate(bars)])
        head = T("1,011 ratings", 40, weight=BOLD).to_edge(UP, buff=0.7)
        with self.beat("ratings", "It starts with one listener's ratings, 1 to 10.", hold=1.6):
            self.play(FadeIn(head, shift=DOWN * 0.2), FadeIn(labels))
            self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.08), run_time=1.8)
        with self.beat("goal", "The goal: predict the rating for music they haven't heard.", hold=2.0):
            self.play(bars[8:].animate.set_fill(YELLOW), bars[:4].animate.set_fill(GREY_D))
        self.wipe()

    # ---------- 3
    def what_predicts(self):
        head = T("What predicts a rating for an artist you've never rated?", 34, weight=BOLD).to_edge(UP, buff=0.6)
        rows = [("bar_audio", "How it sounds (audio)", 0.13, GREY_B), ("bar_small", "A small text model", 0.26, BLUE_E),
                ("bar_llm", "A large language model", 0.50, BLUE_C), ("bar_listeners", "Other listeners' ratings", 0.66, YELLOW),
                ("bar_claude", "Claude, reading the ratings", 0.70, TEAL_B)]
        x0, full, top = -1.2, 6.2, 1.9
        axis = Line([x0, top + 0.55, 0], [x0, top - 4.45, 0], color=GREY_D, stroke_width=2)
        note = T("rank correlation with the real ratings (1.0 would be perfect)", 20, GREY_B).next_to(axis, DOWN, buff=0.15).shift(RIGHT * 2.6)
        with self.beat("question", hold=0):
            self.play(FadeIn(head, shift=DOWN * 0.2))
            self.play(Create(axis), FadeIn(note))
        bars = {}
        for k, (key, name, v, col) in enumerate(rows):
            y = top - k * 0.92
            lab = T(name, 26, SOFT)
            lab.next_to([x0, y, 0], LEFT, buff=0.25)
            bar = Rectangle(width=full * v, height=0.5, stroke_width=0, fill_color=col, fill_opacity=0.95)
            bar.move_to([x0, y, 0], aligned_edge=LEFT)
            val = T(f"{v:.2f}", 26, col, weight=BOLD).next_to(bar, RIGHT, buff=0.2)
            bars[key] = bar
            with self.beat(key, hold=0):
                self.play(FadeIn(lab, shift=RIGHT * 0.2), GrowFromEdge(bar, LEFT), run_time=0.8)
                self.play(FadeIn(val), run_time=0.3)
        with self.beat("lesson", "What people do with music says more than how it sounds.", hold=2.6):
            self.play(Indicate(bars["bar_listeners"], color=YELLOW, scale_factor=1.06), run_time=1.2)
        self.wipe()

    # ---------- 4
    def space(self):
        rng = np.random.default_rng(3)
        O = np.array([-0.2, 0.3, 0.0])
        pts = []
        for ang, n in ((35, 9), (105, 8), (200, 9), (290, 8)):
            for _ in range(n):
                a, r = np.radians(ang + rng.normal(0, 16)), 2.0 + rng.normal(0, 0.35)
                pts.append([r * np.cos(a) * 1.25, r * np.sin(a) * 0.95, 0])
        pts += [[rng.uniform(-3, 3), rng.uniform(-2.2, 2.2), 0] for _ in range(8)]
        pts = np.array(pts)
        self.theta = ValueTracker(np.radians(62))
        way = lambda: np.array([np.cos(self.theta.get_value()), np.sin(self.theta.get_value()), 0])

        def colour(p):
            return interpolate_color(ManimColor("#22445e"), YELLOW, float(np.clip((p @ way() + 2.4) / 4.8, 0, 1)))

        dots = VGroup(*[Dot(O + p, radius=0.075, color=GREY_B) for p in pts])
        self.dots = dots
        with self.beat("points", "Picture every album as a point. Albums loved by the same people sit together.", hold=2.6):
            self.until(1.6)
            self.play(LaggedStart(*[FadeIn(d, scale=0.3) for d in dots], lag_ratio=0.04), run_time=2.4)

        arrow = always_redraw(lambda: Arrow(O, O + 2.0 * way(), buff=0, color=YELLOW, stroke_width=7, max_tip_length_to_length_ratio=0.12))
        you = always_redraw(lambda: T("you", 28, YELLOW, weight=BOLD).move_to(O + 2.35 * way()))
        self.arrow, self.you = arrow, you
        with self.beat("arrow", "A listener is a direction in that space.", hold=1.4):
            self.play(GrowArrow(arrow), FadeIn(you))

        formula = Text("predicted rating  =  you · album", font=FONT, font_size=34, t2c={"you": YELLOW, "album": BLUE_B}).to_edge(UP, buff=0.55)
        w0 = way()
        j = int(np.argmax(pts @ np.array([np.cos(np.radians(105)), np.sin(np.radians(105)), 0])))
        foot = O + (pts[j] @ w0) * w0
        guide = DashedLine(O - 0.6 * w0, O + 3.0 * w0, color=YELLOW, stroke_width=2, dash_length=0.1).set_opacity(0.45)
        drop = DashedLine(dots[j].get_center(), foot, color=WHITE, stroke_width=3, dash_length=0.08)
        mark = Dot(foot, radius=0.06, color=WHITE)
        with self.beat("dot", "The further an album lies along your arrow, the higher its predicted rating.", hold=2.4):
            self.play(*[d.animate.set_color(colour(p)) for d, p in zip(dots, pts)], run_time=1.0)
            for d, p in zip(dots, pts):
                d.add_updater(lambda m, p=p: m.set_color(colour(p)))
            self.play(Create(guide), Create(drop), FadeIn(mark, scale=0.4), run_time=1.0)
            self.until(3.6)
            self.play(Write(formula), run_time=1.0)
        self.play(FadeOut(guide), FadeOut(drop), FadeOut(mark), run_time=0.4)

        k = int(np.argmax(pts @ np.array([np.cos(np.radians(20)), np.sin(np.radians(20)), 0])))
        ring = Circle(radius=0.22, color=WHITE, stroke_width=4).move_to(dots[k])
        tag = T("a new rating: 10", 24, WHITE).next_to(ring, RIGHT, buff=0.2)
        with self.beat("nudge", "Each new rating nudges the arrow; every prediction updates in milliseconds.", hold=2.6):
            self.play(Create(ring), FadeIn(tag, shift=LEFT * 0.2))
            self.until(1.7)
            self.play(self.theta.animate.set_value(np.radians(40)), run_time=1.6)
        self.play(FadeOut(ring), FadeOut(tag), FadeOut(formula), run_time=0.5)

    # ---------- 5
    def scale_and_songs(self):
        plane = VGroup(self.dots, self.arrow, self.you)
        for d in self.dots:
            d.clear_updaters()
        self.arrow.clear_updaters()
        self.you.clear_updaters()
        n = ValueTracker(0)
        num = always_redraw(lambda: T(f"{int(n.get_value()):,}", 54, YELLOW, weight=BOLD).move_to(RIGHT * 3.3 + UP * 1.7))
        unit = T("listens", 30, SOFT).move_to(RIGHT * 3.3 + UP * 0.95)
        who = T("from 104,391 people on ListenBrainz", 24, GREY_B).move_to(RIGHT * 3.3 + UP * 0.4)
        with self.beat("listens", "Ratings cover albums. Listening history covers songs, on a different scale.", hold=1.6):
            self.play(plane.animate.scale(0.78).move_to(LEFT * 3.4 + UP * 0.45), run_time=1.2)
            self.until(4.7)
            self.add(num)
            self.play(FadeIn(unit), n.animate.set_value(3_070_833_181), run_time=2.4, rate_func=rate_functions.ease_out_cubic)
            self.play(FadeIn(who), run_time=0.5)

        rng = np.random.default_rng(5)
        songs = VGroup()
        for d in self.dots:
            for _ in range(3):
                off = np.array([rng.normal(0, 0.16), rng.normal(0, 0.16), 0])
                songs.add(Dot(d.get_center() + off, radius=0.03, color=d.get_color()).set_opacity(0.9))
        with self.beat("shared", "Trained on it, albums and their songs land in one shared space.", hold=2.2):
            self.play(LaggedStart(*[FadeIn(s, scale=0.2) for s in songs], lag_ratio=0.005), run_time=1.8)

        res = VGroup(T("arrow fitted on album ratings,", 26, SOFT), T("tested on songs rated separately:", 26, SOFT),
                     T("0.58", 60, TEAL_B, weight=BOLD)).arrange(DOWN, buff=0.22).move_to(RIGHT * 3.3 + DOWN * 1.35)
        with self.beat("transfer", "What it learns from album ratings carries over to individual songs.", hold=2.8):
            self.play(FadeIn(res[:2], shift=UP * 0.2))
            self.until(6.6)
            self.play(FadeIn(res[2], scale=1.3))
        self.wipe()

    # ---------- 6
    def did_not_work(self):
        head = T("Not everything helped", 40, weight=BOLD).to_edge(UP, buff=0.7)
        items = [("Fine-tuning the language model", "0.49 vs 0.50"), ("A text model 4x the size", "0.49 vs 0.50"),
                 ("Adding audio to the text model", "+0.01")]
        cards = VGroup()
        for name, v in items:
            box = RoundedRectangle(width=3.9, height=2.3, corner_radius=0.18, color=GREY_C, stroke_width=2)
            a = Paragraph(*self.wrap(name, 16), font=FONT, font_size=26, color=SOFT, alignment="center", line_spacing=0.9).move_to(box.get_center() + UP * 0.2)
            b = T(v, 30, WHITE, weight=BOLD).move_to(box.get_center() + DOWN * 0.7)
            cards.add(VGroup(box, a, b))
        cards.arrange(RIGHT, buff=0.45).move_to(UP * 0.25)
        marks = [Cross(Square(0.34), stroke_color=RED, stroke_width=6).move_to(c[0].get_corner(UR) + LEFT * 0.34 + DOWN * 0.34) for c in cards]
        with self.beat("failed", hold=0):
            self.play(FadeIn(head, shift=DOWN * 0.2))
            self.until(1.5)
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.3) for c in cards], lag_ratio=0.9), run_time=4.4 if self.NARRATE else 1.6)
            self.until(6.4)
            self.play(LaggedStart(*[AnimationGroup(Create(m), c[0].animate.set_stroke(RED_E), c[2].animate.set_color(RED_B))
                                    for m, c in zip(marks, cards)], lag_ratio=0.3), run_time=1.6)
        with self.beat("failed2", "More modelling barely moved the numbers. More data about listeners did.", hold=3.0):
            pass
        self.wipe()

    @staticmethod
    def wrap(text, width):
        out, line = [], ""
        for word in text.split():
            if len(line) + len(word) + 1 > width and line:
                out.append(line)
                line = word
            else:
                line = (line + " " + word).strip()
        return out + [line]

    # ---------- 7
    def app(self):
        def card(colour, title, artist, score):
            cover = Square(3.1, stroke_color=WHITE, stroke_width=3, fill_color=colour, fill_opacity=1)
            shadow = Square(3.1, stroke_width=0, fill_color=BLUE_D, fill_opacity=1).shift(RIGHT * 0.16 + DOWN * 0.16)
            art = VGroup(*[Circle(radius=r).set_fill(opacity=0).set_stroke(WHITE, 2, opacity=0.3) for r in (0.35, 0.7, 1.05, 1.4)]).move_to(cover)
            stick = Circle(radius=0.48, stroke_color=WHITE, stroke_width=3, fill_color="#ff4a1c", fill_opacity=1).move_to(cover.get_corner(UR))
            sc = T(score, 26, BLACK, weight=BOLD).move_to(stick)
            sleeve = VGroup(shadow, cover, art, stick, sc).move_to(LEFT * 3.3 + UP * 0.5)
            t = T(title, 38, WHITE, weight=BOLD)
            a = T(artist, 24, SOFT)
            text = VGroup(t, a).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to(RIGHT * 1.9 + UP * 1.35, aligned_edge=LEFT).shift(LEFT * 2.2)
            return sleeve, text

        row = VGroup()
        for i in range(10):
            sq = Square(0.56, stroke_color=WHITE, stroke_width=2.5, fill_opacity=0)
            row.add(VGroup(sq, T(str(i + 1), 22, WHITE).move_to(sq)))
        row.arrange(RIGHT, buff=0).move_to(RIGHT * 2.5 + DOWN * 0.35)

        s1, t1 = card("#6b5a3e", "TRACK A – SOLO DANCER", "Charles Mingus", "8.7")
        s2, t2 = card("#3d6b4f", "UM GOSTO DE SOL", "Milton Nascimento & Lô Borges", "8.4")
        with self.beat("app", "The result is an app called The Crate: one song, a preview, a 1 to 10 row.", hold=2.0):
            self.until(0.3)
            self.play(FadeIn(s1, shift=DOWN * 0.3), FadeIn(t1, shift=LEFT * 0.3))
            self.until(4.6)
            self.play(FadeIn(row, shift=UP * 0.2))
        with self.beat("rate", "1,947 songs in the queue so far, re-ranked after every rating.", hold=2.8):
            self.play(row[9][0].animate.set_fill(YELLOW, opacity=1), row[9][1].animate.set_color(BLACK), run_time=0.5)
            self.wait(0.4)
            self.play(s1.animate.shift(RIGHT * 9).rotate(-0.4).set_opacity(0), FadeOut(t1),
                      row[9][0].animate.set_fill(YELLOW, opacity=0), row[9][1].animate.set_color(WHITE), run_time=0.8)
            self.play(FadeIn(s2, shift=DOWN * 0.4), FadeIn(t2, shift=LEFT * 0.3), run_time=0.7)
        self.wipe()

    # ---------- 8
    def outro(self):
        a = T("Next: harder training examples,", 36, weight=BOLD)
        b = T("and more ratings.", 36, YELLOW, weight=BOLD)
        g = VGroup(a, b).arrange(DOWN, buff=0.3)
        with self.beat("outro", hold=0):
            self.play(FadeIn(g, shift=UP * 0.2))
            if not self.NARRATE:
                self.wait(2.2)
        self.wait(0.6)
        self.play(FadeOut(g))


class Narrated(Explainer):
    """The same scenes, voiced: each beat lasts as long as its narration line."""

    NARRATE = True
