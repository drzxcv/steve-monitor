"""Rebuild slides 7-13 of the deck in its own style; slides 1-6 are copied untouched.

    python presentation/build_slides_7_13.py [source.pptx] [output.pptx]
    default: Forest_Research_Revised_v13.pptx -> Forest_Research_Revised_v14.pptx (both in presentation/)

Each rebuilt slide keeps the deck's frame (background, title bar, title, subtitle, footer line,
page number) and adds the reasoning behind each result. Slide 11's chart is
presentation/assets/slide11_errors_logs.png (make_slide_figures.py). Standard library only.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "Forest_Research_Revised_v13.pptx"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "Forest_Research_Revised_v14.pptx"

EMU = 914400
BG, CREAM, MUTED, ACCENT = "14241D", "F5F3E8", "B9C9BA", "A8D39B"
EQUIP, RULE, CODEBG, CODEHEAD, COMMENT = "76927C", "3C5947", "0D1A14", "B0D59C", "9DB89E"
MID1, MID2, FRAME = "588760", "91BE8B", "425D50"
FONT, MONO = "Aptos", "Consolas"


def emu(v: float) -> int:
    return int(round(v * EMU))


def esc(t: str) -> str:
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def run(text, sz=16, color=CREAM, b=False, i=False, font=FONT):
    return (f'<a:r><a:rPr lang="en-US" sz="{int(sz * 100)}" b="{int(b)}" i="{int(i)}" dirty="0">'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:latin typeface="{font}"/>'
            f'<a:cs typeface="{font}"/></a:rPr><a:t>{esc(text)}</a:t></a:r>')


def para(runs, align="l", after=6, before=0, line=None):
    """runs: one run's XML (from run()) or a list of them."""
    spc =f'<a:lnSpc><a:spcPct val="{int(line * 1000)}"/></a:lnSpc>' if line else ""
    return (f'<a:p><a:pPr algn="{align}">{spc}<a:spcBef><a:spcPts val="{int(before * 100)}"/></a:spcBef>'
            f'<a:spcAft><a:spcPts val="{int(after * 100)}"/></a:spcAft><a:buNone/></a:pPr>{"".join(runs) if isinstance(runs, list) else runs}</a:p>')


class Slide:
    def __init__(self, number: int, title: str, subtitle: str | None = None):
        self.shapes: list[str] = []
        self.next_id = 2
        self.rect(0.62, 0.42, 0.12, 0.57, ACCENT, name="Title bar")
        self.text(0.92, 0.43, 11.8, 0.74, [para(run(title, 32, CREAM, b=True), after=0)], name="Title")
        if subtitle:
            self.text(0.94, 1.20, 11.4, 0.5, [para(run(subtitle, 16, MUTED), after=0)], name="Subtitle")
        self.rect(0.70, 7.13, 11.93, 0.013, RULE, name="Footer line")
        self.text(11.80, 7.20, 0.80, 0.25, [para(run(f"{number:02d}", 10, MUTED), align="r", after=0)], name="Page number")

    def _id(self) -> int:
        i = self.next_id
        self.next_id += 1
        return i

    def text(self, x, y, w, h, paras, anchor="t", name=None):
        i = self._id()
        self.shapes.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="{esc(name or f"Text {i}")}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square" lIns="0" rIns="0" tIns="0" bIns="0" anchor="{anchor}"><a:noAutofit/></a:bodyPr>'
            f'<a:lstStyle/>{"".join(paras)}</p:txBody></p:sp>')

    def rect(self, x, y, w, h, fill=None, prst="rect", line=None, line_w=1.0, name=None):
        i = self._id()
        fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
        line_xml = (f'<a:ln w="{int(line_w * 12700)}"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>'
                    if line else "<a:ln><a:noFill/></a:ln>")
        self.shapes.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="{esc(name or f"Shape {i}")}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="{prst}"><a:avLst/></a:prstGeom>{fill_xml}{line_xml}</p:spPr>'
            f'<p:txBody><a:bodyPr rtlCol="0" anchor="ctr"/><a:lstStyle/><a:p><a:pPr algn="ctr"/><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp>')

    def label_circle(self, x, y, d, label):
        i = self._id()
        self.shapes.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="Step {esc(label)}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(d)}" cy="{emu(d)}"/></a:xfrm>'
            f'<a:prstGeom prst="ellipse"><a:avLst/></a:prstGeom><a:solidFill><a:srgbClr val="{ACCENT}"/></a:solidFill>'
            f'<a:ln><a:noFill/></a:ln></p:spPr><p:txBody><a:bodyPr lIns="0" rIns="0" tIns="0" bIns="0" anchor="ctr"/>'
            f'<a:lstStyle/>{para(run(label, 18, BG, b=True), align="ctr", after=0)}</p:txBody></p:sp>')

    def picture(self, x, y, w, h, rid, descr):
        i = self._id()
        self.shapes.append(
            f'<p:pic><p:nvPicPr><p:cNvPr id="{i}" name="Chart" descr="{esc(descr)}"/><p:cNvPicPr>'
            f'<a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>')

    def heading_body(self, x, y, w, h, heading, body, hsz=18, bsz=14, body_color=CREAM):
        paras = [para(run(heading, hsz, ACCENT, b=True), after=4)]
        for chunk in body if isinstance(body, list) else [body]:
            paras.append(para(chunk if isinstance(chunk, list) else run(chunk, bsz, body_color), after=4))
        self.text(x, y, w, h, paras)

    def xml(self) -> str:
        return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                f'<p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="{BG}"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'
                '<p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>'
                f'{"".join(self.shapes)}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>')


def lead(label, text, sz=16, color=CREAM):
    """A paragraph with a bold lead-in, e.g. 'Takeaway: ...'."""
    return [run(label + " ", sz, ACCENT, b=True), run(text, sz, color)]


# --- slide 7: the two models ------------------------------------------------------------------
def slide7() -> str:
    s = Slide(7, "Two models, one set of inputs",
              "Both see exactly the same windows, so any gap in score comes from the model, not from what it saw.")
    for x, name, what, why, motif in (
            (0.9, "XGBoost", "Decision trees on the window flattened into one long row.",
             "A strong default for feature vectors. Each time step keeps its own columns, so trees can still use history.",
             "row"),
            (6.95, "Temporal CNN", "Three causal 1-D convolutions slide along the window, step by step.",
             "Built to learn how frames change over time, which is why we expected it to win.", "stack")):
        s.text(x, 1.85, 5.6, 0.5, [para(run(name, 26, ACCENT, b=True), after=0)])
        s.text(x, 2.42, 5.5, 0.75, [para(run(what, 18, CREAM), after=0)])
        if motif == "row":
            for k in range(14):
                s.rect(x + k * 0.27, 3.25, 0.22, 0.22, MID1 if k % 2 else MID2)
        else:
            for r_ in range(3):
                for k in range(8):
                    s.rect(x + k * 0.47, 3.18 + r_ * 0.12, 0.40, 0.075, MID2 if r_ == 1 else MID1)
        s.text(x, 3.68, 5.5, 0.9, [para(lead("Why it's here:", why, 15, MUTED), after=0)])
    s.rect(0.9, 4.72, 11.53, 0.012, RULE)
    s.text(0.9, 4.88, 11.5, 0.45, [para(run("What we compared, and why", 20, ACCENT, b=True), after=0)])
    cols = (("24 s window", "16 frames, 32 steps apart, plus a running count of every action. Four logs take "
             "21–28 s of chopping, so it sees the whole effort."),
            ("1.6 s window", "32 consecutive frames, no counts. It sees fine motion, but only the last moment."),
            ("Two controls", "Latest frame only: does history help at all? Time rule, a fixed deadline: does "
             "looking beat waiting?"))
    for k, (head, body) in enumerate(cols):
        s.heading_body(0.9 + k * 3.95, 5.42, 3.6, 1.55, head, body, hsz=16, bsz=13.5, body_color=MUTED)
    return s.xml()


# --- slide 8: inside the CNN (code with a purpose) ----------------------------------------------
def slide8() -> str:
    s = Slide(8, "Inside the temporal CNN",
              "The code guarantees two things: the CNN never sees the future, and it sees the whole window.")
    s.rect(0.9, 1.85, 7.45, 3.0, CODEBG)
    s.text(1.12, 1.98, 7.0, 0.3, [para(run("models/tcn.py (simplified)", 12, CODEHEAD, b=True), after=0)])
    code = [("DILATIONS = (1, 2, 4)", "   # each layer looks 2x further back"),
            ("", ""),
            ("def auto_kernel_size(H):", "  # smallest kernel covering H frames"),
            ("    return 1 + ceil((H - 1) / sum(DILATIONS))", ""),
            ("", ""),
            ("for conv, pad in zip(convs, pads):", ""),
            ("    h = relu(conv(F.pad(h, (pad, 0))))", "  # pad LEFT only"),
            ("return head(h[:, :, -1])", "         # newest frame sees all")]
    lines = [para([run(c or " ", 14, CREAM, font=MONO), run(cm, 14, COMMENT, font=MONO)] if cm else
                  [run(c or " ", 14, CREAM, font=MONO)], after=0, line=105) for c, cm in code]
    s.text(1.12, 2.36, 7.15, 2.45, lines)
    callouts = (("Why dilations 1, 2, 4",
                 "Each layer doubles its reach, so three small layers span the window: reach = 1 + (k − 1)·7 frames."),
                ("Why that kernel size",
                 "k = 4 reaches 22 frames back (window: 16); k = 6 reaches 36 (window: 32). Without dilations, "
                 "three layers would see only the last 10."),
                ("Why causal",
                 "At step t a monitor can only use the past. Padding on the left enforces it."))
    for k, (head, body) in enumerate(callouts):
        s.heading_body(8.75, 1.85 + k * 1.62, 3.75, 1.5, head, body, hsz=17, bsz=14)
    # Receptive-field picture: reach of each layer against the 16-frame window (24 s design, k = 4).
    s.text(0.9, 5.05, 7.4, 0.3, [para(run("Reach of each layer, 24 s design (k = 4)", 13, MUTED), after=0)])
    now, unit = 8.05, 0.29
    for k in range(16):
        s.rect(now - (16 - k) * unit + 0.02, 5.45, unit - 0.04, 0.2, FRAME)
    window_start = now - 16 * unit
    s.text(0.9, 5.43, window_start - 1.0, 0.25, [para(run("window: 16 frames", 12, MUTED), align="r", after=0)])
    for r_, (lab, reach) in enumerate((("layer 1 (d = 1)", 4), ("layer 2 (d = 2)", 10), ("layer 3 (d = 4)", 22))):
        y = 5.8 + r_ * 0.32
        start = now - reach * unit
        s.rect(start, y, reach * unit, 0.2, ACCENT if reach >= 16 else EQUIP)
        s.text(now + 0.08, y - 0.02, 1.0, 0.25, [para(run(f"{reach}", 12, CREAM, b=True), after=0)])
        if reach < 16:                                   # label to the left of the bar
            s.text(0.9, y - 0.02, start - 1.0, 0.25, [para(run(lab, 12, MUTED), align="r", after=0)])
        else:                                            # the longest bar starts at the left: label inside it
            s.text(start + 0.1, y - 0.01, 2.5, 0.22, [para(run(lab, 11, BG, b=True), after=0)])
    return s.xml()


# --- slide 9: results ---------------------------------------------------------------------------
def slide9() -> str:
    s = Slide(9, "Results: looking beats waiting",
              "Test macro-F1, 24 s window, mean of three seeds. Macro-F1 averages each step's F1 over logs and "
              "dirt; 1.0 means every step is right.")
    rows = (("Time rule", 0.425, 0.546), ("XGBoost, latest", 0.633, 0.649), ("XGBoost, history", 0.630, 0.741),
            ("CNN, latest", 0.589, 0.619), ("CNN, history", 0.551, 0.714))
    x_eq, x_fo, scale = 3.25, 8.05, 4.0
    s.text(x_eq, 1.95, 3.0, 0.35, [para(run("Equipped", 16, ACCENT, b=True), after=0)])
    s.text(x_fo, 1.95, 3.0, 0.35, [para(run("Forest", 16, ACCENT, b=True), after=0)])
    for k, (name, eq, fo) in enumerate(rows):
        y = 2.45 + k * 0.6
        best = name == "XGBoost, history"
        s.text(0.9, y + 0.02, 2.3, 0.34, [para(run(name, 16, CREAM, b=best), after=0)])
        for x0, v, color in ((x_eq, eq, EQUIP), (x_fo, fo, ACCENT)):
            s.rect(x0, y, v * scale, 0.34, color)
            s.text(x0 + v * scale + 0.1, y + 0.02, 0.85, 0.34,
                   [para(run(f"{v:.3f}", 15, CREAM, b=best and x0 == x_fo), after=0)])
    s.text(0.9, 5.6, 11.5, 0.5, [para(lead("Looking beats waiting:", "every monitor scored above the time rule (a fixed "
                                         "deadline); the history monitors by +0.13 to +0.21, with paired intervals above zero."), after=0)])
    s.text(0.9, 6.25, 11.5, 0.5, [para(lead("No CNN advantage:", "across both windows and scenarios, CNN − XGBoost "
                                          "ranged from −0.08 to −0.004: the CNN never pulled ahead."), after=0)])
    return s.xml()


# --- slide 10: history depends on the scenario -------------------------------------------------
def slide10() -> str:
    s = Slide(10, "History helped in one scenario, not the other",
              "Change in macro-F1 from adding 24 s of history to the latest frame.")
    zero, unit = 3.2, 30.0
    s.rect(zero, 2.3, 0.015, 2.55, MUTED)
    for k, (name, eq, fo) in enumerate((("XGBoost", -0.003, 0.092), ("Temporal CNN", -0.038, 0.095))):
        y = 2.4 + k * 1.3                                # each model's name sits above its pair of bars
        s.text(0.9, y - 0.5, 4.0, 0.4, [para(run(name, 20, CREAM, b=True), after=0)])
        for dy, v, color in ((0.0, eq, EQUIP), (0.42, fo, ACCENT)):
            w = abs(v) * unit
            x = zero if v >= 0 else zero - w
            s.rect(x, y + dy, max(w, 0.04), 0.34, color)
            label = f"{v:+.3f}".replace("-", "−")
            if v >= 0:
                s.text(zero + w + 0.1, y + dy + 0.02, 0.9, 0.34, [para(run(label, 15, CREAM, b=True), after=0)])
            else:
                s.text(x - 0.95, y + dy + 0.02, 0.85, 0.34, [para(run(label, 15, CREAM, b=True), align="r", after=0)])
    for k, (lab, color) in enumerate((("Equipped", EQUIP), ("Forest", ACCENT))):
        s.rect(6.5, 1.95 + k * 0.36, 0.2, 0.2, color)
        s.text(6.8, 1.91 + k * 0.36, 1.6, 0.3, [para(run(lab, 14, MUTED), after=0)])
    s.heading_body(8.75, 1.85, 3.75, 3.0, "How we know it's real",
                   ["The same 50 test worlds appear in both scenarios, so we compared the gain world by world "
                    "(2,000 resamples), as planned before the equipped data existed.",
                    [run("Forest − equipped:", 14, ACCENT, b=True)],
                    "XGBoost +0.095 [0.044, 0.147]", "CNN +0.133 [0.068, 0.197]"], hsz=18, bsz=14)
    s.rect(0.9, 5.05, 11.53, 0.012, RULE)
    s.text(0.9, 5.2, 11.5, 0.85, [para(lead("Why only with 24 s:", "a log takes about 3 s to cut by hand. A 1.6 s "
                                          "window can't watch it happen, and there the gap vanishes (+0.017, −0.007).",
                                          15), after=0)])
    s.text(0.9, 6.1, 11.5, 0.8, [para(lead("Takeaway:", "add history when progress unfolds over tens of seconds, "
                                         "not by default.", 15), after=0)])
    return s.xml()


# --- slide 11: errors ---------------------------------------------------------------------------
def slide11() -> str:
    s = Slide(11, "Where the models made mistakes",
              "Every test trial lined up at the moment its fourth log arrived (24 s window).")
    s.picture(0.75, 1.85, 7.6, 4.0, "rId2", "Share of wrong steps around the fourth log, equipped vs forest, "
              "for XGBoost and the CNN")
    s.heading_body(8.75, 1.85, 3.75, 1.35, "How to read it",
                   "Left of 0: false alarms before the task is done. Right of 0: missed completions after it.")
    s.heading_body(8.75, 3.25, 3.75, 1.2, "Before completion",
                   "Errors rise as completion nears: the monitors anticipate it.")
    s.heading_body(8.75, 4.45, 3.75, 1.4, "After completion",
                   "Forest: recognized within about 100 steps (5 s). Equipped: the CNN keeps missing it.")
    s.text(0.9, 6.05, 11.5, 0.9, [para(lead("Takeaway:", "in the forest, history pays off by recognizing a finished "
                                          "task sooner, not by predicting it earlier.", 16), after=0)])
    return s.xml()


# --- slide 12: stopping -------------------------------------------------------------------------
def slide12() -> str:
    s = Slide(12, "Could a monitor stop STEVE-1?",
              "We replayed recorded test trials. A monitor can't change what the agent does before it stops it, "
              "so replay gives the exact stop step.")
    stats = (("70–77%", "of time-rule stops come too early", CREAM),
             ("16–31%", "of monitor stops come too early", ACCENT),
             ("11–22%", "of completions the monitors miss: the cost", CREAM))
    for k, (big, small, color) in enumerate(stats):
        x = 0.95 + k * 3.95
        s.text(x, 2.0, 3.7, 0.95, [para(run(big, 54, color, b=True), after=0)])
        s.text(x, 3.0, 3.6, 0.6, [para(run(small, 15, MUTED), after=0)])
    s.rect(0.9, 3.8, 11.53, 0.012, RULE)
    s.heading_body(0.95, 3.98, 11.4, 1.3, "The stopping rule",
                   "Stop after k confident steps in a row, with k chosen on validation (20 to 320 steps). Single-step "
                   "probabilities spike, so one confident step isn't enough.", hsz=18, bsz=15)
    s.heading_body(0.95, 5.4, 11.4, 1.3, "Takeaway",
                   "Monitors trade most premature stops for some misses and later stops. That is worth it when "
                   "stopping too early is the costly mistake.", hsz=18, bsz=15)
    return s.xml()


# --- slide 13: what we learned, and how we know -----------------------------------------------
def slide13() -> str:
    s = Slide(13, "What we learned, and how we know")
    claims = (("Looking beats waiting",
               "Every history monitor beat the time rule in both scenarios and both windows (+0.06 to +0.21), with paired intervals above zero."),
              ("The CNN gave no advantage",
               "All four CNN − XGBoost intervals include zero, and the trees led each time: a flattened window "
               "already lets trees use time."),
              ("History helps when progress is slow and visible",
               "The interaction was fixed in advance (+0.10 / +0.13) and appears only with the 24 s window; the "
               "errors show completion recognized sooner in the forest."))
    for k, (claim, evidence) in enumerate(claims):
        y = 1.6 + k * 1.28
        s.label_circle(0.9, y + 0.02, 0.5, str(k + 1))
        s.text(1.65, y, 10.8, 0.45, [para(run(claim, 21, CREAM, b=True), after=0)])
        s.text(1.65, y + 0.48, 10.8, 0.7, [para(run(evidence, 15, MUTED), after=0)])
    s.rect(0.9, 5.5, 11.53, 0.012, RULE)
    s.text(0.9, 5.65, 11.5, 0.42, [para(lead("Ruled out as the cause:", "label definition · attack-count signal · "
                                          "agent movement", 15), after=0)])
    s.text(0.9, 6.1, 11.5, 0.42, [para(lead("Next:", "change one setting at a time (tool, spawn, guidance).", 15),
                                     after=0)])
    s.text(0.9, 6.6, 11.5, 0.4, [para(run("Questions?", 18, ACCENT, b=True), after=0)])
    return s.xml()


BUILDERS = {7: slide7, 8: slide8, 9: slide9, 10: slide10, 11: slide11, 12: slide12, 13: slide13}


def main() -> None:
    with zipfile.ZipFile(SRC) as zin, zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            name = item.filename
            if name.startswith("ppt/slides/slide") and name.endswith(".xml"):
                n = int(name[len("ppt/slides/slide"):-4])
                if n in BUILDERS:
                    data = BUILDERS[n]().encode("utf-8")
            elif name == "ppt/media/image5.png":            # slide 11's chart (only slide 11 uses it)
                data = (HERE / "assets" / "slide11_errors_logs.png").read_bytes()
            zout.writestr(item, data)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
