from schemdraw import flow
import schemdraw.elements as elm
from common import drawing, save, COL

d = drawing()
W, H, GAP = 13.6, 1.0, 0.6

def sec(y, text, color):
    return d.add(flow.Box(w=W, h=H, anchor='N').at((0, y)).fill(color).label(text))

def arrow(a, b):
    d.add(flow.Arrow().at(a.S).to(b.N))

y = 0
s1 = sec(y, '1. Introduction: motivation, prior surveys, review methodology, contributions', COL['grey']); y -= H + GAP
s2 = sec(y, '2. Background: B5G requirements, full-wave methods, classical surrogates, data-driven ML', COL['blue']); y -= H + GAP
s3 = sec(y, '3. Five-stage PIML framework: problem, data, architecture, loss, optimization', COL['amber']); y -= H + GAP
s4 = sec(y, '4. Applications of PIML in antenna and array design', COL['green']); y -= H + GAP
for a, b in [(s1, s2), (s2, s3), (s3, s4)]:
    arrow(a, b)

subs = ['4.1 Single-element\nantennas', '4.2 Antenna\narrays', '4.3 Metasurfaces\nand RIS', '4.4 PIML-accelerated\nEM solvers',]
w, gap, h = 3.2, 0.27, 1.3
x0 = -(4 * w + 3 * gap) / 2 + w / 2
boxes = []
for i, t in enumerate(subs):
    x = x0 + i * (w + gap)
    b = d.add(flow.Box(w=w, h=h, anchor='N').at((x, y)).fill(COL['green']).label(t))
    d.add(flow.Line().at((x, s4.S[1])).to(b.N))
    boxes.append(b)
y -= h
yb = y - 0.4
for b in boxes:
    d.add(flow.Line().at(b.S).to((b.S[0], yb)))
d.add(flow.Line().at((boxes[0].S[0], yb)).to((boxes[-1].S[0], yb)))
y = yb - GAP
s5 = sec(y, '5. Discussion and future directions: gaps per stage, benchmarks, code, measurement validation', COL['red']); y -= H + GAP
d.add(flow.Arrow().at((0, yb)).to(s5.N))
s6 = sec(y, '6. Conclusions', COL['grey'])
arrow(s5, s6)

xr = W / 2 + 0.7
y3, y5 = s3.E[1], s5.E[1]
d.add(flow.Line().at(s3.E).to((xr, y3)).linestyle('--'))
d.add(flow.Line().at((xr, y3)).to((xr, y5)).linestyle('--'))
d.add(flow.Arrow().at((xr, y5)).to(s5.E).linestyle('--'))
d.add(elm.Label().at((xr + 0.3, (y3 + y5) / 2)).label('stage tables', rotate=90, fontsize=8))
save(d, 'fig2_roadmap')
