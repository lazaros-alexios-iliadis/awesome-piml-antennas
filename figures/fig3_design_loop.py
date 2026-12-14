from schemdraw import flow
import schemdraw.elements as elm
from common import drawing, save, COL

d = drawing()
spec = d.add(flow.Start(w=6, h=1.2).fill(COL['grey']).label('Specifications\n(band, gain, SLL, scan range, size)'))
d.add(flow.Arrow().down(0.7))
init = d.add(flow.Box(w=6, h=1.0).fill(COL['blue']).label('Initial design parameters $\\mathbf{x}$'))
d.add(flow.Arrow().down(0.7))
ev = d.add(flow.Box(w=6, h=1.0).fill(COL['amber']).label('Evaluate response $f(\\mathbf{x})$'))
d.add(flow.Arrow().down(0.7))
dec = d.add(flow.Decision(w=4.2, h=2.0, S='Yes', W='No').fill('white').label('Specifications\nmet?'))
d.add(flow.Arrow().down(0.7))
d.add(flow.Start(w=6, h=1.0).fill(COL['grey']).label('Final design'))

opt = d.add(flow.Box(w=3.6, h=1.3).at((-5.6, dec.W[1])).anchor('center').fill(COL['blue']).label('Optimizer update\n$\\mathbf{x} \\leftarrow \\mathbf{x} + \\Delta\\mathbf{x}$'))
d.add(flow.Arrow().at(dec.W).to(opt.E))
d.add(flow.Wire('|-', arrow='->').at(opt.N).to(ev.W))

# the three evaluation options on the right
opts = [
    ('Full-wave solver (MoM, FEM, FDTD)\naccurate, minutes to hours per evaluation', COL['red']),
    ('Data-driven surrogate\nfast, needs many full-wave samples,\nmay give unphysical predictions', COL['grey']),
    ('Physics-informed ML model\nfast, physics reduces data needs\nand enforces physical consistency', COL['green']),
]
xo, h = 7.6, 1.45
y_top = init.N[1] + 0.2
bx = []
for i, (t, c) in enumerate(opts):
    b = d.add(flow.Box(w=6.2, h=h, anchor='N').at((xo, y_top - i * (h + 0.35))).fill(c).label(t))
    bx.append(b)
    d.add(flow.Line().at(ev.E).to(b.W).linestyle(':'))
d.add(elm.Label().at((xo, bx[-1].S[1] - 0.45)).label('Options for the evaluation step', fontsize=9))
save(d, 'fig3_design_loop')
