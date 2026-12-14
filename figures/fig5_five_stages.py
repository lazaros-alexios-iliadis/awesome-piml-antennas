import csv
from schemdraw import flow
import schemdraw.elements as elm
from common import drawing, save, STAGE

SHOW_COUNTS = False

csv_path = 'papers.csv'
rows = [r for r in csv.DictReader(open(csv_path, encoding='utf-8')) if r['section'] in ('element', 'array', 'meta', 'em')]
N = len(rows)
count = {k: sum(1 for r in rows if r[f'stage_{k}']) for k in ('problem', 'data', 'architecture', 'loss', 'optimization')}

stages = [
    ('P', 'problem', '1. Problem',
     'Choice of what to learn\nand how to pose it:\nsymmetries, reduced\nor decomposed models',
     'Reduced-order and\nlatent models,\nnon-dimensional\nformulations',
     'AEP / ABEM\ndecomposition, coupled-\ndipole RIS models,\nspace mapping'),
    ('D', 'data', '2. Data',
     'Data that carry physics:\ncurated, augmented or\nmulti-fidelity samples,\nphysics-guided sampling',
     'Multi-fidelity and\ntransfer learning,\nphysics-based\naugmentation',
     'Coarse-mesh and\ncircuit models,\npattern superposition'),
    ('A', 'architecture', '3. Architecture',
     'Inductive biases:\nknown operators,\nequivariance and\nconservation in layers',
     'Knowledge-based NNs,\nneural operators\n(FNO, DeepONet),\ngraph networks',
     'Neuro-TF models,\narray-theory decoders,\nPI-GNNs'),
    ('L', 'loss', '4. Loss',
     'Penalties on governing-\nequation residuals,\nboundary conditions\nand constraints',
     'PINNs, PI-DeepONet,\nPINO, constraint\nregularization',
     "Maxwell / BC residuals,\narray-factor and\npassivity terms,\nphysics-aware GANs"),
    ('O', 'optimization', '5. Optimization',
     'Physics-aware training:\nconstrained optimization,\nloss balancing,\nsolver in the loop',
     'Adaptive / NTK-based\nloss weighting, causal\ntraining, differentiable\nsimulators',
     'Differentiable FDTD\nand MoM, adjoint\nsensitivities'),
]

d = drawing(fontsize=9)
w, gap = 3.5, 0.55
xs = [i * (w + gap) for i in range(5)]
top = []
for (k, key, name, *_), x in zip(stages, xs):
    lab = f'{name}\n{count[key]} of {N} studies' if SHOW_COUNTS else name
    b = d.add(flow.Box(w=w, h=1.0 if not SHOW_COUNTS else 1.25, anchor='N').at((x, 0)).fill(STAGE[k]).label(lab, fontsize=10))
    top.append(b)
for a, b in zip(top[:-1], top[1:]):
    d.add(flow.Arrow().at(a.E).to(b.W))

rowh, rowgap = 1.9, 0.45
row_y = []
for (k, key, name, how, meth, ex), b in zip(stages, top):
    prev = b
    ys = []
    for i, (txt, style) in enumerate([(how, 'plain'), (meth, 'method'), (ex, 'example')]):
        y = prev.S[1] - (0.5 if i == 0 else rowgap)
        if style == 'plain':
            box = flow.Box(w=w, h=rowh, anchor='N').at((b.S[0], y)).fill('white').label(txt)
        elif style == 'method':
            box = flow.Box(w=w, h=rowh, anchor='N').at((b.S[0], y)).fill(STAGE[k]).label(txt, fontsize=8.5)
        else:
            box = flow.RoundBox(w=w, h=rowh, anchor='N').at((b.S[0], y)).fill(STAGE[k]).label(txt, fontsize=8.5)
        box = d.add(box)
        d.add(flow.Line().at(prev.S).to(box.N).linestyle('--'))
        ys.append(box.center[1])
        prev = box
    row_y = ys

xl = xs[0] - w / 2 - 0.25
d.add(elm.Label().at((xl, top[0].center[1])).label('Stage', halign='right', fontsize=9))
for y, t in zip(row_y, ['Physics\nenters via', 'PIML methods', 'Antenna/EM\nexamples\n(Section 4)']):
    d.add(elm.Label().at((xl, y)).label(t, halign='right', fontsize=9))
save(d, 'fig4_five_stages')
