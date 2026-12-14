from schemdraw import flow
from common import drawing, save, COL

d = drawing()
src = d.add(flow.Start(w=7, h=1.3).fill(COL['grey'])
            .label('Literature search\nIEEE Xplore, Scopus, Google Scholar'))
d.add(flow.Arrow().down(0.8))
q = d.add(flow.Box(w=10.5, h=1.5).fill(COL['blue']).label(
    'Keyword queries: physics-informed / physics-aware / knowledge-based\n'
    '× antenna, array, metasurface, RIS, electromagnetic solver'))

# two tracks
J = (q.S[0], q.S[1] - 0.6)
d.add(flow.Line().at(q.S).to(J))
a1 = d.add(flow.Box(w=5.2, h=1.0, anchor='N').at((-4.5, q.S[1] - 1.3))
           .fill(COL['green']).label('Antenna / EM applications'))
m1 = d.add(flow.Box(w=5.2, h=1.0, anchor='N').at((4.5, q.S[1] - 1.3))
           .fill(COL['purple']).label('PIML methods'))

d.add(flow.Wire('-|', arrow='->').at(J).to(a1.N))
d.add(flow.Wire('-|', arrow='->').at(J).to(m1.N))

def tier(prev, text, color):
    d.add(flow.Arrow().at(prev.S).down(0.6))
    return d.add(flow.Box(w=5.2, h=0.9).fill(color).label(text))

t = tier(a1, 'Tier 1: journals, IF > 2', COL['green'])
a_end = tier(t, 'Tier 2: flagship conferences', COL['green'])
t = tier(m1, 'Tier 1: NeurIPS, ICML, ICLR', COL['purple'])
m_end = tier(t, 'Tier 2: journals, IF > 2', COL['purple'])

# excluded box in the middle
ex = d.add(flow.Box(w=3.0, h=1.6).at((0, a_end.S[1] + 1.6)).anchor('center')
           .fill(COL['red']).label('Screened out\nIF < 2, preprints,\nworkshops'))
d.add(flow.Arrow().at(J).to(ex.N).linestyle('--'))

# merge
y = a_end.S[1] - 0.9
inc = d.add(flow.Box(w=7.0, h=1.2, anchor='N').at((0, y)).fill(COL['amber']).label(
    'Included papers for review'))
d.add(flow.Wire('|-', arrow='->').at(a_end.S).to(inc.W))
d.add(flow.Wire('|-', arrow='->').at(m_end.S).to(inc.E))
d.add(flow.Arrow().at(inc.S).down(0.8))
tag = d.add(flow.Box(w=7, h=1.2).fill(COL['blue']).label(
    'Tagging by stage where physics is embedded\n(problem, data, architecture, loss, optimization)'))
d.add(flow.Arrow().down(0.8))
d.add(flow.Start(w=7, h=1.2).fill(COL['grey']).label('Stage tables and open repository'))
save(d, 'fig1_methodology')
