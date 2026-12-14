import schemdraw

schemdraw.use('matplotlib')
FONT = 'DejaVu Sans' 
COL = dict(
    blue='#dbe7f5', green='#dff0d8', amber='#fcefd2', red='#f6dada', grey='#eeeeee',
    purple='#e6def3', edge='#333333', accent='#1f3864',
)

STAGE = dict(P='#dbe7f5', D='#dff0d8', A='#fcefd2', L='#f6dada', O='#e6def3')

def drawing(fontsize=10):
    d = schemdraw.Drawing(show=False)
    d.config(fontsize=fontsize, font=FONT, unit=1, lw=1.1, color=COL['edge'])
    return d

def save(d, name):
    d.save(f'{name}.pdf')
    d.save(f'{name}.png', dpi=300)
