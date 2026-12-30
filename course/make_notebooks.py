"""Convert the public MyST lessons to local Jupyter notebooks (no network required)."""
from pathlib import Path
import re
import nbformat as nb
ROOT=Path(__file__).resolve().parent
pattern=re.compile(r'^\x60{3}\{(code-cell|raw)\}[^\n]*\n(.*?)^\x60{3}[^\S\n]*$',re.M|re.S)
def render(p):
    text=p.read_text(); cells=[];pos=0
    if text.startswith('---\n'):
        pos=text.find('\n---',4)+4
    def md(s):
        if s.strip():cells.append(nb.v4.new_markdown_cell(s.strip()))
    for m in pattern.finditer(text,pos):
        md(text[pos:m.start()]);pos=m.end();body=m.group(2)
        if m.group(1)=='raw':
            rel=p.relative_to(ROOT).with_suffix('.html').as_posix()
            md(f'[Open this interactive demonstration in the published course](https://www.raulv.dev/e3nn-course/{rel}).')
        else:
            lines=body.splitlines();tags=[]
            while lines and lines[0].startswith(':'):
                if lines[0].startswith(':tags:'):tags=re.findall(r'[a-z]+(?:-[a-z]+)+',lines[0])
                lines.pop(0)
            code='\n'.join(lines).strip()
            if p.name=='05b_attention_from_scratch.md' and 'f_move = 0.65' in code:
                code=code.replace('f_move = 0.65','''# Reconstruction: choose the furthest collision-free move along the same ray.
centre_old = np.asarray(x_f).reshape(3) + rel[j_move]
i_self = np.argmin(np.linalg.norm(snap.positions-centre_old,axis=1))
other_centres = np.delete(snap.positions,i_self,0)
f_move = next(f for f in np.linspace(.65,1.,351)
              if np.linalg.norm(other_centres-(np.asarray(x_f).reshape(3)+f*rel[j_move]),axis=1).min() >= 2*a)''')
            if code:cells.append(nb.v4.new_code_cell(code,metadata={'tags':tags} if tags else {}))
    md(text[pos:]); doc=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
    nb.write(doc,p.with_suffix('.ipynb'))
if __name__=='__main__':
    sources=[p for folder in sorted(ROOT.glob('part*')) if folder.is_dir() for p in sorted(folder.glob('*.md')) if '{code-cell}' in p.read_text()]
    for p in sources:render(p)
    print(f'Created {len(sources)} notebooks beside the published Markdown sources.')
