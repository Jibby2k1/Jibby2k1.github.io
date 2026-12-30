"""Convert the public MyST lessons to local Jupyter notebooks (no network required)."""
from pathlib import Path
import re
import os
from urllib.parse import urljoin
import nbformat as nb
ROOT=Path(__file__).resolve().parent
WEB='https://www.raulv.dev/e3nn-course/'
pattern=re.compile(r'^\x60{3}\{(code-cell|raw|figure)\}([^\n]*)\n(.*?)^\x60{3}[^\S\n]*$',re.M|re.S)
def web_page(p):return WEB+p.relative_to(ROOT).with_suffix('.html').as_posix()
def render_markdown(s,p):
    # Make asset and reference links resolve from notebooks without a site build.
    def lesson(m):
        url=m.group(1);stem,sep,fragment=url.partition('#')
        target=(p.parent/stem).resolve()
        if target.suffix=='.ipynb':target=target.with_suffix('.md')
        if target.is_file() and '{code-cell}' in target.read_text():
            dest=Path(os.path.relpath(target.with_suffix('.ipynb'),p.parent)).as_posix()
            return ']('+dest+(sep+fragment if sep else '')+')'
        return ']('+urljoin(web_page(p),stem.rsplit('.',1)[0]+'.html'+(sep+fragment if sep else ''))+')'
    s=re.sub(r'\]\((?!https?://)([^()]+?\.(?:md|ipynb)(?:#[^()]*)?)\)',lesson,s)
    s=re.sub(r'(src|poster)="([^"]*_static/[^"]+)"',lambda m:m.group(1)+'="'+urljoin(web_page(p),m.group(2))+'"',s)
    s=re.sub(r'\{cite\}`([^`]+)`',lambda m:'[reference: '+m.group(1)+']('+WEB+'appendix/references.html)',s)
    s=re.sub(r'^:::\{(?:admonition|note)\}([^\n]*)\n',lambda m:'**'+(m.group(1).strip() or 'Note')+'**\n\n',s,flags=re.M)
    s=re.sub(r'^:class:.*$|^:::$','',s,flags=re.M)
    return s
def render(p):
    text=p.read_text(); cells=[];pos=0
    if text.startswith('---\n'):
        pos=text.find('\n---',4)+4
    def md(s):
        if s.strip():cells.append(nb.v4.new_markdown_cell(render_markdown(s.strip(),p)))
    for m in pattern.finditer(text,pos):
        md(text[pos:m.start()]);pos=m.end();body=m.group(3)
        if m.group(1)=='raw':
            md(f'[Open this interactive demonstration in the published course]({web_page(p)}).')
        elif m.group(1)=='figure':
            lines=body.strip().splitlines()
            alt=next((line.split(':alt:',1)[1].strip() for line in lines if line.startswith(':alt:')),'Course figure')
            caption='\n'.join(line for line in lines if not line.startswith(':')).strip()
            md(f'![{alt}]({urljoin(web_page(p),m.group(2).strip())})\n\n{caption}')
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
    md(text[pos:])
    # Keep the historical prose, but label the provenance of printed comparisons.
    cells.insert(0,nb.v4.new_markdown_cell('**Local public teaching edition.** This lesson uses reconstructed synthetic helpers. '
        'The website records the original build; generated samples, fitted scores and timing may differ. '
        'Use mathematical checks to verify the ideas, and compare empirical results with the [published lesson]('+web_page(p)+').'))
    doc=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
    nb.write(doc,p.with_suffix('.ipynb'))
if __name__=='__main__':
    sources=[p for folder in sorted(ROOT.glob('part*')) if folder.is_dir() for p in sorted(folder.glob('*.md')) if '{code-cell}' in p.read_text()]
    for p in sources:render(p)
    print(f'Created {len(sources)} notebooks beside the published Markdown sources.')
