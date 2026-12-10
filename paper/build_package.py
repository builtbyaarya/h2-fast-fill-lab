"""
Builds the files that go with the manuscript, after build_manuscript.py:
  Highlights.docx                         the highlights of the manuscript as a separate Word file
  Figures and graphical abstract.pdf      Figs. 1 to N and the graphical abstract, one per A4 page at printed size
  figure files/Fig N.pdf, Graphical abstract.pdf   one vector file per figure, numbered as in the manuscript
All of them are written to paper/ (gitignored).

Usage:  python paper/build_package.py
"""
import os, re, shutil, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
md = open(os.path.join(HERE, "manuscript.md"), encoding="utf-8").read()

# ---- highlights ----------------------------------------------------------------------------------------
from docx import Document
from docx.shared import Pt, Cm
from docx.oxml.ns import qn

hl = [l[2:].strip() for l in md.split("# Highlights", 1)[1].split("# Abstract", 1)[0].splitlines() if l.startswith("- ")]
assert 3 <= len(hl) <= 5 and all(len(h) <= 85 for h in hl), [len(h) for h in hl]
d = Document()
for s in d.sections:
    s.page_height, s.page_width = Cm(29.7), Cm(21.0)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.5)


def run(par, text, bold=False):
    r = par.add_run(text)
    r.bold = bold
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Times New Roman")
    return r


run(d.add_paragraph(), "Highlights", bold=True)
for h in hl:
    p = d.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(6)
    run(p, h)
d.core_properties.author = "Aarya Chiripal"
d.core_properties.title = "Highlights"
d.core_properties.last_modified_by = "Aarya Chiripal"
d.core_properties.comments = ""
d.save(os.path.join(HERE, "Highlights.docx"))
print("wrote Highlights.docx", [len(h) for h in hl])

# ---- figures, in the order of the manuscript ----------------------------------------------------------------
names = re.findall(r"!\[Fig\. (\d+)\..*?\]\(FIGDIR/(\w+)\)", md, flags=re.S)
assert [int(n) for n, _ in names] == list(range(1, len(names) + 1)), names
out = os.path.join(HERE, "figure files")
shutil.rmtree(out, ignore_errors=True)
os.makedirs(out)
pages = []
for n, f in names:
    shutil.copy(os.path.join(FIG, f + ".pdf"), os.path.join(out, "Fig %s.pdf" % n))
    pages.append(("Fig. %s" % n, os.path.join(FIG, f + ".pdf")))
shutil.copy(os.path.join(FIG, "graphical_abstract.pdf"), os.path.join(out, "Graphical abstract.pdf"))
pages.append(("Graphical abstract", os.path.join(FIG, "graphical_abstract.pdf")))
tex = ["\\documentclass[11pt,a4paper]{article}", "\\usepackage[margin=16mm,top=20mm,bottom=20mm]{geometry}", "\\usepackage{graphicx}",
       "\\usepackage{fontspec}", "\\setmainfont{TeX Gyre Pagella}", "\\setlength{\\parindent}{0pt}", "\\usepackage[hidelinks]{hyperref}",
       "\\hypersetup{pdftitle={Figures and graphical abstract: Hydrogen fast filling at 70 MPa under an experimentally bounded tank-mixing uncertainty: robust optimisation of precooling, cascade switching and pressure-ramp control}, pdfauthor={Aarya Chiripal, Anita Penkova}}", "\\begin{document}"]
for i, (lab, path) in enumerate(pages):
    tex += ["\\textbf{%s}\\par\\vspace{8mm}" % lab, "\\centerline{\\includegraphics{%s}}" % path, "\\newpage" if i < len(pages) - 1 else ""]
tex.append("\\end{document}")
bdir = os.path.join(HERE, "_build")
os.makedirs(bdir, exist_ok=True)
open(os.path.join(bdir, "figures.tex"), "w", encoding="utf-8").write("\n".join(tex))
subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "figures.tex"], cwd=bdir, capture_output=True, text=True, check=True)
shutil.copy(os.path.join(bdir, "figures.pdf"), os.path.join(HERE, "Figures and graphical abstract.pdf"))
print("wrote Figures and graphical abstract.pdf (%d pages) and %d figure files" % (len(pages), len(pages)))
