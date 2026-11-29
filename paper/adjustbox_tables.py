"""Post-process generated tables: size every tabular with adjustbox (max width=\\textwidth) instead of \\resizebox,
and set the long statistics table small enough to fit. Run after make_figures.py / extended_data.py."""
import glob, os, re

GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "generated")


def convert(s):
    if "adjustbox" in s and "\\resizebox" not in s:
        return s
    # \resizebox{\textwidth}{!}{%  \begin{tabular}...\end{tabular}}  ->  adjustbox
    s = re.sub(r"\\resizebox\{\\textwidth\}\{!\}\{%\n(\\begin\{tabular\})", r"\\begin{adjustbox}{max width=\\textwidth}\n\1", s)
    s = s.replace("\\end{tabular}}", "\\end{tabular}\n\\end{adjustbox}")
    # bare tabulars inside a float: wrap them too
    if "\\begin{table" in s and "adjustbox" not in s:
        s = s.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\textwidth}\n\\begin{tabular}", 1)
        k = s.rfind("\\end{tabular}")
        s = s[:k] + "\\end{tabular}\n\\end{adjustbox}" + s[k + len("\\end{tabular}"):]
    return s


def main():
    for p in sorted(glob.glob(os.path.join(GEN, "*.tex"))):
        s = open(p).read()
        t = convert(s)
        if os.path.basename(p) == "ed_table_stats.tex" and not t.startswith("{\\footnotesize"):
            t = "{\\footnotesize\\setlength{\\tabcolsep}{4pt}\n" + t.rstrip("\n") + "\n}\n"
        if t != s:
            open(p, "w").write(t)
            print("adjustbox:", os.path.basename(p))


if __name__ == "__main__":
    main()
