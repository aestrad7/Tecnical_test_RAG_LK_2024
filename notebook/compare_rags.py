"""Tabla de metricas RAGAS entre las 4 variantes de RAG del repo.

Lee SOLO los resultados ya guardados en las salidas de los notebooks; no llama a
OpenAI ni a ningun servicio. Las celdas sin dato quedan como "n/d" (ver NOTAS).

Uso:  python notebook/compare_rags.py            (imprime tabla markdown)
      python notebook/compare_rags.py --csv out.csv
"""
import ast, json, re, sys
from html.parser import HTMLParser
from pathlib import Path

NB = Path(__file__).parent
METRICS = ["answer_relevancy", "answer_similarity", "answer_correctness",
           "context_precision", "context_recall", "faithfulness", "context_entity_recall"]
VARIANTS = [  # (nombre, notebook, chunk)
    ("Naive chunk=500", "rag_v2_1_chroma_chunk_500_naive.ipynb", 500),
    ("Naive chunk=1000", "rag_v2_1_chroma_chunk_1000.ipynb", 1000),
    ("Multi-query chunk=500", "rag_v2_2_chroma_multi_query.ipynb", 500),
    ("Fusion (RRF) chunk=500", "rag_v2_3_chroma_fusion.ipynb", 500),
]


def outputs(nb):
    for cell in nb["cells"]:
        for o in cell.get("outputs", []):
            yield o


def from_dict_output(nb):
    """Dict agregado que imprime ragas.evaluate, p.ej. {'answer_relevancy': 0.91, ...}."""
    for o in outputs(nb):
        t = "".join(o.get("data", {}).get("text/plain", []))
        if t.startswith("{'answer_relevancy'"):
            return ast.literal_eval(t)
    return None


class _T(HTMLParser):
    def __init__(s):
        super().__init__(); s.rows = []; s.cur = None; s.txt = None
    def handle_starttag(s, tag, a):
        if tag == "tr": s.cur = []
        if tag in ("th", "td"): s.txt = ""
    def handle_data(s, d):
        if s.txt is not None: s.txt += d
    def handle_endtag(s, tag):
        if tag in ("th", "td") and s.cur is not None: s.cur.append(s.txt); s.txt = None
        if tag == "tr" and s.cur is not None: s.rows.append(s.cur); s.cur = None


def from_per_question_table(nb):
    """Media por columna de la tabla por pregunta (result.to_pandas()) guardada como HTML."""
    for o in outputs(nb):
        h = "".join(o.get("data", {}).get("text/html", []))
        if "answer_relevancy" in h and "<table" in h:
            p = _T(); p.feed(h)
            head, body = p.rows[0], p.rows[1:]
            res = {}
            for m in METRICS:
                if m in head:
                    i = head.index(m)
                    vals = [float(r[i]) for r in body if r[i] not in ("", "NaN")]
                    res[m] = round(sum(vals) / len(vals), 4)
            return res, len(body)
    return None, 0


def main():
    rows, notes = [], []
    for name, f, chunk in VARIANTS:
        nb = json.load(open(NB / f, encoding="utf-8"))
        d = from_dict_output(nb)
        src = "agregado de la salida del notebook"
        if d is None:
            d, n = from_per_question_table(nb)
            src = f"media de la tabla por pregunta ({n} filas) en la salida del notebook"
        d = d or {}
        rows.append((name, [d.get(m) for m in METRICS]))
        notes.append(f"- {name}: {src}")
        if chunk == 1000:
            notes.append("  ADVERTENCIA: la celda que genera esa tabla no tiene execution_count y la celda "
                         "evaluate previa fallo con 429; context_precision/recall coinciden exactamente con "
                         "chunk=500 y los contextos son cortos (~500). Probable salida obsoleta: re-ejecutar. "
                         "faithfulness no se calculo (la clase RagaAnalizer no la incluye).")
    fmt = lambda v: "n/d" if v is None else f"{v:.4f}"
    out = ["| Variante | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    out += [f"| {n} | " + " | ".join(fmt(v) for v in vs) + " |" for n, vs in rows]
    print("\n".join(out)); print("\nFuentes:"); print("\n".join(notes))
    if "--csv" in sys.argv:
        path = sys.argv[sys.argv.index("--csv") + 1]
        with open(path, "w") as fh:
            fh.write("variante," + ",".join(METRICS) + "\n")
            for n, vs in rows: fh.write(n + "," + ",".join("" if v is None else str(v) for v in vs) + "\n")


if __name__ == "__main__":
    main()
