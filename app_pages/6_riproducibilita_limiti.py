"""Riproducibilità e limiti: come rifare i dati e cosa non dimostrano."""

from __future__ import annotations

import platform

import streamlit as st

import viewer_data as vd
from viewer_ui import bullet_list, callout, metric_row, page_header, table

manifest = vd.load_manifest()
analysis = vd.load_analysis()
source_manifest = vd.load_source_manifest()
alignment = vd.check_alignment(manifest, analysis)

page_header(
    "Riproducibilità e limiti",
    "Come rigenerare i dati, come verificarli e cosa questa documentazione non dimostra",
    icon=":material/repeat:",
)

callout(
    "Perché questa pagina",
    "La pipeline è riproducibile: fonti bloccate, comandi espliciti e hash "
    "verificabili. Questa pagina raccoglie i comandi e i limiti da citare quando "
    "presenti il lavoro.",
    icon=":material/lightbulb:",
)

st.subheader("Rigenerare tutto da zero")
st.caption(
    "Esegui i comandi dalla radice del repository. I dati grezzi e quelli "
    "processati non sono versionati: vengono ricostruiti e verificati."
)

command_col_left, command_col_right = st.columns(2)
with command_col_left:
    st.markdown("**1. Scarica e verifica le fonti**")
    st.code("python prepare_nl2bash_data.py download", language="bash")
    st.markdown("**2. Costruisci gli split**")
    st.code("python prepare_nl2bash_data.py build", language="bash")
with command_col_right:
    st.markdown("**3. Rigenera l'analisi**")
    st.code("python prepare_nl2bash_data.py analyze", language="bash")
    st.markdown("**4. Apri questa documentazione**")
    st.code("streamlit run viewer.py", language="bash")

st.caption(
    "Il passo `analyze` termina con codice diverso da zero se uno dei controlli "
    "di leakage non è a zero."
)

st.subheader("Ambiente")
metric_items = [
    ("Python", platform.python_version()),
    ("Split finali", vd.format_int(len(manifest.get("splits", {})))),
    ("Fonti inventariate", vd.format_int(len((source_manifest or {}).get("sources", [])))),
]
metric_row(metric_items)
st.markdown(
    "Le dipendenze della pipeline e del visualizzatore sono separate:"
)
bullet_list(
    [
        "`requirements-data.txt` — pipeline dati e test.",
        "`requirements-viewer.txt` — Streamlit e dipendenze del visualizzatore.",
    ]
)

st.subheader("Hash degli split finali")
st.caption(
    "SHA256 completi dei file JSONL materializzati. Se un hash cambia, la build "
    "non è quella documentata: rigenera l'analisi prima di usare i numeri."
)
table(
    vd.hash_rows(manifest),
    alt="Hash SHA256, numero di esempi e file dei nove split finali",
    column_order=("split", "esempi", "sha256", "file"),
)

st.subheader("Hash e revisioni delle fonti")
st.caption(
    "Le fonti sono bloccate per URL, revisione e SHA256. Le celle vuote "
    "significano che il campo non è disponibile nella fonte: non viene inventato."
)
table(
    vd.source_hash_rows(source_manifest),
    alt="Licenze, revisioni, file e hash SHA256 delle fonti",
)

st.subheader("Documenti canonici")
bullet_list(
    [
        f"Report generato: `{vd.REPORTS_DIR / 'report.md'}`",
        f"Provenienza e hash: `{vd.REPORTS_DIR / 'provenance.md'}`",
        "Disegno della pipeline: `docs/data/nl2bash-data-pipeline.md`",
        "Indice dei dati: `docs/data/README.md`",
    ]
)

st.subheader("Limiti da tenere presenti")
callout(
    "Cosa non dimostra questa documentazione",
    "Questa è documentazione dei dati, non un risultato di addestramento. Non "
    "contiene punteggi del modello e non autorizza a parlare di qualità senza "
    "un esperimento controllato.",
    icon=":material/warning:",
    kind="warning",
)
bullet_list(
    [
        "I dati grezzi non sono distribuiti con il repository: vanno ricostruiti "
        "con i comandi qui sopra.",
        "La valutazione SFT e il confronto con il modello base sono su un altro "
        "branch: questa pipeline non produce metriche di qualità.",
        "I due test pubblici non sono indipendenti: vanno riportati separatamente "
        "e non trattati come campioni indipendenti.",
        "I test pubblici non sono il test held-out dell'insegnante: le conclusioni "
        "finali vanno etichettate come sviluppo finché non arriva quella misura.",
        "L'analisi è derivata dalla build locale: dopo un rebuild va rigenerata, "
        "altrimenti i numeri possono essere obsoleti.",
        "La decontaminazione è lessicale: riduce il rischio di copia, ma non "
        "garantisce l'assenza di parafrasi semantiche.",
        "ALFA train non è verificato funzionalmente come il test: la qualità delle "
        "coppie di addestramento resta un'ipotesi.",
    ]
)

if alignment.ok:
    callout(
        "Allineamento verificato",
        "Il manifest locale e l'analisi hanno gli stessi split e gli stessi "
        "SHA256: i numeri mostrati nelle altre pagine appartengono a questa build.",
        icon=":material/check_circle:",
        kind="success",
    )
else:
    callout(
        "Analisi non allineata",
        "Il manifest locale e l'analisi non corrispondono. Rigenera l'analisi con "
        "`python prepare_nl2bash_data.py analyze` prima di citare i numeri.",
        icon=":material/warning:",
        kind="warning",
    )

st.caption("Questa è documentazione dei dati, non un risultato di addestramento.")
