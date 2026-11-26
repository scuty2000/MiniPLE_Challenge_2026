"""Panoramica: the map of the NL2Bash data documentation."""

from __future__ import annotations

import streamlit as st

import viewer_data as vd
from viewer_ui import bullet_list, callout, metric_row, page_header, table

manifest = vd.load_manifest()
analysis = vd.load_analysis()
source_manifest = vd.load_source_manifest()
alignment = vd.check_alignment(manifest, analysis)

page_header(
    "Panoramica",
    "Documentazione visiva dei dati: cosa contiene il dataset, come è stato "
    "costruito e perché. Tutto è in sola lettura.",
    icon=":material/dashboard:",
)

if alignment.ok:
    st.badge(
        "Build e analisi allineati",
        icon=":material/check_circle:",
        color="green",
    )
else:
    st.badge(
        "Analisi da rigenerare",
        icon=":material/warning:",
        color="orange",
    )

sources = (
    len(source_manifest.get("sources", [])) if source_manifest is not None else None
)
raw_pairs = sum(manifest.get("raw_counts", {}).values())
split_count = len(manifest.get("splits", {}))

if alignment.ok and analysis is not None:
    checks = analysis.get("final_leakage_checks", {})
    passed = sum(1 for value in checks.values() if int(value) == 0)
    if checks:
        leakage = (
            f"{passed}/{len(checks)} PASS"
            if passed == len(checks)
            else f"{passed}/{len(checks)} a zero"
        )
    else:
        leakage = "n/d"
else:
    leakage = "n/d"

metric_row(
    [
        ("Fonti inventariate", vd.format_int(sources) if sources is not None else "n/d"),
        ("Coppie grezze", vd.format_int(raw_pairs)),
        ("Split finali", vd.format_int(split_count)),
        ("Controlli di leakage", leakage),
    ]
)

if not alignment.ok:
    callout(
        "Analisi da rigenerare",
        "Le metriche derivate dall'analisi restano nascoste. Rigenera il report "
        "con il comando qui sotto e ricarica la pagina.",
        icon=":material/warning:",
        kind="warning",
    )
    st.code("python prepare_nl2bash_data.py analyze", language="bash")

callout(
    "In una frase",
    "Due fonti di coppie NL-comando (NL2Bash e InterCode-ALFA), due test "
    "congelati (InterCode-ALFA e NL2Bash ufficiale), un dev per le decisioni e "
    "due gruppi di addestramento appaiati per token: sperimentale e controllo.",
    icon=":material/lightbulb:",
)

st.subheader("Il percorso dei dati")
st.markdown(
    "**Fonti → verifica hash → inventario → decontaminazione → "
    "deduplicazione → split → filtri/controllo → tokenizzazione → analisi**"
)
table(
    [
        {
            "Fase": "Fonti",
            "Cosa produce": "Coppie NL-comando da NL2Bash e InterCode-ALFA.",
            "Perché": "Mettere insieme il riferimento storico e un test verificato.",
        },
        {
            "Fase": "Verifica hash",
            "Cosa produce": "SHA256 e manifest delle fonti.",
            "Perché": "Rendere l'input riproducibile e verificabile.",
        },
        {
            "Fase": "Inventario",
            "Cosa produce": "Conteggi, prompt/comandi unici e statistiche.",
            "Perché": "Capire cosa c'è prima di filtrare o dividere.",
        },
        {
            "Fase": "Decontaminazione",
            "Cosa produce": "Righe rimosse perché vicine a dev o ai test.",
            "Perché": "Evitare che la valutazione misuri la memoria.",
        },
        {
            "Fase": "Deduplicazione",
            "Cosa produce": "Una sola copia per coppia normalizzata.",
            "Perché": "Non ripetere lo stesso esempio più volte.",
        },
        {
            "Fase": "Split",
            "Cosa produce": "Split finali con ruoli espliciti.",
            "Perché": "Separare test, dev, pool e gruppi di addestramento.",
        },
        {
            "Fase": "Filtri/controllo",
            "Cosa produce": "Gruppo sperimentale e gruppo di controllo appaiati.",
            "Perché": "Isolare l'effetto della selezione dei dati.",
        },
        {
            "Fase": "Tokenizzazione e analisi",
            "Cosa produce": "Token, maschere di loss, tabelle e report.",
            "Perché": "Misurare il budget e verificare la coerenza.",
        },
    ],
    alt="Tabella delle fasi della pipeline dati",
    column_order=("Fase", "Cosa produce", "Perché"),
)

st.subheader("Cosa trovi dove")
table(
    [
        {
            "Pagina": "Panoramica",
            "Domanda": "Qual è il quadro d'insieme?",
        },
        {
            "Pagina": "Le fonti",
            "Domanda": "Da dove arrivano i dati e come sono stati verificati?",
        },
        {
            "Pagina": "Contaminazione e split",
            "Domanda": "Perché alcuni esempi sono stati rimossi e come sono divisi i dati?",
        },
        {
            "Pagina": "Esplora i dati",
            "Domanda": "Che aspetto ha un esempio concreto?",
        },
        {
            "Pagina": "Ricetta e gruppi",
            "Domanda": "Cosa differenzia i due gruppi di addestramento?",
        },
        {
            "Pagina": "Riproducibilità e limiti",
            "Domanda": "Come rigenero tutto e cosa non posso ancora concludere?",
        },
    ],
    alt="Tabella delle pagine della documentazione",
    column_order=("Pagina", "Domanda"),
)

st.subheader("Le regole in breve")
bullet_list(
    [
        "I due test sono congelati: non si usano per addestrare né per scegliere gli iperparametri.",
        "Il dev serve per le decisioni; il test serve solo per la valutazione finale.",
        "I due gruppi di addestramento hanno lo stesso budget di token della risposta.",
        "La documentazione descrive i dati, non un risultato di addestramento.",
    ]
)

callout(
    "Questa è documentazione dei dati, non un risultato di addestramento",
    "Qui non trovi score di modelli o confronti di qualità: quelli richiedono "
    "una run addestrata e la valutazione su un altro branch. Questa app spiega "
    "cosa entra nell'esperimento e perché.",
    icon=":material/science:",
    kind="warning",
)
