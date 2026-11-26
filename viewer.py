"""Entrypoint for the NL2Bash / InterCode-ALFA visual documentation."""

from __future__ import annotations

import streamlit as st

import viewer_data as vd

st.set_page_config(
    page_title="Documentazione NL2Bash / InterCode-ALFA",
    page_icon=":material/menu_book:",
    layout="wide",
    initial_sidebar_state="expanded",
)

if not vd.MANIFEST_PATH.exists():
    st.error("Manifest locale non trovato.")
    st.code(
        "python prepare_nl2bash_data.py download\n"
        "python prepare_nl2bash_data.py build",
        language="bash",
    )
    st.stop()

alignment = vd.check_alignment()
if not alignment.ok:
    st.warning(
        "L'analisi non corrisponde al build locale. "
        "Le sezioni derivate restano nascoste finché non rigeneri `analysis.json`.",
        title="Analisi da rigenerare",
        icon=":material/warning:",
    )

page = st.navigation(
    [
        st.Page(
            "app_pages/1_panoramica.py",
            title="Panoramica",
            icon=":material/dashboard:",
        ),
        st.Page(
            "app_pages/2_fonti.py",
            title="Le fonti",
            icon=":material/database:",
        ),
        st.Page(
            "app_pages/3_contaminazione_split.py",
            title="Contaminazione e split",
            icon=":material/account_tree:",
        ),
        st.Page(
            "app_pages/4_esplora.py",
            title="Esplora i dati",
            icon=":material/table_view:",
        ),
        st.Page(
            "app_pages/5_ricetta_gruppi.py",
            title="Ricetta e gruppi",
            icon=":material/science:",
        ),
        st.Page(
            "app_pages/6_riproducibilita_limiti.py",
            title="Riproducibilità e limiti",
            icon=":material/fact_check:",
        ),
    ],
    position="sidebar",
    expanded=True,
)
page.run()
