"""Le fonti: da dove arrivano i dati e come sono stati verificati."""

from __future__ import annotations

import streamlit as st

import viewer_data as vd
from viewer_ui import bullet_list, callout, page_header, table

manifest = vd.load_manifest()
analysis = vd.load_analysis()
source_manifest = vd.load_source_manifest()
alignment = vd.check_alignment(manifest, analysis)

sources = {
    source.get("name"): source
    for source in (source_manifest or {}).get("sources", [])
}
nl2bash_source = sources.get("nl2bash_official_splits", {})
alfa_source = sources.get("nl2sh_alfa", {})
tokenizer = manifest.get("tokenizer", {})
raw_counts = manifest.get("raw_counts", {})

page_header(
    "Le fonti",
    "Cosa entra nella pipeline e con quale provenienza",
    icon=":material/database:",
)

callout(
    "Due fonti, ruoli diversi",
    "NL2Bash è il riferimento storico del task. InterCode-ALFA aggiunge dati "
    "e fornisce il test verificato, ma il suo train è contaminato dal test "
    "NL2Bash: per questo va decontaminato prima dell'addestramento.",
    icon=":material/lightbulb:",
)

st.subheader("Perché due fonti")
left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.markdown("### NL2Bash")
        st.markdown(
            "**Riferimento storico.** È il dataset NL2Bash del 2018: coppie "
            "descrizione in linguaggio naturale → comando bash, con split "
            "ufficiali train/dev/test. Lo usiamo come base e come secondo test "
            "congelato."
        )
        st.markdown(
            "**Limite:** i prompt sono rumorosi e gli split ufficiali non sono "
            "del tutto disgiunti; la pipeline li controlla e rimuove le "
            "sovrapposizioni."
        )
with right:
    with st.container(border=True):
        st.markdown("### InterCode-ALFA")
        st.markdown(
            "**Più dati e un test verificato.** Aggiunge molte coppie di "
            "addestramento e mette a disposizione un test ampio, con due comandi "
            "equivalenti per prompt e verifica funzionale."
        )
        st.markdown(
            "**Limite:** il train ALFA contiene esempi del test NL2Bash. Non è "
            "quindi un pool pulito da usare così com'è: la decontaminazione è "
            "obbligatoria."
        )

st.subheader("Le tre fonti tecniche")
card_nl2bash, card_alfa, card_tokenizer = st.columns(3)

with card_nl2bash:
    with st.container(border=True):
        st.markdown("### NL2Bash")
        st.badge("dati ufficiali", color="blue")
        st.markdown("**Split ufficiali**")
        st.markdown(
            f"- train: **{vd.format_int(raw_counts.get('nl2bash_train'))}**\n"
            f"- dev: **{vd.format_int(raw_counts.get('nl2bash_dev'))}**\n"
            f"- test: **{vd.format_int(raw_counts.get('nl2bash_test'))}**"
        )
        st.markdown(f"**Licenza:** {nl2bash_source.get('license', 'n/d')}")
        st.markdown(
            f"**Pacchetto:** {vd.format_int(nl2bash_source.get('bytes'))} byte"
        )
        st.caption("SHA256")
        st.code(nl2bash_source.get("sha256", "n/d"), language="text")
        url = nl2bash_source.get("url")
        if url:
            st.markdown(f"[Pacchetto ufficiale]({url})")

with card_alfa:
    with st.container(border=True):
        st.markdown("### InterCode-ALFA")
        st.badge("train + test verificato", color="green")
        st.markdown("**Coppie disponibili**")
        st.markdown(
            f"- train.csv: **{vd.format_int(raw_counts.get('alfa_train'))}**\n"
            f"- test.csv: **{vd.format_int(raw_counts.get('alfa_test'))}**"
        )
        st.markdown(
            f"**Repository:** `{alfa_source.get('repository', 'n/d')}`  \n"
            f"**Revisione:** `{alfa_source.get('revision', 'n/d')}`  \n"
            f"**Licenza:** {alfa_source.get('license', 'n/d')}"
        )
        st.markdown(
            f"Il test è composto da **{vd.format_int(raw_counts.get('alfa_test'))} "
            "prompt** e **due comandi equivalenti per prompt**."
        )

with card_tokenizer:
    with st.container(border=True):
        st.markdown("### Tokenizer")
        st.badge("asset congelato", color="gray")
        st.markdown(
            "Il tokenizer è un asset dell'assignment: vocabolario da "
            f"**{vd.format_int(tokenizer.get('vocab_size'))}** token."
        )
        st.markdown(f"**Percorso locale:** `{tokenizer.get('path', 'n/d')}`")
        st.caption("SHA256 locale")
        st.code(tokenizer.get("sha256", "n/d"), language="text")
        st.markdown(
            f"**Upstream:** `{vd.NANOCHAT_TOKENIZER_REPO}`  \n"
            f"**Revisione upstream:** `{vd.NANOCHAT_TOKENIZER_REVISION}`"
        )
        st.caption(
            "Licenza non specificata nel repository dell'assignment: non viene "
            "inventata."
        )

st.subheader("Inventario grezzo")
table(
    vd.raw_count_rows(manifest),
    alt="Conteggi delle coppie grezze per split di origine",
    column_order=("split", "esempi"),
)

if alignment.ok and analysis is not None:
    st.subheader("Prompt e comandi unici")
    table(
        vd.inventory_rows(analysis),
        alt="Conteggi di prompt, comandi e coppie uniche per split di origine",
        column_order=("split", "esempi", "prompt_unici", "comandi_unici", "coppie_uniche"),
    )
else:
    callout(
        "Inventario unico non disponibile",
        "L'analisi non è allineata alla build locale. I conteggi di prompt e "
        "comandi unici restano nascosti finché non rigeneri l'analisi.",
        icon=":material/warning:",
        kind="warning",
    )

callout(
    "Nota sul preprocessing",
    "Una piccola quota di campi ALFA train è stata privata degli spazi "
    "iniziali e finali. Nessuna riga dei test è stata modificata. I conteggi "
    "esatti e le regole complete sono nel documento di provenienza.",
    icon=":material/content_cut:",
)

st.subheader("Dove guardare i dettagli")
bullet_list(
    [
        "Provenienza canonica, URL, revisioni, licenze e hash: "
        "`docs/data/nl2bash/provenance.md`.",
        "Decisioni e motivazioni della pipeline: "
        "`docs/data/nl2bash-data-pipeline.md`.",
        "Report generato con tabelle e controlli: "
        "`docs/data/nl2bash/report.md`.",
    ]
)
