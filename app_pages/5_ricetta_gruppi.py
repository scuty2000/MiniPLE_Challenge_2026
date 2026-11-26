"""Ricetta e gruppi: come sono costruiti i due gruppi di addestramento."""

from __future__ import annotations

import streamlit as st

import viewer_data as vd
from viewer_ui import bullet_list, callout, metric_row, page_header, table

manifest = vd.load_manifest()
curation = manifest.get("curation", {})
report = curation.get("report", {})
budget_rows = vd.token_budget_rows(manifest)
budget_by_label = {row["gruppo"]: row for row in budget_rows}

page_header(
    "Ricetta e gruppi",
    "La stessa ricetta di addestramento, due modi di scegliere gli esempi",
    icon=":material/science:",
)

callout(
    "L'ipotesi da verificare",
    "A parità di modello, tokenizer, template e budget di token della risposta, "
    "un insieme costruito con filtri di qualità dovrebbe ottenere un'accuratezza "
    "funzionale migliore rispetto a un gruppo di controllo campionato a caso "
    "dallo stesso insieme rigoroso. Il confronto isola l'effetto della selezione "
    "dei dati, non quello della quantità.",
    icon=":material/lightbulb:",
)

st.subheader("I due gruppi")
left, right = st.columns(2)
for column, group_label, split_name, badge_color in (
    (left, "Sperimentale", "train_curated", "violet"),
    (right, "Controllo", "train_control_matched", "green"),
):
    row = budget_by_label.get(group_label, {})
    with column:
        with st.container(border=True):
            st.markdown(f"### Gruppo {group_label.lower()}")
            st.badge(group_label, color=badge_color)
            st.caption(f"`{split_name}`")
            st.markdown(
                f"**{vd.format_int(row.get('esempi'))}** esempi  \n"
                f"**{vd.format_int(row.get('token_risposta'))}** token della risposta"
            )
            if split_name == "train_curated":
                st.markdown(
                    "Esempi selezionati con i filtri su sintassi, placeholder, "
                    "lunghezza e numero massimo di esempi per utility."
                )
            else:
                st.markdown(
                    "Esempi campionati a caso dall'insieme rigoroso, poi fermati "
                    "allo stesso budget di token della risposta."
                )

st.subheader("Confronto visivo")
chart_data = {
    "Gruppo": [row["gruppo"] for row in budget_rows],
    "Esempi": [row["esempi"] for row in budget_rows],
    "Token della risposta": [row["token_risposta"] for row in budget_rows],
}
chart_left, chart_right = st.columns(2)
with chart_left:
    st.bar_chart(
        chart_data,
        x="Gruppo",
        y="Esempi",
        alt="Numero di esempi nei due gruppi di addestramento",
    )
with chart_right:
    st.bar_chart(
        chart_data,
        x="Gruppo",
        y="Token della risposta",
        alt="Token della risposta nei due gruppi di addestramento",
    )

st.caption(
    "I due gruppi hanno lo stesso budget di token della risposta, ma il gruppo "
    "sperimentale contiene più esempi perché i comandi selezionati sono in media "
    "più corti. È un effetto della ricetta, non un vantaggio nascosto."
)

st.subheader("Cosa fanno i filtri")
metric_row(
    [
        ("Coppie eleggibili", vd.format_int(report.get("eligible"))),
        ("Coppie selezionate", vd.format_int(report.get("selected"))),
        (
            "Delta token controllo",
            f"{vd.format_int(curation.get('control_delta_tokens'))} token",
        ),
    ]
)
st.caption(
    f"Limiti applicati nel build: comando ≤ {vd.format_int(curation.get('max_command_chars'))} "
    f"caratteri, prompt ≤ {vd.format_int(curation.get('max_prompt_chars'))} caratteri, "
    f"massimo {vd.format_int(report.get('utility_cap'))} esempi per utility."
)
table(
    [
        {
            "Filtro": row["filtro"],
            "Esempi rimossi": vd.format_int(row["esempi"]),
            "Cosa rimuove": row["cosa_rimuove"],
        }
        for row in vd.curation_rows(manifest)
    ],
    alt="Tabella dei filtri di qualità e delle righe rimosse",
    column_order=("Filtro", "Esempi rimossi", "Cosa rimuove"),
)
callout(
    "Il filtro più grande",
    f"Nel build documentato il limite per utility è il filtro che rimuove più "
    f"righe ({vd.format_int(report.get('utility_cap'))}) e riguarda soltanto "
    "esempi con utility `find`. Gli altri filtri sono molto più piccoli. Il tetto "
    "evita che una singola utility domini il gruppo sperimentale.",
    icon=":material/filter_alt:",
)

st.subheader("Confondenti da tenere presenti")
bullet_list(
    [
        "I filtri sono applicati insieme: il confronto misura il pacchetto, non "
        "l'effetto separato di ciascun filtro.",
        "Il tetto per utility rimuove solo `find`: parte dell'effetto può venire "
        "dalla composizione delle utility, non dalla qualità in senso stretto.",
        "A parità di token, il gruppo sperimentale ha più esempi: la lunghezza "
        "dei comandi è un possibile confondente.",
        "La vicinanza tra prompt e comandi è misurata con euristiche lessicali; "
        "non è una prova semantica completa.",
        "I due test non sono indipendenti tra loro: i risultati vanno riportati "
        "separatamente, non come due repliche indipendenti.",
        "Il train ALFA non è stato verificato eseguendo ogni comando: la qualità "
        "dei suoi esempi resta un'ipotesi.",
        "Il template è a turno singolo: non copre conversazioni multi-turno o "
        "correzioni iterative.",
    ]
)

st.subheader("Cosa falsificherebbe l'ipotesi")
bullet_list(
    [
        "Nessun guadagno oltre il rumore su accuratezza funzionale o esatta del "
        "test InterCode-ALFA.",
        "Guadagno solo sul test NL2Bash, che è più vecchio e meno verificato.",
        "Calo di retention sulle quattro attività multiple-choice rispetto al "
        "modello base.",
        "Guadagno che sparisce controllando lunghezza dei comandi, utility o "
        "numero di esempi.",
    ]
)

st.subheader("Quando usare ciascun insieme")
table(
    [
        {
            "Split": row["split"],
            "Ruolo": vd.SPLIT_INFO[row["split"]].badge,
            "Esempi": row["esempi"],
            "Quando usarlo": row["quando_usarlo"],
        }
        for row in vd.split_summary_rows(manifest)
        if row["split"]
        in {
            "train_curated",
            "train_control_matched",
            "dev",
            "test_alfa",
            "test_nl2bash",
        }
    ],
    alt="Tabella dei gruppi di addestramento, del dev e dei test congelati",
    column_order=("Split", "Ruolo", "Esempi", "Quando usarlo"),
)
