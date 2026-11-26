"""Esplora i dati: filtri, esempi reali e dettaglio della tokenizzazione."""

from __future__ import annotations

import math

import streamlit as st

import viewer_data as vd
from viewer_ui import metric_row, page_header, table

manifest = vd.load_manifest()
split_names = list(manifest["splits"])
ordered_splits = [name for name in vd.SPLIT_ORDER if name in split_names]
ordered_splits += [name for name in split_names if name not in ordered_splits]

page_header(
    "Esplora i dati",
    "Qui vedi i dati reali, non esempi inventati.",
    icon=":material/table_view:",
)

with st.sidebar:
    st.header("Filtri")
    split = st.selectbox(
        "Split del dataset",
        ordered_splits,
        format_func=lambda name: (
            f"{name} · {vd.SPLIT_INFO.get(name).label}"
            if name in vd.SPLIT_INFO
            else name
        ),
        key="explore_split",
    )
    info = vd.SPLIT_INFO.get(split)

    if st.session_state.get("_explore_active_split") != split:
        st.session_state["_explore_active_split"] = split
        st.session_state["explore_query"] = ""
        st.session_state["explore_sources"] = []
        st.session_state["explore_utility"] = "Tutte"
        st.session_state["explore_difficulty"] = "Tutte"
        st.session_state["explore_page"] = 1
        st.session_state["explore_detail_index"] = 1
        st.session_state["explore_command"] = "bash"

    if info is not None:
        st.caption(info.description)

    rows = vd.load_split(split)
    split_summary = manifest["splits"][split]

    query = st.text_input(
        "Cerca",
        placeholder="prompt, comando, id o utility…",
        help=(
            "Ricerca senza distinzione tra maiuscole e minuscole su prompt, "
            "comando, id e utility."
        ),
        key="explore_query",
    )

    all_sources = sorted({row.get("source", "") for row in rows})
    sources = st.multiselect(
        "Sorgente",
        all_sources,
        help="Vuoto = tutte le sorgenti.",
        key="explore_sources",
    )

    utilities = sorted(
        {row.get("utility", "") for row in rows if row.get("utility")}
    )
    utility = st.selectbox(
        "Utility",
        ["Tutte", *utilities],
        key="explore_utility",
    )

    difficulties = sorted(
        {row["difficulty"] for row in rows if row.get("difficulty")}
    )
    difficulty = "Tutte"
    if difficulties:
        difficulty = st.selectbox(
            "Difficoltà (solo test ALFA)",
            ["Tutte", *difficulties],
            key="explore_difficulty",
        )

    st.divider()
    page_size = st.selectbox(
        "Esempi per pagina", [20, 50, 100], key="explore_page_size"
    )
    st.caption(f"Dati: `{vd.DATA_DIR}`")
    st.caption(f"Tokenizer: `{vd.TOKENIZER_PATH.name}`")

label = info.label if info is not None else split
st.subheader(f"{split} · {label}")
if info is not None:
    st.caption(f"Quando usarlo: {info.when}")

stats = split_summary["token_stats"]
metric_row(
    [
        ("Esempi", vd.format_int(stats["examples"])),
        ("Token di input", vd.format_int(stats["input_tokens"])),
        ("Token della risposta", vd.format_int(stats["assistant_tokens"])),
        ("Lunghezza input (p95)", vd.format_int(stats["input_p95"])),
    ]
)

if stats["too_long"]:
    st.warning(
        f"{vd.format_int(stats['too_long'])} esempi superano la finestra "
        "di contesto di 2.048 token."
    )

visible = vd.filter_rows(rows, query, sources, utility, difficulty)
if len(visible) != len(rows):
    st.info(
        f"Filtri attivi: {vd.format_int(len(visible))} esempi su "
        f"{vd.format_int(len(rows))}."
    )

if not visible:
    st.warning("Nessun esempio corrisponde ai filtri.")
    st.stop()

total_pages = max(1, math.ceil(len(visible) / page_size))
page_key = "explore_page"
st.session_state[page_key] = min(
    max(1, int(st.session_state.get(page_key, 1))), total_pages
)
page = st.number_input(
    "Pagina",
    min_value=1,
    max_value=total_pages,
    key=page_key,
    help=f"{vd.format_int(total_pages)} pagine",
)

start = (page - 1) * page_size
page_rows = visible[start : start + page_size]
st.caption(
    f"Esempi {vd.format_int(start + 1)}–{vd.format_int(start + len(page_rows))} "
    f"di {vd.format_int(len(visible))}"
)

has_bash2 = any(row.get("bash2") for row in page_rows)
has_difficulty = any(row.get("difficulty") for row in page_rows)
table_rows = []
for row in page_rows:
    item = {
        "ID": row.get("id", ""),
        "Sorgente": row.get("source", ""),
        "Utility": row.get("utility", ""),
        "Prompt": row.get("nl", ""),
        "Comando": row.get("bash", ""),
    }
    if has_difficulty:
        item["Difficoltà"] = row.get("difficulty", "")
    if has_bash2:
        item["Comando B"] = row.get("bash2", "")
    table_rows.append(item)

table(
    table_rows,
    alt="Tabella degli esempi dello split selezionato",
)

detail_index_key = "explore_detail_index"
st.session_state[detail_index_key] = min(
    max(1, int(st.session_state.get(detail_index_key, 1))), len(page_rows)
)
detail_index = st.number_input(
    "Numero della riga da aprire",
    min_value=1,
    max_value=len(page_rows),
    key=detail_index_key,
)
record = page_rows[detail_index - 1]

st.divider()
st.subheader(record["id"])
metric_row(
    [
        ("Sorgente", record.get("source") or "—"),
        ("Utility", record.get("utility") or "—"),
        ("Split di provenienza", record.get("source_split") or "—"),
        ("Difficoltà", record.get("difficulty") or "—"),
    ]
)

st.markdown("**Prompt in linguaggio naturale**")
st.text(record["nl"])

if record.get("bash2"):
    st.markdown("**Comandi di riferimento**")
    command_tab_a, command_tab_b = st.tabs(
        ["Comando A (principale)", "Comando B (equivalente)"]
    )
    with command_tab_a:
        st.code(record["bash"], language="bash")
    with command_tab_b:
        st.code(record["bash2"], language="bash")

    if st.session_state.get("_explore_active_detail") != record["id"]:
        st.session_state["_explore_active_detail"] = record["id"]
        st.session_state["explore_command"] = "bash"

    command_choice = st.radio(
        "Comando da tokenizzare",
        ["bash", "bash2"],
        horizontal=True,
        format_func=lambda key: "Comando A" if key == "bash" else "Comando B",
        key="explore_command",
    )
    selected_bash = record[command_choice]
else:
    st.markdown("**Comando di riferimento**")
    st.code(record["bash"], language="bash")
    selected_bash = record["bash"]

st.caption(f"Provenienza: {record.get('provenance', '—')}")

chat = vd.get_chat_template()
try:
    tokenizer = vd.get_tokenizer()
    encoded = chat.encode(tokenizer, record["nl"], selected_bash)
except Exception as exc:  # pragma: no cover - surfaced in the UI
    st.error(f"Impossibile tokenizzare l'esempio: {exc}")
    st.json(record)
    st.stop()

chat_tab, tokens_tab, json_tab = st.tabs(
    ["Template della chat", "Token e maschera", "JSON"]
)

with chat_tab:
    st.markdown(
        "La formattazione usa il template congelato. `loss=0` sul prefisso, "
        "`loss=1` sul comando e su `assistant_end`."
    )
    st.code(chat.render(record["nl"], selected_bash), language="text")

with tokens_tab:
    metric_row(
        [
            ("Token di input", vd.format_int(encoded["n_input_tokens"])),
            ("Token della risposta", vd.format_int(encoded["n_assistant_tokens"])),
            (
                "Finestra di contesto",
                "OK" if not encoded["too_long"] else "SUPERATA",
            ),
        ]
    )

    token_rows = []
    for position, (token_id, mask) in enumerate(
        zip(encoded["input_ids"], encoded["loss_mask"])
    ):
        token_rows.append(
            {
                "pos": position,
                "token": tokenizer.id_to_token(token_id),
                "id": token_id,
                "loss": mask,
            }
        )
    table(
        token_rows,
        alt="Token, ID e maschera di loss dell'esempio selezionato",
    )
    st.caption(
        "Il loader SFT deve spostare i target di una posizione: "
        "`target[t] = input_ids[t + 1]`, usando `loss_mask[t + 1]`. "
        f"`assistant_start={encoded['assistant_start']}`, "
        f"`assistant_end={encoded['assistant_end']}`."
    )

with json_tab:
    st.json(record)

with st.expander("Legenda degli split e delle metriche"):
    st.markdown(
        """
        - **Token di input**: tutti i token della sequenza chat, esclusi quelli di
          padding; comprendono BOS, prompt, delimitatori e risposta.
        - **Token della risposta**: i token non mascherati su cui si calcola la loss,
          cioè il comando e `assistant_end`.
        - **Addestramento**: solo `train_curated` e `train_control_matched` sono i due
          gruppi dell'esperimento; `dev` serve per le decisioni; i due `test_*`
          restano congelati.
        - **Gruppo di controllo**: stessa procedura e stesso budget di token del
          gruppo sperimentale, ma esempi campionati a caso dall'insieme rigoroso.
          Serve a capire se un eventuale guadagno viene dai filtri di qualità o
          soltanto dalla quantità e dalla ricetta di addestramento.
        - La pipeline rimuove i prompt e i comandi che si sovrappongono ai test, ma i
          due test non sono indipendenti l'uno dall'altro: vanno riportati separatamente.
        """
    )
