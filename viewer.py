"""Small Streamlit viewer for the generated NL2Bash / InterCode-ALFA splits.

Run from the repository root:

    streamlit run viewer.py

The JSONL splits are produced by `prepare_nl2bash_data.py build` and are kept
outside git in `data/nl2bash/processed/`.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import streamlit as st

from data_pipeline.chat import ChatTemplate, load_tokenizer

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("NL2BASH_DATA_DIR", ROOT / "data" / "nl2bash" / "processed"))
MANIFEST_PATH = DATA_DIR / "split_manifest.json"
TOKENIZER_PATH = Path(
    os.environ.get("NL2BASH_TOKENIZER", ROOT / "baselines" / "validation" / "tokenizer.json")
)

SPLIT_INFO = {
    "test_alfa": (
        "Frozen test · InterCode-ALFA",
        "300 prompt pubblici, 600 comandi verificati (due comandi equivalenti per prompt). "
        "Non usare per il training né per scegliere iperparametri.",
    ),
    "test_nl2bash": (
        "Frozen test · NL2Bash ufficiale",
        "606 coppie del test ufficiale NL2Bash. È un secondo test congelato, non indipendente da ALFA.",
    ),
    "dev": (
        "Development",
        "573 coppie del dev ufficiale NL2Bash, decontaminate contro entrambi i test. "
        "Usare solo per decisioni di modello/early stopping.",
    ),
    "train_clean": (
        "Training pool · strict",
        "41.506 coppie dopo decontaminazione strict e deduplicazione esatta. "
        "È il pool da cui vengono campionati i due bracci.",
    ),
    "train_clean_lenient": (
        "Training pool · lenient",
        "41.713 coppie con decontaminazione più permissiva; conserva sovrapposizioni di solo comando.",
    ),
    "train_curated": (
        "Training arm · curated",
        "30.271 coppie dopo filtri di sintassi, placeholder, lunghezza e cap per utility. "
        "Braccio trattamento, 528.201 token assistant.",
    ),
    "train_control_matched": (
        "Training arm · control",
        "26.595 coppie campionate dal pool strict e bilanciate a 528.186 token assistant. "
        "Braccio controllo, stessa soglia di token del curated.",
    ),
    "train_nl2bash_only": (
        "Training pool · NL2Bash only",
        "7.483 coppie provenienti solo da NL2Bash, dopo decontaminazione.",
    ),
    "train_alfa_only": (
        "Training pool · ALFA only",
        "34.023 coppie provenienti solo da ALFA train, dopo decontaminazione.",
    ),
}


@st.cache_data(show_spinner=False)
def load_manifest(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data(show_spinner=False)
def load_split(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@st.cache_resource(show_spinner=False)
def get_tokenizer(path: str):
    return load_tokenizer(path)


def filtered_rows(
    rows: list[dict[str, Any]],
    query: str,
    sources: list[str],
    utility: str,
    difficulty: str,
) -> list[dict[str, Any]]:
    needle = query.strip().lower()
    selected_sources = set(sources)
    result: list[dict[str, Any]] = []
    for row in rows:
        if selected_sources and row.get("source") not in selected_sources:
            continue
        if utility != "Tutte" and row.get("utility") != utility:
            continue
        if difficulty != "Tutte" and row.get("difficulty") != difficulty:
            continue
        if needle:
            haystack = " ".join(
                str(row.get(key, "")) for key in ("id", "nl", "bash", "bash2", "utility")
            ).lower()
            if needle not in haystack:
                continue
        result.append(row)
    return result


st.set_page_config(
    page_title="NL2Bash dataset viewer",
    page_icon="🐚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🐚 NL2Bash / InterCode-ALFA dataset viewer")
st.caption(
    "Esplora gli split generati dalla pipeline dati. I test sono congelati: "
    "il viewer è in sola lettura."
)

if not MANIFEST_PATH.exists():
    st.error(f"Manifest non trovato: `{MANIFEST_PATH}`")
    st.markdown("Genera prima gli split:")
    st.code(
        "python prepare_nl2bash_data.py download\n"
        "python prepare_nl2bash_data.py build",
        language="bash",
    )
    st.stop()

manifest = load_manifest(str(MANIFEST_PATH))
split_names = list(manifest["splits"])
preferred_order = [
    "train_curated",
    "train_control_matched",
    "train_clean",
    "train_clean_lenient",
    "dev",
    "test_alfa",
    "test_nl2bash",
    "train_nl2bash_only",
    "train_alfa_only",
]
ordered_splits = [name for name in preferred_order if name in split_names]
ordered_splits += [name for name in split_names if name not in ordered_splits]

with st.sidebar:
    st.header("Filtri")
    split = st.selectbox(
        "Split",
        ordered_splits,
        format_func=lambda name: f"{name} · {SPLIT_INFO.get(name, (name, ''))[0]}",
        key="split",
    )
    if st.session_state.get("_active_split") != split:
        st.session_state["_active_split"] = split
        st.session_state["query"] = ""
        st.session_state["sources"] = []
        st.session_state["utility"] = "Tutte"
        st.session_state["difficulty"] = "Tutte"
        st.session_state["page"] = 1
        st.session_state["detail_index"] = 1
    split_summary = manifest["splits"][split]
    rows = load_split(str(DATA_DIR / split_summary["file"]))

    st.caption(SPLIT_INFO.get(split, ("", ""))[1])

    query = st.text_input(
        "Cerca",
        placeholder="prompt, comando, id o utility…",
        help="Ricerca case-insensitive su prompt, comando, id e utility.",
        key="query",
    )

    all_sources = sorted({row.get("source", "") for row in rows})
    sources = st.multiselect(
        "Sorgente",
        all_sources,
        help="Vuoto = tutte le sorgenti.",
        key="sources",
    )

    utilities = sorted({row.get("utility", "") for row in rows if row.get("utility")})
    utility = st.selectbox(
        "Utility",
        ["Tutte", *utilities],
        key="utility",
    )

    difficulties = sorted({row["difficulty"] for row in rows if row.get("difficulty")})
    difficulty = "Tutte"
    if difficulties:
        difficulty = st.selectbox(
            "Difficoltà (ALFA test)",
            ["Tutte", *difficulties],
            key="difficulty",
        )

    st.divider()
    page_size = st.selectbox("Righe per pagina", [20, 50, 100], key="page_size")
    st.caption(f"Data: `{DATA_DIR}`")
    st.caption(f"Tokenizer: `{TOKENIZER_PATH.name}`")

label, description = SPLIT_INFO.get(split, (split, ""))
st.subheader(f"{split} · {label}")
st.write(description)

stats = split_summary["token_stats"]
metric_cols = st.columns(4)
metric_cols[0].metric("Righe", f"{stats['examples']:,}")
metric_cols[1].metric("Token input", f"{stats['input_tokens']:,}")
metric_cols[2].metric("Token assistant", f"{stats['assistant_tokens']:,}")
metric_cols[3].metric("Lunghezza input p95", f"{stats['input_p95']:,}")

if stats["too_long"]:
    st.warning(f"{stats['too_long']:,} esempi superano la context window di 2.048 token.")

visible = filtered_rows(rows, query, sources, utility, difficulty)
if len(visible) != len(rows):
    st.info(f"Filtro attivo: {len(visible):,} di {len(rows):,} righe.")

if not visible:
    st.warning("Nessun esempio corrisponde ai filtri.")
    st.stop()

total_pages = max(1, math.ceil(len(visible) / page_size))
page_key = "page"
st.session_state[page_key] = min(
    max(1, int(st.session_state.get(page_key, 1))), total_pages
)
page = st.number_input(
    "Pagina",
    min_value=1,
    max_value=total_pages,
    key=page_key,
    help=f"{total_pages:,} pagine",
)

start = (page - 1) * page_size
page_rows = visible[start : start + page_size]
st.caption(f"Righe {start + 1:,}–{start + len(page_rows):,} di {len(visible):,}")

has_bash2 = any(row.get("bash2") for row in page_rows)
has_difficulty = any(row.get("difficulty") for row in page_rows)
table_rows = []
for row in page_rows:
    item = {
        "id": row.get("id", ""),
        "source": row.get("source", ""),
        "utility": row.get("utility", ""),
        "prompt": row.get("nl", ""),
        "bash": row.get("bash", ""),
    }
    if has_difficulty:
        item["difficulty"] = row.get("difficulty", "")
    if has_bash2:
        item["bash2"] = row.get("bash2", "")
    table_rows.append(item)

st.dataframe(table_rows, hide_index=True, width="stretch")

detail_index_key = "detail_index"
st.session_state[detail_index_key] = min(
    max(1, int(st.session_state.get(detail_index_key, 1))), len(page_rows)
)
detail_index = st.number_input(
    "Riga nella pagina da aprire",
    min_value=1,
    max_value=len(page_rows),
    key=detail_index_key,
)
record = page_rows[detail_index - 1]

st.divider()
st.subheader(record["id"])
meta_cols = st.columns(4)
meta_cols[0].metric("Sorgente", record.get("source", "—"))
meta_cols[1].metric("Utility", record.get("utility", "—"))
meta_cols[2].metric("Split originale", record.get("source_split", "—"))
meta_cols[3].metric("Difficoltà", record.get("difficulty", "—"))

st.markdown("**Prompt in linguaggio naturale**")
st.text(record["nl"])

if record.get("bash2"):
    st.markdown("**Comandi di riferimento**")
    command_tab_a, command_tab_b = st.tabs(["Comando A (primario)", "Comando B (equivalente)"])
    with command_tab_a:
        st.code(record["bash"], language="bash")
    with command_tab_b:
        st.code(record["bash2"], language="bash")
    if st.session_state.get("_active_detail") != record["id"]:
        st.session_state["_active_detail"] = record["id"]
        st.session_state["command"] = "bash"
    command_choice = st.radio(
        "Comando da tokenizzare",
        ["bash", "bash2"],
        horizontal=True,
        format_func=lambda key: "Comando A" if key == "bash" else "Comando B",
        key="command",
    )
    selected_bash = record[command_choice]
else:
    st.markdown("**Comando di riferimento**")
    st.code(record["bash"], language="bash")
    selected_bash = record["bash"]

st.caption(f"Provenienza: {record.get('provenance', '—')}")

chat = ChatTemplate()
try:
    tokenizer = get_tokenizer(str(TOKENIZER_PATH))
    encoded = chat.encode(tokenizer, record["nl"], selected_bash)
except Exception as exc:  # pragma: no cover - surfaced in the UI
    st.error(f"Impossibile tokenizzare l'esempio: {exc}")
    st.json(record)
    st.stop()

chat_tab, tokens_tab, json_tab = st.tabs(["Chat template", "Token e maschera", "JSON"])

with chat_tab:
    st.markdown(
        "Il rendering usa il template congelato. `loss=0` sul prefisso, "
        "`loss=1` sul comando e su `assistant_end`."
    )
    st.code(chat.render(record["nl"], selected_bash), language="text")

with tokens_tab:
    token_metrics = st.columns(3)
    token_metrics[0].metric("Token input", f"{encoded['n_input_tokens']:,}")
    token_metrics[1].metric("Token assistant", f"{encoded['n_assistant_tokens']:,}")
    token_metrics[2].metric("Context window", "OK" if not encoded["too_long"] else "SUPERATA")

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
    st.dataframe(token_rows, hide_index=True, width="stretch")
    st.caption(
        "Il loader SFT deve shiftare i target di una posizione: "
        "`target[t] = input_ids[t + 1]`, usando `loss_mask[t + 1]`. "
        f"`assistant_start={encoded['assistant_start']}`, "
        f"`assistant_end={encoded['assistant_end']}`."
    )

with json_tab:
    st.json(record)

with st.expander("Legenda degli split e delle metriche"):
    st.markdown(
        """
        - **Token input**: tutti i token non-padding della sequenza chat, inclusi
          BOS, prompt, delimitatori e risposta.
        - **Token assistant**: i token non mascherati su cui si calcola la loss,
          cioè comando + `assistant_end`.
        - **Tuning**: solo `train_curated` e `train_control_matched` sono i due
          bracci dell'esperimento; `dev` serve per le decisioni; i due `test_*`
          restano congelati.
        - La pipeline rimuove prompt e comandi sovrapposti ai test, ma i due test
          non sono indipendenti tra loro: vanno riportati separatamente.
        """
    )
