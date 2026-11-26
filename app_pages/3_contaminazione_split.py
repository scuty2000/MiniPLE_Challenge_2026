"""Contaminazione e split: perché i dati sono stati ripuliti e come sono divisi."""

from __future__ import annotations

import streamlit as st

import viewer_data as vd
from viewer_ui import bullet_list, callout, page_header, table

manifest = vd.load_manifest()
analysis = vd.load_analysis()
alignment = vd.check_alignment(manifest, analysis)

page_header(
    "Contaminazione e split",
    "Perché i dati sono stati ripuliti e come sono stati costruiti gli split",
    icon=":material/shield:",
)

callout(
    "Il problema in tre punti",
    "1. Gli split ufficiali NL2Bash non sono del tutto disgiunti: alcuni prompt "
    "compaiono sia in train sia in dev o test.\n"
    "2. ALFA train contiene una parte consistente del test NL2Bash: addestrarlo "
    "così com'è renderebbe il test una misura di memorizzazione.\n"
    "3. ALFA train e ALFA test condividono comandi, anche quando il prompt è "
    "diverso. Per questo la decontaminazione controlla sia i prompt sia i comandi.",
    icon=":material/report:",
    kind="warning",
)

if alignment.ok and analysis is not None:
    st.subheader("Sovrapposizioni tra i dati")
    st.caption(
        "Le righe a sinistra sono quelle del primo insieme; prompt e comandi "
        "condivisi sono conteggiati sull'insieme di destra. Le colonne near_* "
        "indicano similarità lessicale, non solo uguaglianza esatta."
    )
    table(
        vd.overlap_rows(analysis),
        alt="Sovrapposizioni esatte e near-duplicate tra sorgenti e split",
        column_order=(
            "confronto",
            "righe_sinistra",
            "prompt_condivisi",
            "comandi_condivisi",
            "coppie_esatte",
            "near_prompt",
            "near_command",
        ),
    )

    st.subheader("Audit degli split ufficiali NL2Bash")
    st.caption(
        "Prima di qualsiasi intervento: anche gli split ufficiali hanno prompt "
        "e comandi in comune. I numeri qui sotto sono quelli grezzi."
    )
    table(
        vd.official_audit_rows(analysis),
        alt="Sovrapposizioni esatte tra gli split ufficiali NL2Bash",
        column_order=(
            "confronto",
            "prompt_esatti",
            "comandi_esatti",
            "coppie_esatte",
        ),
    )

    st.subheader("Sensibilità della soglia near-duplicate")
    st.caption(
        "La pipeline usa soglie di similarità per rimuovere coppie simili ma "
        "non identiche. Il grafico mostra quanti esempi cambierebbero al variare "
        "della soglia: è un controllo di robustezza, non una scelta automatica."
    )
    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.markdown("**ALFA train → ALFA test**")
        st.line_chart(
            vd.threshold_rows(
                analysis, "threshold_sensitivity_alfa_train_vs_alfa_test"
            ),
            x="threshold",
            y=["any_overlap", "near_prompt", "near_command"],
            alt="Sovrapposizioni ALFA train e ALFA test al variare della soglia",
        )
    with chart_right:
        st.markdown("**ALFA train → test NL2Bash**")
        st.line_chart(
            vd.threshold_rows(
                analysis, "threshold_sensitivity_alfa_train_vs_nl2bash_test"
            ),
            x="threshold",
            y=["any_overlap", "near_prompt", "near_command"],
            alt="Sovrapposizioni ALFA train e test NL2Bash al variare della soglia",
        )

    st.subheader("Controlli finali di leakage")
    leakage = vd.leakage_rows(analysis)
    failed = [row for row in leakage if row["stato"] != "PASS"]
    all_zero = bool(leakage) and not failed
    if all_zero and analysis.get("leakage_pass") is not False:
        st.badge("PASS", color="green", icon=":material/check_circle:")
        st.markdown(
            f"**Esito: PASS — {len(leakage)}/{len(leakage)} controlli a zero.**"
        )
    elif leakage:
        st.badge("FAIL", color="red", icon=":material/error:")
        st.error(
            f"Esito: FAIL — {len(failed)}/{len(leakage)} controlli non sono a zero.",
            icon=":material/error:",
        )
    else:
        st.warning(
            "Nessun controllo di leakage disponibile nell'analisi.",
            icon=":material/warning:",
        )
    table(
        leakage,
        alt="Controlli di leakage tra split di addestramento, dev e test",
        column_order=("controllo", "rimossi", "stato"),
    )

    test_overlap = analysis.get("overlaps", {}).get(
        "nl2bash_test__vs__alfa_test", {}
    )
    callout(
        "I due test non sono indipendenti",
        "I due test non sono indipendenti: "
        f"{vd.format_int(test_overlap.get('any_overlap'))} righe del test NL2Bash "
        "toccano il test ALFA, con "
        f"{vd.format_int(test_overlap.get('matched_right_prompts'))} prompt, "
        f"{vd.format_int(test_overlap.get('matched_right_commands'))} comandi e "
        f"{vd.format_int(test_overlap.get('exact_pair'))} coppia esatta in comune. "
        "I due benchmark vanno riportati separatamente e non trattati come "
        "campioni indipendenti.",
        icon=":material/warning:",
        kind="warning",
    )

else:
    callout(
        "Analisi non allineata alla build locale",
        "Il manifest degli split è la fonte autorevole. L'analisi salvata non "
        "corrisponde agli hash correnti oppure non è disponibile: per evitare "
        "numeri sbagliati, le sezioni derivate dall'analisi restano nascoste.",
        icon=":material/warning:",
        kind="warning",
    )
    if alignment.mismatched_splits:
        st.caption(
            "Split non allineati: "
            + ", ".join(f"`{name}`" for name in alignment.mismatched_splits)
        )
    st.markdown("Rigenera l'analisi con:")
    st.code("python prepare_nl2bash_data.py analyze", language="bash")
    st.caption(
        "La tabella degli split finali qui sotto viene dal manifest locale e "
        "resta quindi disponibile."
    )

st.subheader("La politica di pulizia")
bullet_list(
    [
        "**Decontaminazione rigorosa.** Il pool principale rimuove prompt e "
        "comandi che coincidono o sono near-duplicate rispetto a dev e a "
        "entrambi i test.",
        "**Variante permissiva.** Il pool `train_clean_lenient` conserva le "
        "sovrapposizioni in cui coincide solo il comando; serve per un confronto "
        "di sensibilità, non è il pool principale.",
        "**Deduplicazione esatta.** Le coppie identiche vengono tenute una sola "
        "volta, con preferenza per la provenienza NL2Bash.",
    ]
)

st.subheader("Cosa è stato rimosso")
table(
    vd.decontamination_rows(manifest),
    alt="Esempi rimossi dalla decontaminazione per pool",
    column_order=("pool", "rimossi", "dettaglio"),
)

st.subheader("Gli split finali")
st.caption(
    "Questa tabella viene dal manifest locale, la fonte autorevole. "
    "Il ruolo e la colonna “quando usarlo” spiegano come trattare ogni split."
)
table(
    vd.split_summary_rows(manifest),
    alt="Gli split finali con ruolo, dimensione e utilizzo previsto",
    column_order=(
        "split",
        "nome",
        "ruolo",
        "esempi",
        "token_input",
        "token_risposta",
        "quando_usarlo",
    ),
)

callout(
    "Manifest e analisi hanno ruoli diversi",
    "Il manifest descrive la build effettiva ed è la fonte autorevole. "
    "L'analisi è un report derivato: viene confrontata con gli hash del manifest "
    "e, se non è allineata, non viene usata per popolare questa pagina.",
    icon=":material/verified:",
)
