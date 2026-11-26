"""Small native Streamlit presentation helpers shared by the documentation pages."""

from __future__ import annotations

from typing import Any, Sequence

import streamlit as st


def page_header(title: str, subtitle: str, *, icon: str | None = None) -> None:
    st.title(title, icon=icon)
    st.caption(subtitle)


def callout(
    title: str,
    body: str,
    *,
    icon: str = ":material/info:",
    kind: str = "info",
) -> None:
    renderers = {
        "info": st.info,
        "warning": st.warning,
        "success": st.success,
    }
    try:
        renderer = renderers[kind]
    except KeyError as exc:
        raise ValueError(f"Unknown callout kind: {kind}") from exc
    renderer(body, title=title, icon=icon)


def metric_row(
    items: Sequence[tuple[str, str]], *, columns: int | None = None
) -> None:
    if not items:
        return
    cols = st.columns(columns or len(items))
    for col, (label, value) in zip(cols, items):
        col.metric(label, value)


def table(
    rows: Sequence[dict[str, Any]],
    *,
    alt: str,
    column_config: dict[str, Any] | None = None,
    column_order: Sequence[str] | None = None,
) -> None:
    kwargs: dict[str, Any] = {
        "hide_index": True,
        "width": "stretch",
        "alt": alt,
    }
    if column_config is not None:
        kwargs["column_config"] = column_config
    if column_order is not None:
        kwargs["column_order"] = list(column_order)
    st.dataframe(rows, **kwargs)


def bullet_list(items: Sequence[str]) -> None:
    for item in items:
        st.markdown(f"- {item}")


__all__ = ["bullet_list", "callout", "metric_row", "page_header", "table"]
