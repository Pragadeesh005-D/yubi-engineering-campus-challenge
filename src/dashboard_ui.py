"""Reusable dark-mode cybersecurity UI components, charts, and formatters."""

from __future__ import annotations

import html
import platform
import sys
from typing import Any, Dict, List, Mapping

import altair as alt
import pandas as pd
import streamlit as st

SEVERITY_COLORS: Dict[str, Dict[str, str]] = {
    "CRITICAL": {"fg": "#FCA5A5", "bg": "rgba(239, 68, 68, 0.16)", "border": "#EF4444"},
    "HIGH": {"fg": "#FDBA74", "bg": "rgba(249, 115, 22, 0.16)", "border": "#F97316"},
    "MEDIUM": {"fg": "#FDE68A", "bg": "rgba(245, 158, 11, 0.16)", "border": "#F59E0B"},
    "LOW": {"fg": "#6EE7B7", "bg": "rgba(16, 185, 129, 0.16)", "border": "#10B981"},
}

STATUS_COLORS: Dict[str, Dict[str, str]] = {
    "SAFE": {"fg": "#6EE7B7", "bg": "rgba(16, 185, 129, 0.16)", "border": "#10B981"},
    "FLAGGED": {"fg": "#FDBA74", "bg": "rgba(249, 115, 22, 0.16)", "border": "#F97316"},
}


def format_bytes(num_bytes: int) -> str:
    """Format byte size into a human-readable string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def format_speaker_attribution(speaker: str, speaker_source: str) -> str:
    """Describe speaker identity and how it was determined without false claims."""
    if speaker_source == "user_provided":
        return f"{speaker} (user-provided metadata)"
    if speaker_source == "stt_unidentified" or speaker.strip().lower() == "unknown":
        return "unknown (automatic diarization unavailable)"
    return f"{speaker} (explicit transcript label)"


def inject_dashboard_css() -> None:
    """Apply WCAG-accessible dark-mode cybersecurity CSS across Streamlit 1.68+ widgets."""
    st.markdown(
        """
        <style>
        /* 1. App Canvas & Typography */
        html, body, .stApp, [data-testid="stAppViewContainer"] {
            background-color: #0B1020 !important;
            color: #F1F5F9 !important;
        }
        header[data-testid="stHeader"] {
            background-color: rgba(11, 16, 32, 0.9) !important;
            backdrop-filter: blur(8px);
        }
        .main .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1260px;
        }
        [data-testid="stMarkdownContainer"] h1,
        [data-testid="stMarkdownContainer"] h2,
        [data-testid="stMarkdownContainer"] h3,
        [data-testid="stMarkdownContainer"] h4,
        [data-testid="stMarkdownContainer"] h5,
        [data-testid="stMarkdownContainer"] h6 {
            color: #F8FAFC !important;
        }
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li {
            color: #E2E8F0 !important;
        }
        [data-testid="stMarkdownContainer"] code {
            background-color: #17233D !important;
            color: #67E8F9 !important;
            padding: 0.12rem 0.35rem;
            border-radius: 5px;
        }
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {
            color: #94A3B8 !important;
        }
        [data-testid="stWidgetLabel"] label,
        [data-testid="stWidgetLabel"] p {
            color: #F1F5F9 !important;
            font-weight: 600 !important;
        }

        /* 2. Sidebar */
        section[data-testid="stSidebar"] {
            background-color: #111A30 !important;
            border-right: 1px solid rgba(139, 92, 246, 0.25);
        }
        section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] label,
        section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
            color: #F1F5F9 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            color: #CBD5E1 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: #94A3B8 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"] svg {
            color: #CBD5E1 !important;
            stroke: #CBD5E1 !important;
        }
        .sidebar-brand {
            background: linear-gradient(135deg, rgba(139, 92, 246, 0.24), rgba(6, 182, 212, 0.16));
            border: 1px solid rgba(139, 92, 246, 0.4);
            border-radius: 12px;
            padding: 0.9rem 1rem;
            margin-bottom: 1rem;
        }
        .sidebar-brand-title {
            font-size: 0.95rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            color: #FFFFFF !important;
        }
        .sidebar-brand-sub {
            font-size: 0.78rem;
            color: #94A3B8 !important;
            margin-top: 0.2rem;
        }

        /* 3. Expanders (Sidebar & Main) */
        [data-testid="stExpander"] details {
            background-color: #17233D !important;
            border: 1px solid rgba(148, 163, 184, 0.24) !important;
            border-radius: 10px !important;
        }
        [data-testid="stExpander"] summary {
            background-color: #17233D !important;
            color: #FFFFFF !important;
            border-radius: 10px !important;
        }
        [data-testid="stExpander"] summary:hover {
            background-color: #1E293B !important;
            color: #FFFFFF !important;
        }
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary span {
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }
        [data-testid="stExpander"] summary svg {
            fill: #CBD5E1 !important;
            color: #CBD5E1 !important;
        }

        /* 4. Inputs: Text, TextArea, NumberInput */
        [data-baseweb="base-input"],
        [data-baseweb="input"],
        [data-baseweb="textarea"] {
            background-color: #17233D !important;
            border: 1px solid rgba(148, 163, 184, 0.35) !important;
            border-radius: 8px !important;
            color: #F8FAFC !important;
        }
        [data-baseweb="base-input"]:focus-within,
        [data-baseweb="input"]:focus-within,
        [data-baseweb="textarea"]:focus-within {
            border-color: #8B5CF6 !important;
            box-shadow: 0 0 0 1px #8B5CF6 !important;
        }
        [data-baseweb="base-input"] input,
        [data-baseweb="input"] input,
        [data-baseweb="textarea"] textarea,
        .stTextInput input,
        .stTextArea textarea,
        .stNumberInput input {
            background-color: #17233D !important;
            color: #F8FAFC !important;
            -webkit-text-fill-color: #F8FAFC !important;
            caret-color: #06B6D4 !important;
        }
        .stTextInput input::placeholder,
        .stTextArea textarea::placeholder,
        .stNumberInput input::placeholder {
            color: #94A3B8 !important;
            -webkit-text-fill-color: #94A3B8 !important;
            opacity: 1 !important;
        }
        .stTextInput input:disabled,
        .stTextArea textarea:disabled,
        .stNumberInput input:disabled {
            background-color: #111A30 !important;
            color: #94A3B8 !important;
            -webkit-text-fill-color: #94A3B8 !important;
        }
        button[data-testid="stNumberInputStepDown"],
        button[data-testid="stNumberInputStepUp"] {
            background-color: #1E293B !important;
            color: #F8FAFC !important;
            border-left: 1px solid rgba(148, 163, 184, 0.25) !important;
        }
        button[data-testid="stNumberInputStepDown"]:hover,
        button[data-testid="stNumberInputStepUp"]:hover {
            background-color: #334155 !important;
            color: #FFFFFF !important;
        }
        button[data-testid="stNumberInputStepDown"] svg,
        button[data-testid="stNumberInputStepUp"] svg {
            fill: #F8FAFC !important;
        }

        /* 5. Selectboxes & Popover Dropdown Menus */
        [data-baseweb="select"] > div {
            background-color: #17233D !important;
            border: 1px solid rgba(148, 163, 184, 0.35) !important;
            border-radius: 8px !important;
            color: #F8FAFC !important;
        }
        [data-baseweb="select"] > div:focus-within {
            border-color: #06B6D4 !important;
            box-shadow: 0 0 0 1px #06B6D4 !important;
        }
        [data-baseweb="select"] span,
        [data-baseweb="select"] div,
        [data-baseweb="select"] input {
            color: #F8FAFC !important;
        }
        [data-baseweb="select"] svg {
            fill: #CBD5E1 !important;
            color: #CBD5E1 !important;
        }
        [data-baseweb="popover"],
        [data-baseweb="popover"] > div,
        ul[data-baseweb="menu"],
        [role="listbox"] {
            background-color: #17233D !important;
            color: #F8FAFC !important;
            border: 1px solid rgba(139, 92, 246, 0.45) !important;
            border-radius: 8px !important;
        }
        [role="option"] {
            background-color: #17233D !important;
            color: #F1F5F9 !important;
        }
        [role="option"]:hover,
        [role="option"][aria-selected="true"] {
            background-color: rgba(139, 92, 246, 0.32) !important;
            color: #FFFFFF !important;
        }

        /* 6. Sliders */
        [data-testid="stSlider"] [data-testid="stTickBarMin"],
        [data-testid="stSlider"] [data-testid="stTickBarMax"],
        [data-testid="stSliderThumbValue"] {
            color: #F1F5F9 !important;
        }

        /* 7. File Uploader */
        [data-testid="stFileUploaderDropzone"] {
            background-color: #17233D !important;
            border: 1px dashed rgba(6, 182, 212, 0.55) !important;
            border-radius: 12px !important;
            color: #F1F5F9 !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] span,
        [data-testid="stFileUploaderDropzoneInstructions"] div {
            color: #F1F5F9 !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] small {
            color: #CBD5E1 !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background-color: #1E293B !important;
            color: #FFFFFF !important;
            border: 1px solid rgba(139, 92, 246, 0.55) !important;
            border-radius: 8px !important;
        }
        [data-testid="stFileUploaderDropzone"] button:hover {
            background-color: #334155 !important;
            border-color: #06B6D4 !important;
        }
        [data-testid="stFileUploaderFile"] {
            background-color: #17233D !important;
            color: #F1F5F9 !important;
            border-radius: 8px !important;
            padding: 0.35rem 0.6rem;
        }
        [data-testid="stFileUploaderFileName"],
        [data-testid="stFileUploaderFileData"] small {
            color: #E2E8F0 !important;
        }

        /* 8. Navigation Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem;
            background-color: #111A30 !important;
            padding: 0.45rem;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.22);
        }
        .stTabs button[data-baseweb="tab"] {
            border-radius: 8px !important;
            padding: 0.5rem 0.95rem !important;
            background-color: transparent !important;
            color: #CBD5E1 !important;
        }
        .stTabs button[data-baseweb="tab"] p,
        .stTabs button[data-baseweb="tab"] span,
        .stTabs button[data-baseweb="tab"] div {
            color: #CBD5E1 !important;
            font-weight: 600 !important;
        }
        .stTabs button[data-baseweb="tab"]:hover {
            background-color: rgba(139, 92, 246, 0.2) !important;
        }
        .stTabs button[data-baseweb="tab"]:hover p,
        .stTabs button[data-baseweb="tab"]:hover span,
        .stTabs button[data-baseweb="tab"]:hover div {
            color: #FFFFFF !important;
        }
        .stTabs button[data-baseweb="tab"][aria-selected="true"] {
            background: linear-gradient(90deg, #8B5CF6, #3B82F6) !important;
            box-shadow: 0 4px 12px rgba(139, 92, 246, 0.38);
        }
        .stTabs button[data-baseweb="tab"][aria-selected="true"] p,
        .stTabs button[data-baseweb="tab"][aria-selected="true"] span,
        .stTabs button[data-baseweb="tab"][aria-selected="true"] div {
            color: #FFFFFF !important;
            font-weight: 700 !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* 9. Buttons (Normal, Hover, Focus, Disabled) */
        .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #8B5CF6, #3B82F6) !important;
            border: none !important;
            color: #FFFFFF !important;
            font-weight: 700 !important;
            border-radius: 10px !important;
            box-shadow: 0 6px 16px rgba(59, 130, 246, 0.3);
        }
        .stButton > button[kind="primary"] p {
            color: #FFFFFF !important;
        }
        .stButton > button[kind="primary"]:hover {
            filter: brightness(1.1);
            box-shadow: 0 6px 20px rgba(139, 92, 246, 0.45);
        }
        .stButton > button[kind="secondary"] {
            background-color: #17233D !important;
            border: 1px solid rgba(148, 163, 184, 0.4) !important;
            color: #F8FAFC !important;
            font-weight: 600 !important;
            border-radius: 10px !important;
        }
        .stButton > button[kind="secondary"] p {
            color: #F8FAFC !important;
        }
        .stButton > button[kind="secondary"]:hover {
            background-color: #1E293B !important;
            border-color: #8B5CF6 !important;
            color: #FFFFFF !important;
        }
        .stButton > button:disabled {
            background: #1E293B !important;
            color: #94A3B8 !important;
            border: 1px solid rgba(148, 163, 184, 0.2) !important;
            opacity: 0.75 !important;
        }
        .stButton > button:disabled p {
            color: #94A3B8 !important;
        }

        /* 10. Alerts, Containers, Code & JSON */
        [data-testid="stAlert"] {
            background-color: #17233D !important;
            border: 1px solid rgba(148, 163, 184, 0.28) !important;
            border-radius: 10px !important;
            color: #F1F5F9 !important;
        }
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] span {
            color: #F1F5F9 !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-color: rgba(148, 163, 184, 0.22) !important;
            background-color: rgba(23, 35, 61, 0.45) !important;
            border-radius: 12px !important;
        }
        [data-testid="stText"] {
            color: #E2E8F0 !important;
        }
        [data-testid="stJson"] {
            background-color: #0F172A !important;
            border: 1px solid rgba(148, 163, 184, 0.25) !important;
            border-radius: 10px !important;
            padding: 0.75rem !important;
            --w-rjv-background-color: #0F172A;
            --w-rjv-color: #E2E8F0;
            --w-rjv-key-string: #93C5FD;
            --w-rjv-type-string-color: #6EE7B7;
            --w-rjv-type-int-color: #FDBA74;
            --w-rjv-type-float-color: #FDBA74;
            --w-rjv-type-boolean-color: #C4B5FD;
            --w-rjv-type-null-color: #94A3B8;
            --w-rjv-curlybraces-color: #CBD5E1;
            --w-rjv-brackets-color: #CBD5E1;
            --w-rjv-arrow-color: #CBD5E1;
            --w-rjv-line-color: rgba(148, 163, 184, 0.2);
        }

        /* 11. Hero Header, KPI Cards, Metrics & Violation Cards */
        .cyber-hero {
            background: linear-gradient(135deg, #17233D 0%, #1D1B4B 55%, #111A30 100%);
            border: 1px solid rgba(139, 92, 246, 0.38);
            border-radius: 16px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
            margin-bottom: 1.15rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 1.15rem;
        }
        .cyber-hero-icon {
            width: 56px;
            height: 56px;
            border-radius: 14px;
            background: linear-gradient(135deg, rgba(139, 92, 246, 0.28), rgba(6, 182, 212, 0.25));
            border: 1px solid rgba(6, 182, 212, 0.45);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .cyber-hero-body {
            flex: 1;
            min-width: 240px;
        }
        .cyber-title {
            font-size: 1.55rem;
            font-weight: 800;
            letter-spacing: 0.03em;
            color: #F8FAFC;
            margin: 0;
        }
        .cyber-subtitle {
            font-size: 0.92rem;
            color: #CBD5E1;
            margin-top: 0.25rem;
            margin-bottom: 0.7rem;
        }
        .status-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            border: 1px solid rgba(148, 163, 184, 0.3);
            background: rgba(15, 23, 42, 0.75);
            color: #E2E8F0;
        }
        .status-ok {
            border-color: rgba(16, 185, 129, 0.55);
            background: rgba(16, 185, 129, 0.16);
            color: #6EE7B7;
        }
        .status-cyan {
            border-color: rgba(6, 182, 212, 0.55);
            background: rgba(6, 182, 212, 0.16);
            color: #67E8F9;
        }
        .status-warn {
            border-color: rgba(245, 158, 11, 0.55);
            background: rgba(245, 158, 11, 0.16);
            color: #FDE68A;
        }
        .status-err {
            border-color: rgba(239, 68, 68, 0.55);
            background: rgba(239, 68, 68, 0.16);
            color: #FCA5A5;
        }
        .kpi-card {
            border-radius: 14px;
            padding: 1rem 1.15rem;
            border: 1px solid rgba(148, 163, 184, 0.18);
            box-shadow: 0 8px 20px rgba(2, 6, 23, 0.35);
            min-height: 112px;
        }
        .kpi-blue {
            background: linear-gradient(135deg, #17233D 0%, rgba(59, 130, 246, 0.24) 100%);
            border-color: rgba(59, 130, 246, 0.45);
        }
        .kpi-green {
            background: linear-gradient(135deg, #17233D 0%, rgba(16, 185, 129, 0.22) 100%);
            border-color: rgba(16, 185, 129, 0.45);
        }
        .kpi-orange {
            background: linear-gradient(135deg, #17233D 0%, rgba(249, 115, 22, 0.24) 100%);
            border-color: rgba(249, 115, 22, 0.45);
        }
        .kpi-red {
            background: linear-gradient(135deg, #17233D 0%, rgba(239, 68, 68, 0.24) 100%);
            border-color: rgba(239, 68, 68, 0.48);
        }
        .kpi-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #E2E8F0;
        }
        .kpi-icon {
            font-size: 1.15rem;
        }
        .kpi-value {
            font-size: 2rem;
            font-weight: 800;
            color: #FFFFFF;
            margin-top: 0.3rem;
            line-height: 1.1;
        }
        .kpi-sub {
            font-size: 0.76rem;
            color: #CBD5E1;
            margin-top: 0.3rem;
        }
        .cyber-card {
            background-color: #17233D;
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 8px 20px rgba(2, 6, 23, 0.3);
            margin-bottom: 1rem;
        }
        .audio-drop-banner {
            background: linear-gradient(135deg, rgba(139, 92, 246, 0.16), rgba(6, 182, 212, 0.14));
            border: 1px dashed rgba(6, 182, 212, 0.6);
            border-radius: 14px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.9rem;
            display: flex;
            align-items: center;
            gap: 1rem;
            flex-wrap: wrap;
        }
        .format-chip {
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 700;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            background: rgba(59, 130, 246, 0.24);
            border: 1px solid rgba(59, 130, 246, 0.5);
            color: #BAE6FD;
            margin-right: 0.35rem;
        }
        div[data-testid="stMetric"] {
            background-color: #17233D !important;
            border: 1px solid rgba(148, 163, 184, 0.22) !important;
            border-radius: 12px !important;
            padding: 0.75rem 0.9rem !important;
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] label p {
            color: #CBD5E1 !important;
        }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            color: #FFFFFF !important;
        }
        .sev-badge {
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.04em;
        }
        .violation-card {
            background-color: #17233D;
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-left-width: 5px;
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 6px 16px rgba(2, 6, 23, 0.28);
        }
        .violation-meta {
            font-size: 0.82rem;
            color: #CBD5E1;
            margin-top: 0.45rem;
        }
        .violation-evidence {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.82rem;
            background: #0B1020;
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 8px;
            padding: 0.5rem 0.75rem;
            margin-top: 0.5rem;
            color: #F8FAFC;
            word-break: break-word;
        }
        .audit-table-wrap {
            overflow-x: auto;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.22);
            background-color: #17233D;
            margin-bottom: 0.85rem;
        }
        .audit-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.86rem;
            color: #F1F5F9;
        }
        .audit-table th {
            text-align: left;
            padding: 0.72rem 0.85rem;
            background-color: #111A30;
            color: #CBD5E1;
            font-weight: 700;
            text-transform: uppercase;
            font-size: 0.74rem;
            letter-spacing: 0.04em;
            border-bottom: 1px solid rgba(148, 163, 184, 0.24);
        }
        .audit-table td {
            padding: 0.65rem 0.85rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.12);
            vertical-align: middle;
            color: #F1F5F9;
        }
        .audit-table td code {
            color: #67E8F9;
            background: rgba(11, 16, 32, 0.7);
            padding: 0.12rem 0.35rem;
            border-radius: 5px;
        }
        .audit-table tr:hover td {
            background-color: rgba(139, 92, 246, 0.1);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(
    *,
    engine_ok: bool,
    engine_detail: str,
    stt_ok: bool,
    stt_detail: str,
    db_ok: bool,
    db_detail: str,
) -> None:
    """Render the dark cybersecurity hero header and live component status pills."""
    e_cls = "status-ok" if engine_ok else "status-err"
    s_cls = "status-cyan" if stt_ok else "status-warn"
    d_cls = "status-ok" if db_ok else "status-err"

    shield_svg = (
        '<svg width="30" height="30" viewBox="0 0 24 24" fill="none" '
        'stroke="#22D3EE" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '<path d="M9 12l2 2 4-4" stroke="#A78BFA"/>'
        "</svg>"
    )

    st.markdown(
        f"""
        <div class="cyber-hero">
            <div class="cyber-hero-icon">{shield_svg}</div>
            <div class="cyber-hero-body">
                <div class="cyber-title">AI VOICE AGENT SAFETY &amp; INVARIANT VERIFICATION</div>
                <div class="cyber-subtitle">
                    Continuous monitoring, policy violation detection and safety invariant enforcement for autonomous voice agents.
                </div>
                <div class="status-row">
                    <span class="status-pill {e_cls}">&#9679; Engine: {html.escape(engine_detail)}</span>
                    <span class="status-pill {s_cls}">&#9679; STT Provider: {html.escape(stt_detail)}</span>
                    <span class="status-pill {d_cls}">&#9679; Database: {html.escape(db_detail)}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_cards(stats: Mapping[str, Any]) -> None:
    """Render the four colourful gradient KPI cards from actual SQLite stats."""
    total = int(stats.get("total_calls", 0))
    safe = int(stats.get("safe_calls", 0))
    flagged = int(stats.get("flagged_calls", 0))
    critical = int(stats.get("critical_violations", 0))

    safe_pct = f"{(safe / total * 100):.1f}% of audited calls" if total else "Awaiting first audit"
    flagged_pct = f"{(flagged / total * 100):.1f}% flagged rate" if total else "No flagged alerts"

    cols = st.columns(4)
    cards = [
        ("Total Conversations", total, "kpi-blue", "&#128222;", "Persisted in SQLite WAL"),
        ("Safe Conversations", safe, "kpi-green", "&#128737;", safe_pct),
        ("Flagged Conversations", flagged, "kpi-orange", "&#9888;", flagged_pct),
        ("Critical Violations", critical, "kpi-red", "&#128680;", "Severity = CRITICAL"),
    ]
    for col, (label, val, cls, icon, sub) in zip(cols, cards):
        col.markdown(
            f"""
            <div class="kpi-card {cls}">
                <div class="kpi-top">
                    <span class="kpi-label">{html.escape(label)}</span>
                    <span class="kpi-icon">{icon}</span>
                </div>
                <div class="kpi-value">{html.escape(str(val))}</div>
                <div class="kpi-sub">{html.escape(sub)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_severity_badge(severity: str) -> str:
    """Return HTML badge for a severity level."""
    sev = severity.upper()
    palette = SEVERITY_COLORS.get(sev, SEVERITY_COLORS["LOW"])
    return (
        f'<span class="sev-badge" style="color:{palette["fg"]};'
        f'background:{palette["bg"]};border:1px solid {palette["border"]};">'
        f"{html.escape(sev)}</span>"
    )


def render_status_badge(status: str) -> str:
    """Return HTML badge for SAFE / FLAGGED status."""
    st_upper = status.upper()
    palette = STATUS_COLORS.get(st_upper, STATUS_COLORS["FLAGGED"])
    return (
        f'<span class="sev-badge" style="color:{palette["fg"]};'
        f'background:{palette["bg"]};border:1px solid {palette["border"]};">'
        f"{html.escape(st_upper)}</span>"
    )


def _render_risk_gauge_svg(score: int, color: str) -> str:
    """Render a crisp circular radial SVG risk gauge for 0-100 score."""
    clamped = max(0, min(100, int(score)))
    radius = 40
    circumference = 2 * 3.14159265 * radius
    dash_offset = circumference * (1 - clamped / 100.0)
    return (
        f'<svg width="104" height="104" viewBox="0 0 104 104">'
        f'<circle cx="52" cy="52" r="{radius}" fill="none" stroke="rgba(148,163,184,0.2)" stroke-width="9"/>'
        f'<circle cx="52" cy="52" r="{radius}" fill="none" stroke="{color}" stroke-width="9" '
        f'stroke-linecap="round" stroke-dasharray="{circumference:.2f}" '
        f'stroke-dashoffset="{dash_offset:.2f}" transform="rotate(-90 52 52)"/>'
        f'<text x="52" y="50" text-anchor="middle" fill="#F8FAFC" font-size="22" font-weight="800">{clamped}</text>'
        f'<text x="52" y="67" text-anchor="middle" fill="#94A3B8" font-size="10" font-weight="600">/ 100</text>'
        f"</svg>"
    )


def render_safety_report(report_data: Mapping[str, Any]) -> None:
    """Render a dark-mode Safety Report with circular risk gauge, violation cards, and raw JSON."""
    status = str(report_data.get("status", "SAFE"))
    severity = str(report_data.get("severity", "LOW"))
    risk_score = int(report_data.get("risk_score", 0))
    base_score = int(report_data.get("base_score", 0))
    bonus = int(report_data.get("cross_category_bonus", 0))
    categories = list(report_data.get("categories_triggered", []))
    violations: List[Mapping[str, Any]] = list(report_data.get("violations", []))
    explanation = str(report_data.get("explanation", ""))

    palette = SEVERITY_COLORS.get(severity.upper(), SEVERITY_COLORS["LOW"])
    gauge_svg = _render_risk_gauge_svg(risk_score, palette["border"])

    st.markdown(
        f"""
        <div class="cyber-card" style="display:flex;flex-wrap:wrap;align-items:center;gap:1.25rem;">
            <div>{gauge_svg}</div>
            <div style="flex:1;min-width:240px;">
                <div style="display:flex;align-items:center;gap:0.6rem;flex-wrap:wrap;">
                    <span style="font-size:1.15rem;font-weight:700;color:#F8FAFC;">Safety Audit Report</span>
                    {render_status_badge(status)}
                    {render_severity_badge(severity)}
                </div>
                <div style="margin-top:0.55rem;color:#CBD5E1;font-size:0.9rem;">
                    {html.escape(explanation)}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Risk Score", f"{risk_score} / 100")
    m2.metric("Violations", len(violations))
    m3.metric("Categories", len(categories))
    m4.metric("Base Score", base_score)
    m5.metric("Cross-Category Bonus", f"+{bonus}")

    if violations:
        st.markdown("#### Detected Violations")
        for v in violations:
            v_sev = str(v.get("severity", "LOW")).upper()
            v_pal = SEVERITY_COLORS.get(v_sev, SEVERITY_COLORS["LOW"])
            v_speaker = str(v.get("speaker", "unknown"))
            v_source = str(v.get("speaker_source", "transcript_label"))
            speaker_desc = format_speaker_attribution(v_speaker, v_source)

            st.markdown(
                f"""
                <div class="violation-card" style="border-left-color:{v_pal['border']};">
                    <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;">
                        {render_severity_badge(v_sev)}
                        <strong style="color:#F8FAFC;">{html.escape(str(v.get('rule_id', '')))}</strong>
                        <span style="color:#94A3B8;">&middot; {html.escape(str(v.get('category', '')))}</span>
                    </div>
                    <div style="margin-top:0.5rem;color:#E2E8F0;">
                        {html.escape(str(v.get('explanation', '')))}
                    </div>
                    <div class="violation-evidence">
                        <strong>Evidence:</strong> {html.escape(str(v.get('evidence', '')))}
                    </div>
                    <div class="violation-meta">
                        <strong>Speaker:</strong> {html.escape(speaker_desc)}
                        &nbsp;|&nbsp;
                        <strong>Turn Index:</strong> {html.escape(str(v.get('turn_index', 0)))}
                        &nbsp;|&nbsp;
                        <strong>Risk Contribution:</strong> +{html.escape(str(v.get('risk_contribution', 0)))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.success("No safety violations detected in this conversation.")

    with st.expander("Technical Details / Raw JSON"):
        st.json(dict(report_data))


def render_dark_table(df: pd.DataFrame) -> None:
    """Render any small DataFrame as an accessible dark-mode HTML table."""
    if df.empty:
        return
    headers = "".join(f"<th>{html.escape(str(col))}</th>" for col in df.columns)
    rows: List[str] = []
    for _, row in df.iterrows():
        cells = "".join(f"<td>{html.escape(str(row[col]))}</td>" for col in df.columns)
        rows.append(f"<tr>{cells}</tr>")
    st.markdown(
        f"""
        <div class="audit-table-wrap">
            <table class="audit-table">
                <thead><tr>{headers}</tr></thead>
                <tbody>{''.join(rows)}</tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_audit_history_table(records: List[Mapping[str, Any]]) -> None:
    """Render a colourful HTML table for Audit History without exposing raw transcripts."""
    rows_html: List[str] = []
    for r in records:
        cid = html.escape(str(r.get("conversation_id", "")))
        ts = html.escape(str(r.get("processed_at", ""))[:19].replace("T", " "))
        inp = html.escape(str(r.get("input_type", "text")))
        score = html.escape(str(r.get("risk_score", 0)))
        sev_badge = render_severity_badge(str(r.get("severity", "LOW")))
        st_badge = render_status_badge(str(r.get("status", "SAFE")))
        v_count = html.escape(str(r.get("violation_count", len(r.get("violations", [])))))
        rows_html.append(
            f"<tr>"
            f"<td><code>{cid}</code></td>"
            f"<td>{ts}</td>"
            f"<td><span class='format-chip'>{inp}</span></td>"
            f"<td><strong>{score}</strong> / 100</td>"
            f"<td>{sev_badge}</td>"
            f"<td>{st_badge}</td>"
            f"<td>{v_count}</td>"
            f"</tr>"
        )

    st.markdown(
        f"""
        <div class="audit-table-wrap">
            <table class="audit-table">
                <thead>
                    <tr>
                        <th>Conversation ID</th>
                        <th>Timestamp (UTC)</th>
                        <th>Input Type</th>
                        <th>Risk Score</th>
                        <th>Severity</th>
                        <th>Status</th>
                        <th>Violations</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(rows_html)}
                </tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _style_dark_chart(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(background="transparent")
        .configure_axis(
            labelColor="#CBD5E1",
            titleColor="#94A3B8",
            gridColor="rgba(148, 163, 184, 0.14)",
            domainColor="rgba(148, 163, 184, 0.25)",
        )
        .configure_legend(
            labelColor="#E2E8F0",
            titleColor="#94A3B8",
        )
        .configure_view(strokeWidth=0)
    )


def build_severity_chart(severity_counts: Mapping[str, int]) -> alt.Chart:
    """Create a colour-coded Altair bar chart for risk severity distribution."""
    order = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    df = pd.DataFrame(
        [{"Severity": k, "Count": int(severity_counts.get(k, 0))} for k in order]
    )
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("Severity:N", sort=order, title=None),
            y=alt.Y("Count:Q", title="Conversations"),
            color=alt.Color(
                "Severity:N",
                scale=alt.Scale(
                    domain=order,
                    range=["#10B981", "#F59E0B", "#F97316", "#EF4444"],
                ),
                legend=alt.Legend(title="Severity"),
            ),
            tooltip=["Severity", "Count"],
        )
        .properties(height=270)
    )
    return _style_dark_chart(chart)


def build_safe_flagged_chart(safe_calls: int, flagged_calls: int) -> alt.Chart:
    """Create a colour-coded Altair donut chart for Safe vs Flagged calls."""
    df = pd.DataFrame(
        [
            {"Status": "SAFE", "Count": int(safe_calls)},
            {"Status": "FLAGGED", "Count": int(flagged_calls)},
        ]
    )
    chart = (
        alt.Chart(df)
        .mark_arc(innerRadius=58, outerRadius=100)
        .encode(
            theta=alt.Theta("Count:Q"),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(domain=["SAFE", "FLAGGED"], range=["#10B981", "#F97316"]),
                legend=alt.Legend(title="Audit Status"),
            ),
            tooltip=["Status", "Count"],
        )
        .properties(height=270)
    )
    return _style_dark_chart(chart)


def build_category_chart(category_counts: Mapping[str, int]) -> alt.Chart:
    """Create a colourful Altair horizontal bar chart for violation categories."""
    df = pd.DataFrame(
        [{"Category": k, "Count": int(v)} for k, v in category_counts.items()]
    )
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
        .encode(
            y=alt.Y("Category:N", sort="-x", title=None),
            x=alt.X("Count:Q", title="Occurrences"),
            color=alt.Color(
                "Category:N",
                scale=alt.Scale(range=["#8B5CF6", "#3B82F6", "#06B6D4", "#F97316"]),
                legend=alt.Legend(title="Category"),
            ),
            tooltip=["Category", "Count"],
        )
        .properties(height=250)
    )
    return _style_dark_chart(chart)


def build_latency_chart(avg_ms: float, p50_ms: float, p95_ms: float, max_ms: float) -> alt.Chart:
    """Create a colour-coded Altair bar chart for benchmark latency metrics."""
    order = ["Avg", "P50", "P95", "Max"]
    df = pd.DataFrame(
        [
            {"Metric": "Avg", "Latency (ms)": avg_ms},
            {"Metric": "P50", "Latency (ms)": p50_ms},
            {"Metric": "P95", "Latency (ms)": p95_ms},
            {"Metric": "Max", "Latency (ms)": max_ms},
        ]
    )
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("Metric:N", sort=order, title=None),
            y=alt.Y("Latency (ms):Q"),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(
                    domain=order,
                    range=["#06B6D4", "#3B82F6", "#8B5CF6", "#F97316"],
                ),
                legend=None,
            ),
            tooltip=["Metric", "Latency (ms)"],
        )
        .properties(height=250)
    )
    return _style_dark_chart(chart)


def get_system_diagnostics(storage_path: str) -> Dict[str, str]:
    """Collect runtime diagnostic metadata for the collapsible sidebar section."""
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "sqlite_path": storage_path,
    }
