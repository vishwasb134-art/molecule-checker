import io
import re
from urllib.parse import quote
import requests
import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import matplotlib.pyplot as plt
import py3Dmol

from rdkit import Chem
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, rdMolDescriptors, rdMolTransforms


# Set up a full-width page layout so every chart, 3D canvas, and table has room to breathe
st.set_page_config(page_title="Molecule Checker 3D", layout="wide")

# Broad, vibrant 3D studio styling (spacious bands, prism accents, zero cramped boxes)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    /* Luminous multi-hue canvas */
    .stApp, [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(circle at 8% 8%, rgba(56, 189, 248, 0.22) 0%, transparent 38%),
            radial-gradient(circle at 92% 10%, rgba(168, 85, 247, 0.20) 0%, transparent 38%),
            radial-gradient(circle at 82% 88%, rgba(244, 114, 182, 0.16) 0%, transparent 40%),
            radial-gradient(circle at 15% 88%, rgba(20, 184, 166, 0.18) 0%, transparent 40%),
            linear-gradient(135deg, #f0f7ff 0%, #f5f3ff 52%, #ecfdf5 100%);
        color: #0f172a;
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    [data-testid="stHeader"] {
        background: rgba(240, 247, 255, 0.80);
        backdrop-filter: blur(10px);
        border-bottom: 1px solid rgba(148, 163, 184, 0.25);
    }

    /* Broad, generous viewport container */
    .block-container {
        max-width: 1640px;
        padding: 2.2rem 2.2rem 3.5rem 2.2rem;
    }

    /* High-contrast readable typography (never clip headings) */
    h1, h2, h3, p, label, .stMarkdown, [data-testid="stWidgetLabel"] p, [data-testid="stHeading"] {
        color: #0f172a !important;
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
    }
    h2, h3 {
        color: #1e293b !important;
        font-weight: 800 !important;
        letter-spacing: -0.02em;
        margin-top: 1.1rem !important;
        margin-bottom: 0.6rem !important;
        line-height: 1.25 !important;
    }

    /* Bold 3D Hero Header */
    .hero-banner {
        background: linear-gradient(120deg, #0369a1 0%, #4f46e5 44%, #c026d3 78%, #f59e0b 100%);
        border-radius: 22px;
        padding: 1.6rem 2.2rem;
        margin-bottom: 1.4rem;
        box-shadow:
            0 24px 48px -16px rgba(79, 70, 229, 0.45),
            0 10px 24px -10px rgba(14, 165, 233, 0.32);
        position: relative;
        overflow: hidden;
    }
    .hero-banner::before {
        content: "";
        position: absolute;
        inset: 0;
        background: radial-gradient(circle at 85% 25%, rgba(255, 255, 255, 0.24) 0%, transparent 45%);
        pointer-events: none;
    }
    .hero-title {
        color: #ffffff !important;
        font-size: 2.25rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        margin: 0;
        line-height: 1.15;
    }
    .hero-sub {
        color: rgba(255, 255, 255, 0.93) !important;
        font-size: 1rem;
        margin: 0.45rem 0 0 0;
        font-weight: 500;
    }

    /* Vibrant segmented navigation tabs */
    [data-baseweb="tab-list"] {
        background: rgba(255, 255, 255, 0.88);
        backdrop-filter: blur(10px);
        padding: 6px;
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.28);
        gap: 8px;
        width: fit-content;
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.06);
        margin-bottom: 1.1rem;
    }
    [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 10px 26px;
        color: #475569 !important;
        font-weight: 700;
        font-size: 0.96rem;
        transition: all 0.2s ease;
    }
    [data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(90deg, #0284c7 0%, #6366f1 55%, #ec4899 100%) !important;
        color: #ffffff !important;
        box-shadow: 0 8px 18px rgba(99, 102, 241, 0.35);
    }
    [data-baseweb="tab"][aria-selected="true"] p {
        color: #ffffff !important;
    }
    [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Clean floating studio cards (only used for major bands, never nested tightly) */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.88) !important;
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.95) !important;
        border-radius: 18px !important;
        padding: 0.35rem 0.45rem !important;
        box-shadow:
            0 14px 32px -12px rgba(79, 70, 229, 0.14),
            0 4px 12px -4px rgba(14, 165, 233, 0.10) !important;
    }

    /* Crisp spacious input fields */
    input, [data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border-radius: 10px !important;
    }
    [data-baseweb="select"] > div {
        min-height: 42px !important;
        height: auto !important;
    }
    [data-baseweb="select"] span, [data-baseweb="select"] div {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
        line-height: 1.3 !important;
    }
    [data-baseweb="input"], [data-baseweb="select"] > div {
        border: 1.5px solid #a5b4fc !important;
        box-shadow: 0 2px 6px rgba(99, 102, 241, 0.08);
    }
    input {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.94rem !important;
    }
    [data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"] {
        background: linear-gradient(135deg, #e0f2fe, #ede9fe) !important;
        color: #4338ca !important;
    }

    /* Broad colourful 3D metric cards (prevent Streamlit ellipsis clipping) */
    [data-testid="stMetric"] {
        background: linear-gradient(160deg, #ffffff 0%, #f0f9ff 100%);
        border: 1px solid #bae6fd;
        border-radius: 16px;
        padding: 14px 16px;
        box-shadow:
            0 12px 26px -12px rgba(14, 165, 233, 0.25),
            0 2px 6px rgba(15, 23, 42, 0.04);
        transition: transform 0.18s ease, box-shadow 0.18s ease;
        overflow: visible !important;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 16px 32px -12px rgba(99, 102, 241, 0.30);
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] > div,
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] > div {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
        word-break: normal !important;
        overflow-wrap: break-word !important;
        line-height: 1.25 !important;
    }
    [data-testid="stMetricLabel"] p {
        color: #4338ca !important;
        font-size: 0.88rem !important;
        font-weight: 700 !important;
    }
    [data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-variant-numeric: tabular-nums;
        font-weight: 800 !important;
        font-size: clamp(1.05rem, 1.35vw, 1.42rem) !important;
    }

    /* Vibrant gradient download & search submit buttons (full width, single line) */
    .stDownloadButton button, [data-testid="stFormSubmitButton"] button {
        width: 100%;
        background: linear-gradient(90deg, #0284c7 0%, #6366f1 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        padding: 0.68rem 1.1rem !important;
        white-space: nowrap !important;
        box-shadow: 0 8px 18px -6px rgba(79, 70, 229, 0.45);
        transition: all 0.18s ease;
    }
    .stDownloadButton button p, [data-testid="stFormSubmitButton"] button p {
        color: #ffffff !important;
    }
    .stDownloadButton button:hover, [data-testid="stFormSubmitButton"] button:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 24px -6px rgba(79, 70, 229, 0.55);
    }

    /* 3D WebGL stage glow frame */
    [data-testid="stIFrame"] iframe, iframe {
        border-radius: 18px !important;
        border: 2px solid rgba(56, 189, 248, 0.60) !important;
        box-shadow:
            0 24px 50px -14px rgba(14, 165, 233, 0.38),
            0 12px 28px -10px rgba(99, 102, 241, 0.30) !important;
        max-width: 100% !important;
    }

    /* Broad readable geometry & calibration tables (never clip headers) */
    [data-testid="stTable"] {
        width: 100% !important;
        overflow-x: auto !important;
    }
    [data-testid="stTable"] table {
        width: 100% !important;
        table-layout: auto !important;
        background-color: #ffffff !important;
        color: #0f172a !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-variant-numeric: tabular-nums;
        font-size: 0.88rem !important;
        border-radius: 12px;
        overflow: hidden;
    }
    [data-testid="stTable"] thead th {
        background: linear-gradient(90deg, #e0f2fe 0%, #ede9fe 100%) !important;
        color: #1e3a8a !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-weight: 800 !important;
        font-size: 0.84rem !important;
        line-height: 1.25 !important;
        white-space: normal !important;
        padding: 9px 10px !important;
        border-bottom: 1.5px solid #bfdbfe !important;
    }
    [data-testid="stTable"] tbody tr:nth-child(even) {
        background-color: #f8fafc !important;
    }
    [data-testid="stTable"] tbody td {
        color: #0f172a !important;
        white-space: nowrap !important;
        padding: 7px 10px !important;
    }

    /* Ensure selectbox dropdown popovers stay bright and readable in dark mode */
    [data-baseweb="popover"] > div, ul[role="listbox"], ul[role="listbox"] li {
        background-color: #ffffff !important;
        color: #0f172a !important;
    }
    ul[role="listbox"] li:hover {
        background-color: #e0f2fe !important;
        color: #0369a1 !important;
    }

    /* Quick status summary card in the top bar (vivid solid gradients + crisp white text) */
    .status-pill-card {
        border-radius: 14px;
        padding: 0.9rem 1.25rem;
        font-weight: 700;
        display: flex;
        flex-direction: column;
        gap: 0.25rem;
        box-shadow: 0 10px 24px -8px rgba(15, 23, 42, 0.22);
    }
    .status-pill-card span {
        color: #ffffff !important;
    }
    .status-drug-like {
        background: linear-gradient(135deg, #059669 0%, #10b981 100%);
        border: 1.5px solid #34d399;
    }
    .status-borderline {
        background: linear-gradient(135deg, #0284c7 0%, #0ea5e9 100%);
        border: 1.5px solid #38bdf8;
    }
    .status-not-drug-like {
        background: linear-gradient(135deg, #d97706 0%, #f59e0b 100%);
        border: 1.5px solid #fbbf24;
    }
    .status-formula {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.88rem;
        opacity: 0.95;
    }
    .status-verdict {
        font-size: 1.15rem;
        font-weight: 800;
    }

    /* Formula & compound identity reference strips */
    .mol-strip {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.55rem;
        background: rgba(255, 255, 255, 0.90);
        border: 1px solid #bae6fd;
        border-radius: 14px;
        padding: 0.75rem 1.15rem;
        margin-bottom: 1.1rem;
        font-size: 0.92rem;
        font-weight: 600;
        color: #1e293b;
        box-shadow: 0 6px 18px -8px rgba(14, 165, 233, 0.18);
    }
    .mol-strip code {
        background: #e0f2fe;
        color: #0369a1;
        padding: 0.15rem 0.45rem;
        border-radius: 6px;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 700;
    }
    .mol-meta-strip {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.85rem;
        background: linear-gradient(90deg, rgba(224, 242, 254, 0.85), rgba(237, 233, 254, 0.85));
        border: 1px solid #c7d2fe;
        border-radius: 12px;
        padding: 0.6rem 1rem;
        margin-top: 0.45rem;
        margin-bottom: 0.35rem;
        font-size: 0.89rem;
        color: #1e293b;
    }

    /* Lipinski individual rule pass/fail badges */
    .rule-badge {
        display: inline-block;
        width: 100%;
        padding: 0.45rem 0.75rem;
        border-radius: 10px;
        font-size: 0.88rem;
        font-weight: 700;
        margin-top: 0.25rem;
    }
    .rule-pass {
        background-color: #dcfce7;
        border: 1px solid #4ade80;
        color: #14532d !important;
    }
    .rule-fail {
        background-color: #fee2e2;
        border: 1px solid #f87171;
        color: #7f1d1d !important;
    }

    /* Make Streamlit success/warning/error alerts bright, colourful, and 100% visible */
    [data-testid="stAlertContainer"] {
        border-radius: 14px !important;
        padding: 0.95rem 1.25rem !important;
        box-shadow: 0 8px 20px -8px rgba(15, 23, 42, 0.14);
    }
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {
        background: linear-gradient(135deg, #dcfce7 0%, #bbf7d0 100%) !important;
        border: 2px solid #22c55e !important;
    }
    [data-testid="stAlertContentSuccess"],
    [data-testid="stAlertContentSuccess"] p {
        color: #14532d !important;
        font-weight: 800 !important;
        font-size: 1.06rem !important;
    }
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%) !important;
        border: 2px solid #f59e0b !important;
    }
    [data-testid="stAlertContentWarning"],
    [data-testid="stAlertContentWarning"] p {
        color: #78350f !important;
        font-weight: 800 !important;
        font-size: 1.06rem !important;
    }
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
        background: linear-gradient(135deg, #e0f2fe 0%, #ede9fe 100%) !important;
        border: 2px solid #38bdf8 !important;
    }
    [data-testid="stAlertContentInfo"],
    [data-testid="stAlertContentInfo"] p {
        color: #1e3a8a !important;
        font-weight: 600 !important;
    }
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
        background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%) !important;
        border: 2px solid #ef4444 !important;
    }
    [data-testid="stAlertContentError"],
    [data-testid="stAlertContentError"] p {
        color: #7f1d1d !important;
        font-weight: 700 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PUBCHEM_PROPS = "SMILES,ConnectivitySMILES,MolecularFormula,Title,IUPACName"
OFFLINE_FALLBACK_MOLECULES = [
    {"cid": 2244, "title": "Aspirin", "iupac": "2-acetyloxybenzoic acid", "formula": "C9H8O4", "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O"},
    {"cid": 702, "title": "Ethanol", "iupac": "ethanol", "formula": "C2H6O", "smiles": "CCO"},
    {"cid": 2519, "title": "Caffeine", "iupac": "1,3,7-trimethylpurine-2,6-dione", "formula": "C8H10N4O2", "smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"},
    {"cid": 3672, "title": "Ibuprofen", "iupac": "2-[4-(2-methylpropyl)phenyl]propanoic acid", "formula": "C13H18O2", "smiles": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"},
    {"cid": 1983, "title": "Paracetamol (Acetaminophen)", "iupac": "N-(4-hydroxyphenyl)acetamide", "formula": "C8H9NO2", "smiles": "CC(=O)NC1=CC=C(C=C1)O"},
    {"cid": 241, "title": "Benzene", "iupac": "benzene", "formula": "C6H6", "smiles": "C1=CC=CC=C1"},
    {"cid": 681, "title": "Dopamine", "iupac": "4-(2-aminoethyl)benzene-1,2-diol", "formula": "C8H11NO2", "smiles": "C1=CC(=C(C=C1CCN)O)O"},
    {"cid": 2157, "title": "Amiodarone", "iupac": "(2-butyl-1-benzofuran-3-yl)-[4-[2-(diethylamino)ethoxy]-3,5-diiodophenyl]methanone", "formula": "C25H29I2NO3", "smiles": "CCCCC1=C(C2=CC=CC=C2O1)C(=O)C3=CC(=C(C(=C3)I)OCCN(CC)CC)I"},
    {"cid": 5793, "title": "D-Glucose", "iupac": "(3R,4S,5S,6R)-6-(hydroxymethyl)oxane-2,3,4,5-tetrol", "formula": "C6H12O6", "smiles": "C([C@@H]1[C@H]([C@@H]([C@H](C(O1)O)O)O)O)O"},
]


def _extract_pubchem_records(props_json):
    """Normalize PubChem PropertyTable entries into clean dicts with valid RDKit SMILES."""
    records = []
    seen_keys = set()
    for item in props_json.get("PropertyTable", {}).get("Properties", []):
        smi = item.get("SMILES") or item.get("ConnectivitySMILES") or ""
        if not smi or Chem.MolFromSmiles(smi) is None:
            continue
        cid = item.get("CID")
        dedup_key = cid if cid is not None else smi
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        title = item.get("Title") or item.get("IUPACName") or smi
        records.append({
            "cid": cid,
            "title": str(title),
            "iupac": item.get("IUPACName") or "",
            "formula": item.get("MolecularFormula") or "",
            "smiles": smi,
        })
    return records


@st.cache_data(ttl=3600, show_spinner=False)
def search_pubchem_molecules(query: str):
    """Search PubChem (by CID, name, autocomplete, formula, or SMILES) with offline fallback."""
    q = query.strip()
    if not q:
        return [], "Please enter a molecule name, formula, PubChem CID, or SMILES."

    results = []
    seen_smiles = set()
    network_error = False

    def add_records(recs):
        for rec in recs:
            smi = rec["smiles"]
            if smi not in seen_smiles:
                seen_smiles.add(smi)
                results.append(rec)

    is_formula_like = bool(re.fullmatch(r"(?:[A-Z][a-z]?\d*)+", q)) and any(ch.isdigit() for ch in q)
    looks_like_smiles = (
        not q.isdigit()
        and not is_formula_like
        and (
            any(ch in q for ch in "=#()[]@/\\")
            or bool(re.fullmatch(r"[BCNOFPSI]+", q))
            or bool(re.fullmatch(r"[cnopsbCNOPSB1-9]+", q) and any(ch.isdigit() for ch in q))
        )
    )

    def try_smiles_lookup():
        nonlocal network_error
        mol_local = Chem.MolFromSmiles(q)
        if mol_local is None:
            return
        enriched = []
        if not network_error:
            try:
                s_resp = requests.post(
                    f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/property/{PUBCHEM_PROPS}/JSON",
                    data={"smiles": q},
                    timeout=8,
                )
                if s_resp.status_code == 200:
                    enriched = _extract_pubchem_records(s_resp.json())[:3]
            except requests.RequestException:
                pass
        if enriched:
            add_records(enriched)
        else:
            add_records([{
                "cid": None,
                "title": f"Custom Molecule ({q})",
                "iupac": "",
                "formula": rdMolDescriptors.CalcMolFormula(mol_local),
                "smiles": Chem.MolToSmiles(mol_local),
            }])

    # 1. PubChem CID search when query is numeric
    if q.isdigit():
        try:
            resp = requests.get(
                f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{q}/property/{PUBCHEM_PROPS}/JSON",
                timeout=8,
            )
            if resp.status_code == 200:
                add_records(_extract_pubchem_records(resp.json()))
        except requests.RequestException:
            network_error = True

    # 1b. Prioritize direct SMILES when query clearly uses SMILES syntax (e.g. CCO, c1ccccc1, CC(=O)O)
    if looks_like_smiles:
        try_smiles_lookup()

    # 2. Exact name lookup + PubChem Autocomplete for partial/broad searches
    if not q.isdigit() and not (looks_like_smiles and results):
        try:
            resp = requests.get(
                f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{quote(q)}/property/{PUBCHEM_PROPS}/JSON",
                timeout=8,
            )
            if resp.status_code == 200:
                add_records(_extract_pubchem_records(resp.json())[:8])
        except requests.RequestException:
            network_error = True

        # Fetch autocomplete suggestions to support partial names (e.g. "paracet", "vitam")
        if len(results) < 5 and not network_error:
            try:
                ac_resp = requests.get(
                    f"https://pubchem.ncbi.nlm.nih.gov/rest/autocomplete/compound/{quote(q)}/json?limit=6",
                    timeout=6,
                )
                if ac_resp.status_code == 200:
                    terms = ac_resp.json().get("dictionary_terms", {}).get("compound", [])
                    for term in terms[:5]:
                        if term.lower() == q.lower() and results:
                            continue
                        try:
                            t_resp = requests.get(
                                f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{quote(term)}/property/{PUBCHEM_PROPS}/JSON",
                                timeout=6,
                            )
                            if t_resp.status_code == 200:
                                add_records(_extract_pubchem_records(t_resp.json())[:2])
                        except requests.RequestException:
                            break
            except requests.RequestException:
                pass

    # 3. Chemical formula search (e.g. C9H8O4, C6H12O6, H2O)
    if not results and is_formula_like and not network_error:
        try:
            f_resp = requests.get(
                f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/fastformula/{quote(q)}/property/{PUBCHEM_PROPS}/JSON?MaxRecords=8",
                timeout=10,
            )
            if f_resp.status_code == 200:
                add_records(_extract_pubchem_records(f_resp.json())[:8])
        except requests.RequestException:
            network_error = True

    # 4. Fallback SMILES check if nothing matched by name or formula
    if not results and not q.isdigit() and not looks_like_smiles:
        try_smiles_lookup()

    # 5. Offline fallback if PubChem could not be reached
    if not results and network_error:
        q_low = q.lower()
        for item in OFFLINE_FALLBACK_MOLECULES:
            if (
                q_low in item["title"].lower()
                or q_low == item["formula"].lower()
                or str(item["cid"]) == q
            ):
                add_records([item])
        if results:
            return results, "PubChem is currently unreachable; showing offline cached match."
        return [], "Could not reach PubChem right now. You can still enter any SMILES string directly on the right."

    if not results:
        return [], f"No molecules found matching '{q}'. Try a compound name (e.g. Aspirin), formula (e.g. C9H8O4), PubChem CID, or SMILES."

    return results, None


if "smiles_input" not in st.session_state:
    st.session_state["smiles_input"] = OFFLINE_FALLBACK_MOLECULES[0]["smiles"]
if "search_results" not in st.session_state:
    st.session_state["search_results"] = [OFFLINE_FALLBACK_MOLECULES[0]]
if "selected_mol_meta" not in st.session_state:
    st.session_state["selected_mol_meta"] = OFFLINE_FALLBACK_MOLECULES[0]
if "search_notice" not in st.session_state:
    st.session_state["search_notice"] = None


def apply_search_selection():
    """Update SMILES input and metadata when the user picks from matching search results."""
    idx = st.session_state.get("search_match_idx", 0)
    matches = st.session_state.get("search_results", [])
    if 0 <= idx < len(matches):
        chosen = matches[idx]
        st.session_state["smiles_input"] = chosen["smiles"]
        st.session_state["selected_mol_meta"] = chosen


# Render the colourful 3D studio banner
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">Molecule Checker 3D Studio</div>
        <p class="hero-sub">Universal PubChem molecule search, 3D force-field optimization, 5-rule Lipinski screening, and Beer-Lambert analysis</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Create the two tabs requested for the app
tab1, tab2 = st.tabs(["Molecule Analysis", "Beer-Lambert (Module 3)"])


# ==============================================================================
# TAB 1: MOLECULE ANALYSIS
# ==============================================================================
with tab1:
    # Universal molecule search bar (replaces fixed sample presets)
    with st.form("molecule_search_form", border=False):
        s_input_col, s_btn_col = st.columns([4.2, 1.0], gap="medium")
        with s_input_col:
            search_query = st.text_input(
                "Search any molecule (name, IUPAC name, chemical formula, PubChem CID, or SMILES):",
                placeholder="Search any molecule — e.g. Aspirin, Paracetamol, Glucose, Paclitaxel, Remdesivir, C8H9NO2, 2244...",
                key="mol_search_query",
            )
        with s_btn_col:
            st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
            search_submitted = st.form_submit_button("Search Molecule")

    if search_submitted:
        with st.spinner("Searching PubChem molecular database..."):
            found, notice = search_pubchem_molecules(search_query)
        st.session_state["search_notice"] = notice
        if found:
            st.session_state["search_results"] = found
            st.session_state["selected_mol_meta"] = found[0]
            st.session_state["smiles_input"] = found[0]["smiles"]
            st.session_state["search_match_idx"] = 0

    if st.session_state.get("search_notice"):
        st.warning(st.session_state["search_notice"])

    # Matching compounds selector + direct editable SMILES + live Drug-Likeness status card
    matches = st.session_state.get("search_results", [])
    bar_matches, bar_smiles, bar_status = st.columns([1.4, 1.8, 1.3], gap="large")

    with bar_matches:
        if len(matches) > 1:
            st.selectbox(
                f"Matching molecules ({len(matches)} found):",
                options=list(range(len(matches))),
                format_func=lambda i: (
                    f"{matches[i]['title']} ({matches[i]['formula']})"
                    if matches[i].get("formula")
                    else matches[i]["title"]
                ),
                key="search_match_idx",
                on_change=apply_search_selection,
            )
        else:
            active_meta = st.session_state.get("selected_mol_meta") or {}
            st.text_input(
                "Active molecule:",
                value=active_meta.get("title", "Custom SMILES"),
                disabled=True,
            )

    with bar_smiles:
        smiles_input = st.text_input(
            "SMILES string (auto-filled from search, or edit/enter any SMILES):",
            key="smiles_input",
        )

    # Check if the SMILES input is empty or invalid
    smiles_clean = smiles_input.strip()
    mol = Chem.MolFromSmiles(smiles_clean) if smiles_clean else None

    if mol is None:
        with bar_status:
            st.error("Invalid SMILES")
        st.error("Invalid SMILES string. Please search for a molecule above or enter a valid SMILES (for example: CCO, c1ccccc1, CC(=O)O).")
    else:
        # Compute all 5 Lipinski drug-likeness criteria + Veber oral bioavailability descriptors
        mw = Descriptors.MolWt(mol)
        logp = Crippen.MolLogP(mol)
        logp_display = 0.0 if abs(logp) < 0.005 else logp
        hbd = rdMolDescriptors.CalcNumLipinskiHBD(mol)
        hba = rdMolDescriptors.CalcNumLipinskiHBA(mol)
        mol_mr = Crippen.MolMR(mol)
        rot_bonds = Lipinski.NumRotatableBonds(mol)
        tpsa = rdMolDescriptors.CalcTPSA(mol)

        mw_pass = mw <= 500
        logp_pass = logp <= 5
        hbd_pass = hbd <= 5
        hba_pass = hba <= 10
        mr_pass = 40 <= mol_mr <= 130

        rules_passed = sum([mw_pass, logp_pass, hbd_pass, hba_pass, mr_pass])
        violations = 5 - rules_passed
        is_strict_drug_like = rules_passed == 5
        is_lipinski_drug_like = violations <= 1

        formula = rdMolDescriptors.CalcMolFormula(mol)
        canonical_smiles = Chem.MolToSmiles(mol)

        # Show compound metadata strip if search metadata matches the active SMILES
        active_meta = st.session_state.get("selected_mol_meta") or {}
        meta_smiles = active_meta.get("smiles", "")
        meta_mol = Chem.MolFromSmiles(meta_smiles) if meta_smiles else None
        meta_matches_current = meta_mol is not None and Chem.MolToSmiles(meta_mol) == canonical_smiles
        if meta_matches_current:
            cid_val = active_meta.get("cid")
            cid_html = (
                f'<span><strong>PubChem CID:</strong> <a href="https://pubchem.ncbi.nlm.nih.gov/compound/{cid_val}" target="_blank">{cid_val}</a></span>'
                if cid_val
                else ""
            )
            iupac_val = active_meta.get("iupac")
            iupac_html = f"<span><strong>IUPAC:</strong> {iupac_val}</span>" if iupac_val else ""
            st.markdown(
                f"""
                <div class="mol-meta-strip">
                    <span><strong>Compound:</strong> {active_meta.get('title', formula)}</span>
                    {iupac_html}
                    {cid_html}
                    <span><strong>Formula:</strong> <code>{formula}</code></span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Show instant drug-likeness status card in the top bar
        with bar_status:
            if is_strict_drug_like:
                verdict_class = "status-drug-like"
                verdict_text = "✅ Drug-like"
            elif is_lipinski_drug_like:
                verdict_class = "status-borderline"
                verdict_text = "✅ Drug-like (1 violation)"
            else:
                verdict_class = "status-not-drug-like"
                verdict_text = "⚠️ Not drug-like"
            st.markdown(
                f"""
                <div class="status-pill-card {verdict_class}">
                    <span class="status-formula">Formula: {formula} · Lipinski {rules_passed}/5</span>
                    <span class="status-verdict">{verdict_text}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # 2. Add hydrogens, generate a 3D structure, and optimize step-by-step
        mol_3d = Chem.AddHs(mol)

        # EmbedMolecule generates 3D coordinates using ETKDGv3 (fixed seed keeps geometry consistent across reruns)
        etkdg_params = AllChem.ETKDGv3()
        etkdg_params.randomSeed = 42
        embed_status = AllChem.EmbedMolecule(mol_3d, etkdg_params)
        if embed_status != 0:
            # Fallback to random coordinates if standard embedding fails
            embed_status = AllChem.EmbedMolecule(mol_3d, useRandomCoords=True, randomSeed=42)

        if embed_status != 0:
            st.error("Could not generate a 3D structure for this molecule.")
        else:
            # Set up MMFF94 force field, with automatic UFF fallback for inorganic/unusual atoms
            ff_name = "MMFF94"
            mmff_props = AllChem.MMFFGetMoleculeProperties(mol_3d)
            if mmff_props is not None:
                force_field = AllChem.MMFFGetMoleculeForceField(mol_3d, mmff_props)
            else:
                ff_name = "UFF"
                force_field = AllChem.UFFGetMoleculeForceField(mol_3d)

            energies = []
            if force_field is not None:
                energies.append(force_field.CalcEnergy())
                max_steps = 80
                for step_idx in range(max_steps):
                    force_field.Minimize(maxIts=1)
                    new_energy = force_field.CalcEnergy()
                    energies.append(new_energy)
                    if step_idx >= 15 and abs(energies[-2] - new_energy) < 1e-4:
                        break

            conformer = mol_3d.GetConformer()

            # Helper function to create readable atom labels like C0, O1, H2
            def get_atom_label(atom_index):
                atom = mol_3d.GetAtomWithIdx(atom_index)
                return f"{atom.GetSymbol()}{atom_index}"

            export_stem = re.sub(
                r"[^A-Za-z0-9_-]+",
                "_",
                (active_meta.get("title") if meta_matches_current else formula) or "molecule",
            ).strip("_").lower() or "molecule"

            # Broad 3D Studio Workspace: Left controls & export + Right huge 3D stage
            st.markdown("---")
            ctrl_col, stage_col = st.columns([1.0, 2.7], gap="large")

            with ctrl_col:
                with st.container(border=True):
                    st.subheader("3D Studio Controls")
                    render_style = st.selectbox(
                        "3D representation:",
                        options=["Ball & Stick", "Spacefill (CPK)", "Stick", "Wireframe"],
                        index=0,
                    )
                    color_theme = st.selectbox(
                        "3D color palette:",
                        options=["Neon Prism", "Spectrum Rainbow", "Classic Jmol", "Emerald & Gold"],
                        index=0,
                    )
                    backdrop_choice = st.selectbox(
                        "Studio backdrop:",
                        options=["Deep Space Indigo", "Cosmic Violet", "Oceanic Teal", "Crisp Lab White"],
                        index=0,
                    )
                    show_vdw = st.checkbox("Show Van der Waals Surface", value=False)
                    auto_spin = st.checkbox("Auto-Spin 3D Model", value=True)
                    show_labels = st.checkbox("Show Atom Labels (C0, O1...)", value=False)

                    st.markdown("---")
                    st.subheader("Export 3D Geometry")
                    pdb_data = Chem.MolToPDBBlock(mol_3d)
                    sdf_buffer = io.StringIO()
                    sdf_writer = Chem.SDWriter(sdf_buffer)
                    sdf_writer.write(mol_3d)
                    sdf_writer.close()
                    sdf_data = sdf_buffer.getvalue()

                    st.download_button(
                        label="Download PDB (.pdb)",
                        data=pdb_data,
                        file_name=f"{export_stem}.pdb",
                        mime="chemical/x-pdb",
                        key="download_pdb",
                        on_click="ignore",
                    )
                    st.download_button(
                        label="Download SDF (.sdf)",
                        data=sdf_data,
                        file_name=f"{export_stem}.sdf",
                        mime="chemical/x-mdl-sdfile",
                        key="download_sdf",
                        on_click="ignore",
                    )

            # Map backdrop choice to rich studio background & label contrast colors
            backdrop_colors = {
                "Deep Space Indigo": ("#090e21", "#f8fafc", "#1e293b"),
                "Cosmic Violet": ("#160b2e", "#fdf4ff", "#3b0764"),
                "Oceanic Teal": ("#052029", "#ecfeff", "#115e59"),
                "Crisp Lab White": ("#ffffff", "#0f172a", "#e2e8f0"),
            }
            bg_hex, label_fg, label_bg = backdrop_colors[backdrop_choice]

            # 3. Interactive 3D structure using py3Dmol
            with stage_col:
                mol_block = Chem.MolToMolBlock(mol_3d)
                viewer = py3Dmol.view(width="100%", height=600)
                viewer.setBackgroundColor(bg_hex)
                viewer.addModel(mol_block, "mol")

                # Apply base 3D style and vivid color palette
                if color_theme == "Spectrum Rainbow":
                    base_color_opt = {"color": "spectrum"}
                elif color_theme == "Classic Jmol":
                    base_color_opt = {"colorscheme": "Jmol"}
                elif color_theme == "Emerald & Gold":
                    base_color_opt = {"colorscheme": "greenCarbon"}
                else:
                    base_color_opt = {"colorscheme": "cyanCarbon"}

                if render_style == "Ball & Stick":
                    viewer.setStyle({
                        "stick": {"radius": 0.15, **base_color_opt},
                        "sphere": {"scale": 0.30, **base_color_opt},
                    })
                elif render_style == "Spacefill (CPK)":
                    viewer.setStyle({
                        "sphere": {"scale": 0.88, **base_color_opt},
                    })
                elif render_style == "Stick":
                    viewer.setStyle({
                        "stick": {"radius": 0.20, **base_color_opt},
                    })
                else:
                    viewer.setStyle({
                        "line": {"linewidth": 2.8, **base_color_opt},
                    })

                # Apply custom Neon Prism per-element highlights for dramatic 3D color
                if color_theme == "Neon Prism" and render_style != "Wireframe":
                    neon_palette = {
                        "C": ("#38bdf8", 0.15, 0.30),
                        "O": ("#fb7185", 0.15, 0.33),
                        "N": ("#a78bfa", 0.15, 0.32),
                        "H": ("#f8fafc", 0.11, 0.21),
                        "S": ("#facc15", 0.16, 0.36),
                        "P": ("#fb923c", 0.16, 0.36),
                        "F": ("#34d399", 0.14, 0.28),
                        "Cl": ("#4ade80", 0.15, 0.35),
                        "Br": ("#f472b6", 0.16, 0.38),
                        "I": ("#c084fc", 0.16, 0.40),
                    }
                    for elem, (hex_col, stick_r, sphere_s) in neon_palette.items():
                        if render_style == "Ball & Stick":
                            viewer.setStyle(
                                {"elem": elem},
                                {
                                    "stick": {"radius": stick_r, "color": hex_col},
                                    "sphere": {"scale": sphere_s, "color": hex_col},
                                },
                            )
                        elif render_style == "Spacefill (CPK)":
                            viewer.setStyle(
                                {"elem": elem},
                                {"sphere": {"scale": 0.88, "color": hex_col}},
                            )
                        elif render_style == "Stick":
                            viewer.setStyle(
                                {"elem": elem},
                                {"stick": {"radius": 0.20, "color": hex_col}},
                            )

                # Optional translucent Van der Waals surface
                if show_vdw:
                    vdw_style = (
                        {"opacity": 0.56, "colorscheme": "Jmol"}
                        if color_theme == "Neon Prism"
                        else {"opacity": 0.56, **base_color_opt}
                    )
                    viewer.addSurface(py3Dmol.VDW, vdw_style)

                # Optional 3D atom index labels matching the geometry tables
                if show_labels:
                    for idx in range(mol_3d.GetNumAtoms()):
                        pos = conformer.GetAtomPosition(idx)
                        viewer.addLabel(
                            get_atom_label(idx),
                            {
                                "position": {"x": float(pos.x), "y": float(pos.y), "z": float(pos.z)},
                                "fontSize": 11,
                                "fontColor": label_fg,
                                "backgroundColor": label_bg,
                                "backgroundOpacity": 0.82,
                                "borderThickness": 0,
                            },
                        )

                # Frame close up at an angled 3D perspective and optionally spin
                viewer.zoomTo()
                viewer.zoom(1.22)
                viewer.rotate(25, "x")
                viewer.rotate(35, "y")
                if auto_spin:
                    viewer.spin(True)

                if hasattr(st, "iframe"):
                    st.iframe(viewer._make_html(), height=600)
                else:
                    components.html(viewer._make_html(), height=600)
                st.caption("3D Viewport Controls: Left-drag to rotate · Scroll to zoom · Right-drag to pan")

            # 6. Drug-Likeness Check — all 5 Lipinski rules checked & verified in wide 3+2 rows
            st.subheader("Drug-Likeness Check (Lipinski's Rule of Five — All 5 Rules)")

            r1_c1, r1_c2, r1_c3 = st.columns(3, gap="medium")
            with r1_c1:
                st.metric("1. Molecular Weight", f"{mw:.2f} g/mol")
                badge_cls = "rule-pass" if mw_pass else "rule-fail"
                badge_txt = "✅ Pass · MW ≤ 500 Da" if mw_pass else "❌ Fail · MW > 500 Da"
                st.markdown(f'<div class="rule-badge {badge_cls}">{badge_txt}</div>', unsafe_allow_html=True)
            with r1_c2:
                st.metric("2. LogP (Lipophilicity)", f"{logp_display:.2f}")
                badge_cls = "rule-pass" if logp_pass else "rule-fail"
                badge_txt = "✅ Pass · LogP ≤ 5" if logp_pass else "❌ Fail · LogP > 5"
                st.markdown(f'<div class="rule-badge {badge_cls}">{badge_txt}</div>', unsafe_allow_html=True)
            with r1_c3:
                st.metric("3. H-Bond Donors (OH + NH)", f"{hbd}")
                badge_cls = "rule-pass" if hbd_pass else "rule-fail"
                badge_txt = "✅ Pass · Donors ≤ 5" if hbd_pass else "❌ Fail · Donors > 5"
                st.markdown(f'<div class="rule-badge {badge_cls}">{badge_txt}</div>', unsafe_allow_html=True)

            r2_c1, r2_c2 = st.columns(2, gap="medium")
            with r2_c1:
                st.metric("4. H-Bond Acceptors (N + O)", f"{hba}")
                badge_cls = "rule-pass" if hba_pass else "rule-fail"
                badge_txt = "✅ Pass · Acceptors ≤ 10" if hba_pass else "❌ Fail · Acceptors > 10"
                st.markdown(f'<div class="rule-badge {badge_cls}">{badge_txt}</div>', unsafe_allow_html=True)
            with r2_c2:
                st.metric("5. Molar Refractivity", f"{mol_mr:.2f}")
                badge_cls = "rule-pass" if mr_pass else "rule-fail"
                badge_txt = "✅ Pass · 40 ≤ MR ≤ 130" if mr_pass else "❌ Fail · MR outside 40–130"
                st.markdown(f'<div class="rule-badge {badge_cls}">{badge_txt}</div>', unsafe_allow_html=True)

            # Clear drug-likeness verdict banner
            if is_strict_drug_like:
                st.success("Drug-like — Passes all 5/5 Lipinski drug-likeness criteria (0 violations)")
            elif is_lipinski_drug_like:
                st.success(
                    f"Drug-like (Lipinski ≤ 1 violation rule) — Passes 4/5 criteria (1 violation). "
                    "Oral drugs typically tolerate at most 1 rule violation."
                )
            else:
                st.warning(
                    f"Not drug-like — Passes {rules_passed}/5 criteria ({violations} violations; >1 violation suggests poor oral bioavailability)"
                )

            # Supplementary Veber oral bioavailability descriptors + full-width verification note
            v1, v2 = st.columns(2, gap="medium")
            with v1:
                rot_pass = rot_bonds <= 10
                st.metric("Rotatable Bonds (Veber)", f"{rot_bonds}")
                st.markdown(
                    f'<div class="rule-badge {"rule-pass" if rot_pass else "rule-fail"}">'
                    f'{"✅ Pass · ≤ 10 rotatable bonds" if rot_pass else "❌ High flexibility · > 10"}</div>',
                    unsafe_allow_html=True,
                )
            with v2:
                tpsa_pass = tpsa <= 140
                st.metric("Topological Polar Surface Area (TPSA)", f"{tpsa:.2f} Å²")
                st.markdown(
                    f'<div class="rule-badge {"rule-pass" if tpsa_pass else "rule-fail"}">'
                    f'{"✅ Pass · TPSA ≤ 140 Å²" if tpsa_pass else "❌ Low permeability · > 140 Å²"}</div>',
                    unsafe_allow_html=True,
                )

            st.info(
                "**Rule Verification:** Lipinski's original 1997 Rule of Five defines 4 core thresholds "
                "(MW ≤ 500 Da, LogP ≤ 5, OH+NH Donors ≤ 5, N+O Acceptors ≤ 10, allowing ≤ 1 violation); "
                "**Molar Refractivity (40–130, Ghose criterion)** is verified as the 5th drug-likeness rule, "
                "alongside **Veber's oral bioavailability** metrics (Rotatable Bonds ≤ 10, TPSA ≤ 140 Å²)."
            )

            # 4. Energy Optimization Plot + Molecular Metrics (broad 2-column band)
            st.subheader(f"{ff_name} Energy Optimization")
            plot_col, stats_col = st.columns([2.2, 1.0], gap="large")

            with plot_col:
                with st.container(border=True):
                    if energies:
                        steps = list(range(len(energies)))
                        fig, ax = plt.subplots(figsize=(8.5, 4.0))
                        fig.patch.set_facecolor("#ffffff")
                        ax.set_facecolor("#f8faff")

                        ax.plot(steps, energies, linewidth=2.6, color="#6366f1", zorder=3)
                        ax.scatter(
                            steps,
                            energies,
                            c=steps,
                            cmap="cool",
                            s=40,
                            edgecolors="#ffffff",
                            linewidth=0.9,
                            zorder=4,
                        )
                        ax.fill_between(steps, energies, min(energies), color="#6366f1", alpha=0.14)
                        ax.fill_between(steps, energies, min(energies), color="#06b6d4", alpha=0.07)

                        ax.set_title(f"{ff_name} Energy vs Optimization Step", color="#1e293b", fontweight="bold", fontsize=13)
                        ax.set_xlabel("Optimization Step", color="#334155")
                        ax.set_ylabel(f"{ff_name} Energy (kcal/mol)", color="#334155")
                        ax.spines["top"].set_visible(False)
                        ax.spines["right"].set_visible(False)
                        ax.grid(True, linestyle="--", alpha=0.45, color="#cbd5e1")
                        st.pyplot(fig)
                        plt.close(fig)
                    else:
                        st.info("Force-field energy optimization is not applicable to this species (e.g. single atom or unsupported element). 3D coordinates are still shown above.")

            with stats_col:
                st.metric("Total Atoms (with H)", f"{mol_3d.GetNumAtoms()}")
                st.metric("Total Bonds", f"{mol_3d.GetNumBonds()}")
                if energies:
                    energy_drop = energies[0] - energies[-1]
                    st.metric(f"Initial {ff_name} Energy", f"{energies[0]:.2f} kcal/mol")
                    st.metric(
                        f"Optimized {ff_name} Energy",
                        f"{energies[-1]:.2f} kcal/mol",
                        delta=f"-{energy_drop:.2f} kcal/mol" if energy_drop >= 0 else f"+{abs(energy_drop):.2f} kcal/mol",
                    )

            # 5. Optimized Geometry Tables (broad 50/50 split across full screen width)
            st.subheader("Optimized 3D Geometry Tables")

            bond_rows = []
            for bond in mol_3d.GetBonds():
                idx1 = bond.GetBeginAtomIdx()
                idx2 = bond.GetEndAtomIdx()
                length = rdMolTransforms.GetBondLength(conformer, idx1, idx2)
                bond_rows.append({
                    "Bond": f"{get_atom_label(idx1)}-{get_atom_label(idx2)}",
                    "Length (Å)": round(length, 4),
                })

            angle_rows = []
            for center_atom in mol_3d.GetAtoms():
                j = center_atom.GetIdx()
                neighbors = [neighbor.GetIdx() for neighbor in center_atom.GetNeighbors()]
                for a_pos in range(len(neighbors)):
                    for b_pos in range(a_pos + 1, len(neighbors)):
                        i = neighbors[a_pos]
                        k = neighbors[b_pos]
                        angle = rdMolTransforms.GetAngleDeg(conformer, i, j, k)
                        angle_rows.append({
                            "Angle": f"{get_atom_label(i)}-{get_atom_label(j)}-{get_atom_label(k)}",
                            "Degrees (°)": round(angle, 2),
                        })

            col_bonds, col_angles = st.columns(2, gap="large")
            with col_bonds:
                with st.container(border=True):
                    st.write(f"**Bond Lengths (Å)** — {len(bond_rows)} bonds")
                    if bond_rows:
                        st.table(bond_rows, hide_index=True, height=340)
                    else:
                        st.info("No covalent bonds present in a single-atom species.")

            with col_angles:
                with st.container(border=True):
                    st.write(f"**Bond Angles (Degrees)** — {len(angle_rows)} angles")
                    if angle_rows:
                        st.table(angle_rows, hide_index=True, height=340)
                    else:
                        st.info("No bond angles present (requires at least 2 bonds on a central atom).")


# ==============================================================================
# TAB 2: BEER-LAMBERT (MODULE 3)
# ==============================================================================
BEER_LAMBERT_PRESETS = {
    "Standard Linear Lab": (
        "0.0, 0.2, 0.4, 0.6, 0.8, 1.0",
        "0.00, 0.15, 0.31, 0.44, 0.60, 0.75",
    ),
    "KMnO4 @ 525 nm (ε ≈ 2400)": (
        "0.0000, 0.0001, 0.0002, 0.0003, 0.0004",
        "0.00, 0.24, 0.48, 0.71, 0.96",
    ),
    "CuSO4 @ 810 nm (ε ≈ 12)": (
        "0.00, 0.02, 0.04, 0.06, 0.08",
        "0.00, 0.24, 0.47, 0.73, 0.96",
    ),
}

SIMULATOR_PRESETS = {
    "Standard Dye (ε = 0.75)": (0.75, "0.0, 0.2, 0.4, 0.6, 0.8, 1.0"),
    "KMnO4 @ 525 nm (ε = 2400)": (2400.0, "0.0000, 0.0001, 0.0002, 0.0003, 0.0004"),
    "CuSO4 @ 810 nm (ε = 12)": (12.0, "0.00, 0.02, 0.04, 0.06, 0.08"),
}

if "bl_conc_text" not in st.session_state:
    st.session_state["bl_conc_text"] = "0.0, 0.2, 0.4, 0.6, 0.8, 1.0"
if "bl_abs_text" not in st.session_state:
    st.session_state["bl_abs_text"] = "0.00, 0.15, 0.31, 0.44, 0.60, 0.75"
if "sim_eps_val" not in st.session_state:
    st.session_state["sim_eps_val"] = 0.75
if "sim_conc_text" not in st.session_state:
    st.session_state["sim_conc_text"] = "0.0, 0.2, 0.4, 0.6, 0.8, 1.0"


def apply_bl_preset():
    """Populate concentrations and absorbances when a sample lab dataset is picked."""
    chosen = st.session_state.get("bl_preset_choice", "Custom Data")
    if chosen in BEER_LAMBERT_PRESETS:
        c_str, a_str = BEER_LAMBERT_PRESETS[chosen]
        st.session_state["bl_conc_text"] = c_str
        st.session_state["bl_abs_text"] = a_str


def apply_sim_preset():
    """Populate molar absorptivity and concentrations in simulator mode."""
    chosen = st.session_state.get("sim_preset_choice", "Custom")
    if chosen in SIMULATOR_PRESETS:
        eps_val, c_str = SIMULATOR_PRESETS[chosen]
        st.session_state["sim_eps_val"] = eps_val
        st.session_state["sim_conc_text"] = c_str


def parse_number_list(text):
    """Parse a comma-separated string of numbers into a numpy float array."""
    parts = [item.strip() for item in text.split(",") if item.strip() != ""]
    if not parts:
        return None
    return np.array([float(x) for x in parts], dtype=float)


def format_eps(val):
    """Format molar absorptivity with clear precision for both small and large values."""
    return f"{val:.4f}" if abs(val) < 10 else f"{val:.2f}"


def format_linear_eq(lhs, slope_val, intercept_val, rhs="c"):
    """Format a clean linear equation without double plus signs."""
    sign = "+" if intercept_val >= 0 else "-"
    return f"{lhs} = {slope_val:.4f} × {rhs} {sign} {abs(intercept_val):.4f}"


with tab2:
    st.header("Beer-Lambert Law Analysis (Module 3)")

    # Quick plain-language formula reference strip for lab explanation
    st.markdown(
        """
        <div class="mol-strip">
            <span>Law: <code>A = ε × l × c</code></span>
            <span>·</span>
            <span><code>A</code> = Absorbance (unitless)</span>
            <span>·</span>
            <span><code>ε</code> = Molar Absorptivity (M⁻¹ cm⁻¹)</span>
            <span>·</span>
            <span><code>l</code> = Path Length (cm)</span>
            <span>·</span>
            <span><code>c</code> = Concentration (M)</span>
            <span>·</span>
            <span><code>%T = 100 × 10⁻ᴬ</code></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    bl_mode = st.radio(
        "Analysis Mode:",
        options=[
            "Calibration Fit (Find ε from Measured Absorbances)",
            "Path Length Simulator (Calculate A & %T from A = ε × l × c)",
        ],
        horizontal=True,
        key="bl_mode_radio",
    )

    bl_input_col, bl_plot_col = st.columns([1.15, 1.85], gap="large")

    if bl_mode.startswith("Calibration Fit"):
        with bl_input_col:
            with st.container(border=True):
                st.subheader("Calibration Inputs")

                st.selectbox(
                    "Sample lab dataset:",
                    options=["Custom Data"] + list(BEER_LAMBERT_PRESETS.keys()),
                    index=1,
                    key="bl_preset_choice",
                    on_change=apply_bl_preset,
                )
                conc_text = st.text_input(
                    "Concentrations (M, comma-separated):",
                    key="bl_conc_text",
                )
                abs_text = st.text_input(
                    "Measured Absorbances (comma-separated):",
                    key="bl_abs_text",
                )
                path_length = st.number_input(
                    "Path length l (cm):",
                    min_value=0.0001,
                    value=1.0,
                    step=0.1,
                    key="bl_cal_path_length",
                    help="Changing l updates Molar Absorptivity (ε = slope / l) and path-normalized values (A / l).",
                )

        error_message = None
        try:
            concentrations = parse_number_list(conc_text)
            absorbances = parse_number_list(abs_text)

            if concentrations is None or absorbances is None:
                error_message = "Please enter comma-separated numbers for both concentrations and absorbances."
            elif len(concentrations) != len(absorbances):
                error_message = (
                    f"Number of concentrations ({len(concentrations)}) must match "
                    f"the number of absorbances ({len(absorbances)})."
                )
            elif len(concentrations) < 2:
                error_message = "Please enter at least 2 data points to fit a straight line."
            elif np.any(concentrations < 0):
                error_message = "Concentrations cannot be negative."
            elif np.all(concentrations == concentrations[0]):
                error_message = "Concentrations cannot all be the same value."
            elif path_length <= 0:
                error_message = "Path length must be greater than 0 cm."
        except ValueError:
            error_message = "Invalid number format. Please enter valid numbers separated by commas."

        with bl_plot_col:
            if error_message:
                st.error(error_message)
            else:
                slope, intercept = np.polyfit(concentrations, absorbances, 1)
                molar_absorptivity = slope / path_length

                predicted_abs = slope * concentrations + intercept
                ss_res = np.sum((absorbances - predicted_abs) ** 2)
                ss_tot = np.sum((absorbances - np.mean(absorbances)) ** 2)
                r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0

                norm_absorbances = absorbances / path_length
                norm_predicted = predicted_abs / path_length
                norm_intercept = intercept / path_length

                m_r1 = st.columns(2, gap="medium")
                with m_r1[0]:
                    st.metric("Molar Absorptivity (ε)", f"{format_eps(molar_absorptivity)} M⁻¹ cm⁻¹")
                with m_r1[1]:
                    st.metric("Linearity (R²)", f"{r_squared:.4f}")
                m_r2 = st.columns(2, gap="medium")
                with m_r2[0]:
                    st.metric("Slope (ε × l)", f"{slope:.4f} M⁻¹")
                with m_r2[1]:
                    st.metric("Max Normalized A / l (1 cm)", f"{float(norm_absorbances.max()):.4f} cm⁻¹")

                if slope <= 0:
                    st.warning("Slope is zero or negative — in Beer-Lambert's Law, absorbance normally increases with concentration.")
                if r_squared < 0.95:
                    st.warning(f"Low linearity (R² = {r_squared:.4f}). Real samples can deviate from Beer-Lambert at high concentrations.")
                if np.any(absorbances < 0):
                    st.warning("Negative absorbance entered — check blank calibration.")
                if np.any(absorbances > 1.5):
                    st.warning("One or more absorbances exceed 1.5 — real spectrophotometers lose linearity at high absorbance.")

                with st.container(border=True):
                    st.write(
                        f"**Measured fit (l = {path_length:.2f} cm):** `{format_linear_eq('A', slope, intercept)}` "
                        f"· **R² = {r_squared:.4f}**"
                    )
                    st.write(
                        f"**Path-normalized (A / l = ε × c + b / l):** "
                        f"`{format_linear_eq('A / l', molar_absorptivity, norm_intercept)}` "
                        f"· **ε = {format_eps(molar_absorptivity)} M⁻¹ cm⁻¹**"
                    )

                    fig_bl, ax_bl = plt.subplots(figsize=(8.2, 4.3))
                    fig_bl.patch.set_facecolor("#ffffff")
                    ax_bl.set_facecolor("#f8faff")

                    ax_bl.scatter(concentrations, absorbances, color="#06b6d4", s=200, alpha=0.22, zorder=2)
                    ax_bl.scatter(
                        concentrations,
                        absorbances,
                        color="#0d9488",
                        edgecolors="#ffffff",
                        linewidth=1.5,
                        s=85,
                        label=f"Measured A (l = {path_length:.2f} cm)",
                        zorder=3,
                    )

                    x_line = np.linspace(float(concentrations.min()), float(concentrations.max()), 120)
                    y_line = slope * x_line + intercept
                    ax_bl.plot(x_line, y_line, color="#ec4899", linewidth=2.6, label="Measured Best-Fit Line")

                    if abs(path_length - 1.0) > 1e-6:
                        y_norm_line = molar_absorptivity * x_line + norm_intercept
                        ax_bl.scatter(
                            concentrations,
                            norm_absorbances,
                            color="#6366f1",
                            edgecolors="#ffffff",
                            linewidth=1.2,
                            s=65,
                            marker="s",
                            label="Normalized A / l (cm⁻¹)",
                            zorder=3,
                        )
                        ax_bl.plot(
                            x_line,
                            y_norm_line,
                            color="#6366f1",
                            linestyle="--",
                            linewidth=2.2,
                            label="Normalized Fit (slope = ε)",
                        )

                    ax_bl.set_title("Beer-Lambert Calibration Curve", color="#1e293b", fontweight="bold", fontsize=13)
                    ax_bl.set_xlabel("Concentration (M)", color="#334155")
                    ax_bl.set_ylabel("Absorbance (A) / Normalized (A / l)", color="#334155")
                    ax_bl.spines["top"].set_visible(False)
                    ax_bl.spines["right"].set_visible(False)
                    ax_bl.legend()
                    ax_bl.grid(True, linestyle="--", alpha=0.45, color="#cbd5e1")
                    st.pyplot(fig_bl)
                    plt.close(fig_bl)

                with st.container(border=True):
                    st.write(f"**Calibration Standards (at Path Length l = {path_length:.2f} cm)**")
                    cal_rows = []
                    for conc_val, abs_val, pred_val, norm_val in zip(
                        concentrations, absorbances, predicted_abs, norm_absorbances
                    ):
                        trans_pct = 100.0 * (10.0 ** (-abs_val))
                        cal_rows.append({
                            "Conc. (M)": round(float(conc_val), 5),
                            "Measured A": round(float(abs_val), 4),
                            "Fitted A": round(float(pred_val), 4),
                            "Norm. A / l (cm⁻¹)": round(float(norm_val), 4),
                            "%T": round(float(trans_pct), 2),
                        })
                    st.table(cal_rows, hide_index=True, height=240)

    else:
        with bl_input_col:
            with st.container(border=True):
                st.subheader("Simulation Inputs")

                st.selectbox(
                    "Chromophore preset:",
                    options=["Custom"] + list(SIMULATOR_PRESETS.keys()),
                    index=1,
                    key="sim_preset_choice",
                    on_change=apply_sim_preset,
                )
                sim_eps = st.number_input(
                    "Molar absorptivity ε (M⁻¹ cm⁻¹):",
                    min_value=0.0001,
                    step=1.0,
                    format="%.4f",
                    key="sim_eps_val",
                )
                sim_path_length = st.number_input(
                    "Path length l (cm):",
                    min_value=0.01,
                    value=1.0,
                    step=0.1,
                    key="sim_path_length",
                    help="Changing path length l directly scales Absorbance (A = ε × l × c) and Transmittance (%T).",
                )
                sim_conc_text = st.text_input(
                    "Concentrations (M, comma-separated):",
                    key="sim_conc_text",
                )

        sim_error = None
        try:
            sim_concentrations = parse_number_list(sim_conc_text)
            if sim_concentrations is None:
                sim_error = "Please enter comma-separated concentration values."
            elif len(sim_concentrations) < 2:
                sim_error = "Please enter at least 2 concentration values."
            elif np.any(sim_concentrations < 0):
                sim_error = "Concentrations cannot be negative."
            elif np.all(sim_concentrations == sim_concentrations[0]):
                sim_error = "Concentrations cannot all be the same value."
        except ValueError:
            sim_error = "Invalid number format. Please enter valid numbers separated by commas."

        with bl_plot_col:
            if sim_error:
                st.error(sim_error)
            else:
                sim_slope = sim_eps * sim_path_length
                sim_abs = sim_slope * sim_concentrations
                sim_ref_abs = sim_eps * 1.0 * sim_concentrations
                sim_trans = 100.0 * (10.0 ** (-sim_abs))

                m_r1 = st.columns(2, gap="medium")
                with m_r1[0]:
                    st.metric("Slope (ε × l)", f"{sim_slope:.4f} M⁻¹")
                with m_r1[1]:
                    st.metric("Path Length (l)", f"{sim_path_length:.2f} cm")
                m_r2 = st.columns(2, gap="medium")
                with m_r2[0]:
                    st.metric("Max Absorbance (A)", f"{float(sim_abs.max()):.4f}")
                with m_r2[1]:
                    st.metric("Min Transmittance (%T)", f"{float(sim_trans.min()):.2f}%")

                if np.any(sim_abs > 1.5):
                    st.warning("Absorbance exceeds 1.5 at this path length/concentration — real instruments lose linearity above ~1.5.")

                with st.container(border=True):
                    st.write(
                        f"**Beer-Lambert equation:** `A = ({format_eps(sim_eps)} × {sim_path_length:.2f}) × c = {sim_slope:.4f} × c`"
                    )

                    fig_sim, ax_sim = plt.subplots(figsize=(8.2, 4.3))
                    fig_sim.patch.set_facecolor("#ffffff")
                    ax_sim.set_facecolor("#f8faff")

                    x_line = np.linspace(float(sim_concentrations.min()), float(sim_concentrations.max()), 120)
                    ax_sim.plot(
                        x_line,
                        sim_slope * x_line,
                        color="#ec4899",
                        linewidth=2.6,
                        label=f"A at l = {sim_path_length:.2f} cm (slope = {sim_slope:.4f})",
                    )
                    ax_sim.scatter(
                        sim_concentrations,
                        sim_abs,
                        color="#0d9488",
                        edgecolors="#ffffff",
                        linewidth=1.5,
                        s=85,
                        zorder=3,
                    )

                    if abs(sim_path_length - 1.0) > 1e-6:
                        ax_sim.plot(
                            x_line,
                            sim_eps * x_line,
                            color="#6366f1",
                            linestyle="--",
                            linewidth=2.0,
                            label=f"Reference at l = 1.00 cm (slope = {sim_eps:.4f})",
                        )

                    ax_sim.set_title("Simulated Beer-Lambert Response (A = ε × l × c)", color="#1e293b", fontweight="bold", fontsize=13)
                    ax_sim.set_xlabel("Concentration (M)", color="#334155")
                    ax_sim.set_ylabel("Absorbance (A)", color="#334155")
                    ax_sim.spines["top"].set_visible(False)
                    ax_sim.spines["right"].set_visible(False)
                    ax_sim.legend()
                    ax_sim.grid(True, linestyle="--", alpha=0.45, color="#cbd5e1")
                    st.pyplot(fig_sim)
                    plt.close(fig_sim)

                with st.container(border=True):
                    st.write(f"**Calculated Absorbance & Transmittance (l = {sim_path_length:.2f} cm)**")
                    sim_rows = []
                    for c_val, a_val, ref_val, t_val in zip(sim_concentrations, sim_abs, sim_ref_abs, sim_trans):
                        sim_rows.append({
                            "Conc. (M)": round(float(c_val), 5),
                            f"Absorbance (l={sim_path_length:.2f} cm)": round(float(a_val), 4),
                            "Ref. A (1.00 cm)": round(float(ref_val), 4),
                            "%T": round(float(t_val), 2),
                        })
                    st.table(sim_rows, hide_index=True, height=240)

