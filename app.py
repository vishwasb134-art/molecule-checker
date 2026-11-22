import io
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
        padding: 1.5rem 2.5rem 3.5rem 2.5rem;
    }

    /* High-contrast readable typography */
    h1, h2, h3, p, label, .stMarkdown, [data-testid="stWidgetLabel"] p {
        color: #0f172a !important;
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    h2, h3 {
        color: #1e293b !important;
        font-weight: 800 !important;
        letter-spacing: -0.02em;
        margin-top: 1.1rem !important;
        margin-bottom: 0.6rem !important;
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

    /* Broad colourful 3D metric cards */
    [data-testid="stMetric"] {
        background: linear-gradient(160deg, #ffffff 0%, #f0f9ff 100%);
        border: 1px solid #bae6fd;
        border-radius: 16px;
        padding: 16px 20px;
        box-shadow:
            0 12px 26px -12px rgba(14, 165, 233, 0.25),
            0 2px 6px rgba(15, 23, 42, 0.04);
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 16px 32px -12px rgba(99, 102, 241, 0.30);
    }
    [data-testid="stMetricLabel"] p {
        color: #4338ca !important;
        font-size: 0.85rem !important;
        font-weight: 700 !important;
    }
    [data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-variant-numeric: tabular-nums;
        font-weight: 800 !important;
        font-size: 1.55rem !important;
    }

    /* Vibrant gradient download buttons (full width, single line) */
    .stDownloadButton button {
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
    .stDownloadButton button p {
        color: #ffffff !important;
    }
    .stDownloadButton button:hover {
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

    /* Broad readable geometry tables */
    [data-testid="stTable"] table {
        background-color: #ffffff !important;
        color: #0f172a !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-variant-numeric: tabular-nums;
        font-size: 0.9rem !important;
        border-radius: 12px;
        overflow: hidden;
    }
    [data-testid="stTable"] thead th {
        background: linear-gradient(90deg, #e0f2fe 0%, #ede9fe 100%) !important;
        color: #1e3a8a !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-weight: 800 !important;
        padding: 10px 14px !important;
        border-bottom: 1.5px solid #bfdbfe !important;
    }
    [data-testid="stTable"] tbody tr:nth-child(even) {
        background-color: #f8fafc !important;
    }
    [data-testid="stTable"] tbody td {
        color: #0f172a !important;
        padding: 8px 14px !important;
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

# Preset example molecules (including both Drug-like and Not Drug-like examples)
SAMPLE_MOLECULES = {
    "Ethanol (CCO)": "CCO",
    "Caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "Ibuprofen": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "Benzene": "c1ccccc1",
    "Dopamine": "NCCc1ccc(O)c(O)c1",
    "Amiodarone (Not Drug-like)": "CCCCC1=C(C2=CC=CC=C2O1)C(=O)C3=CC(=C(C(=C3)I)OCCN(CC)CC)I",
}

if "smiles_input" not in st.session_state:
    st.session_state["smiles_input"] = "CCO"


def apply_preset():
    """Update the SMILES text box when the user chooses a sample molecule."""
    chosen = st.session_state.get("preset_choice", "Custom SMILES")
    if chosen in SAMPLE_MOLECULES:
        st.session_state["smiles_input"] = SAMPLE_MOLECULES[chosen]


# Render the colourful 3D studio banner
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">Molecule Checker 3D Studio</div>
        <p class="hero-sub">Interactive 3D molecular optimization, geometry inspection, Lipinski drug-likeness screening, and Beer-Lambert calibration</p>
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
    # Broad top input bar so SMILES input and presets have plenty of breathing room
    bar_preset, bar_smiles, bar_status = st.columns([1.2, 2.0, 1.3], gap="large")

    with bar_preset:
        st.selectbox(
            "Sample molecule preset:",
            options=["Custom SMILES"] + list(SAMPLE_MOLECULES.keys()),
            index=1,
            key="preset_choice",
            on_change=apply_preset,
        )

    with bar_smiles:
        # 1. Text box for the user to enter a SMILES string (default is ethanol: CCO)
        smiles_input = st.text_input("Enter a SMILES string:", key="smiles_input")

    # Check if the SMILES input is empty or invalid
    smiles_clean = smiles_input.strip()
    mol = Chem.MolFromSmiles(smiles_clean) if smiles_clean else None

    if mol is None:
        with bar_status:
            st.error("Invalid SMILES")
        st.error("Invalid SMILES string. Please enter a valid SMILES (for example: CCO, c1ccccc1, CC(=O)O).")
    else:
        # Compute Lipinski descriptors upfront so drug-likeness status is visible immediately AND in detail below
        mw = Descriptors.MolWt(mol)
        logp = Crippen.MolLogP(mol)
        logp_display = 0.0 if abs(logp) < 0.005 else logp
        hbd = Lipinski.NumHDonors(mol)
        hba = Lipinski.NumHAcceptors(mol)

        mw_pass = mw < 500
        logp_pass = logp < 5
        hbd_pass = hbd <= 5
        hba_pass = hba <= 10
        is_drug_like = mw_pass and logp_pass and hbd_pass and hba_pass
        rules_passed = sum([mw_pass, logp_pass, hbd_pass, hba_pass])

        formula = rdMolDescriptors.CalcMolFormula(mol)

        # Show instant drug-likeness status card in the top bar
        with bar_status:
            verdict_class = "status-drug-like" if is_drug_like else "status-not-drug-like"
            verdict_text = "✅ Drug-like" if is_drug_like else "⚠️ Not drug-like"
            st.markdown(
                f"""
                <div class="status-pill-card {verdict_class}">
                    <span class="status-formula">Formula: {formula} · Lipinski {rules_passed}/4</span>
                    <span class="status-verdict">{verdict_text}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # 2. Add hydrogens, generate a 3D structure, and optimize step-by-step with MMFF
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
            # Set up the MMFF94 force field
            mmff_props = AllChem.MMFFGetMoleculeProperties(mol_3d)
            if mmff_props is None:
                st.error("MMFF force field parameters are not available for this molecule.")
            else:
                force_field = AllChem.MMFFGetMoleculeForceField(mol_3d, mmff_props)

                # Record the starting energy (step 0)
                energies = [force_field.CalcEnergy()]

                # Run 40 optimization steps, one step at a time, recording energy after each step
                num_steps = 40
                for _ in range(num_steps):
                    force_field.Minimize(maxIts=1)
                    energies.append(force_field.CalcEnergy())

                conformer = mol_3d.GetConformer()

                # Helper function to create readable atom labels like C0, O1, H2
                def get_atom_label(atom_index):
                    atom = mol_3d.GetAtomWithIdx(atom_index)
                    return f"{atom.GetSymbol()}{atom_index}"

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
                            file_name="molecule.pdb",
                            mime="chemical/x-pdb",
                            key="download_pdb",
                            on_click="ignore",
                        )
                        st.download_button(
                            label="Download SDF (.sdf)",
                            data=sdf_data,
                            file_name="molecule.sdf",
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

                # 3. Interactive 3D structure using py3Dmol and stmol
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

                    components.html(viewer._make_html(), height=600)
                    st.caption("3D Viewport Controls: Left-drag to rotate · Scroll to zoom · Right-drag to pan")

                # 6. Drug-Likeness Check (placed prominently right under the 3D viewport!)
                st.subheader("Drug-Likeness Check (Lipinski's Rule of Five)")

                m1, m2, m3, m4 = st.columns(4, gap="large")
                with m1:
                    st.metric("Molecular Weight", f"{mw:.2f} g/mol")
                    badge_cls = "rule-pass" if mw_pass else "rule-fail"
                    badge_txt = "✅ Pass · MW < 500 g/mol" if mw_pass else "❌ Fail · MW >= 500 g/mol"
                    st.markdown(f'<div class="rule-badge {badge_cls}">{badge_txt}</div>', unsafe_allow_html=True)
                with m2:
                    st.metric("LogP", f"{logp_display:.2f}")
                    badge_cls = "rule-pass" if logp_pass else "rule-fail"
                    badge_txt = "✅ Pass · LogP < 5" if logp_pass else "❌ Fail · LogP >= 5"
                    st.markdown(f'<div class="rule-badge {badge_cls}">{badge_txt}</div>', unsafe_allow_html=True)
                with m3:
                    st.metric("H-Bond Donors", f"{hbd}")
                    badge_cls = "rule-pass" if hbd_pass else "rule-fail"
                    badge_txt = "✅ Pass · Donors <= 5" if hbd_pass else "❌ Fail · Donors > 5"
                    st.markdown(f'<div class="rule-badge {badge_cls}">{badge_txt}</div>', unsafe_allow_html=True)
                with m4:
                    st.metric("H-Bond Acceptors", f"{hba}")
                    badge_cls = "rule-pass" if hba_pass else "rule-fail"
                    badge_txt = "✅ Pass · Acceptors <= 10" if hba_pass else "❌ Fail · Acceptors > 10"
                    st.markdown(f'<div class="rule-badge {badge_cls}">{badge_txt}</div>', unsafe_allow_html=True)

                # Show clear green "Drug-like" or yellow "Not drug-like" verdict message
                if is_drug_like:
                    st.success("Drug-like — Passes all 4 Lipinski's Rule of Five criteria")
                else:
                    st.warning(f"Not drug-like — Passes {rules_passed}/4 Lipinski's Rule of Five criteria")

                # 4. Energy Optimization Plot + Molecular Metrics (broad 2-column band)
                st.subheader("MMFF94 Energy Optimization")
                plot_col, stats_col = st.columns([2.2, 1.0], gap="large")

                with plot_col:
                    with st.container(border=True):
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

                        ax.set_title("Energy vs Optimization Step", color="#1e293b", fontweight="bold", fontsize=13)
                        ax.set_xlabel("Optimization Step", color="#334155")
                        ax.set_ylabel("MMFF Energy (kcal/mol)", color="#334155")
                        ax.spines["top"].set_visible(False)
                        ax.spines["right"].set_visible(False)
                        ax.grid(True, linestyle="--", alpha=0.45, color="#cbd5e1")
                        st.pyplot(fig)
                        plt.close(fig)

                with stats_col:
                    energy_drop = energies[0] - energies[-1]
                    st.metric("Total Atoms (with H)", f"{mol_3d.GetNumAtoms()}")
                    st.metric("Total Bonds", f"{mol_3d.GetNumBonds()}")
                    st.metric("Initial MMFF Energy", f"{energies[0]:.2f} kcal/mol")
                    st.metric(
                        "Optimized MMFF Energy",
                        f"{energies[-1]:.2f} kcal/mol",
                        delta=f"-{energy_drop:.2f} kcal/mol" if energy_drop >= 0 else f"+{abs(energy_drop):.2f} kcal/mol",
                    )

                # 5. Optimized Geometry Tables (broad 50/50 split across full screen width)
                st.subheader("Optimized 3D Geometry Tables")

                # Collect all bond lengths
                bond_rows = []
                for bond in mol_3d.GetBonds():
                    idx1 = bond.GetBeginAtomIdx()
                    idx2 = bond.GetEndAtomIdx()
                    length = rdMolTransforms.GetBondLength(conformer, idx1, idx2)
                    bond_rows.append({
                        "Bond": f"{get_atom_label(idx1)}-{get_atom_label(idx2)}",
                        "Length (Å)": round(length, 4),
                    })

                # Collect all bond angles (triplets i-j-k where j is the central atom)
                angle_rows = []
                for center_atom in mol_3d.GetAtoms():
                    j = center_atom.GetIdx()
                    neighbors = [neighbor.GetIdx() for neighbor in center_atom.GetNeighbors()]
                    # Pair every two unique neighbors around central atom j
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
                        st.table(bond_rows, hide_index=True, height=340)

                with col_angles:
                    with st.container(border=True):
                        st.write(f"**Bond Angles (Degrees)** — {len(angle_rows)} angles")
                        st.table(angle_rows, hide_index=True, height=340)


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

if "bl_conc_text" not in st.session_state:
    st.session_state["bl_conc_text"] = "0.0, 0.2, 0.4, 0.6, 0.8, 1.0"
if "bl_abs_text" not in st.session_state:
    st.session_state["bl_abs_text"] = "0.00, 0.15, 0.31, 0.44, 0.60, 0.75"


def apply_bl_preset():
    """Populate concentrations and absorbances when a sample lab dataset is picked."""
    chosen = st.session_state.get("bl_preset_choice", "Custom Data")
    if chosen in BEER_LAMBERT_PRESETS:
        c_str, a_str = BEER_LAMBERT_PRESETS[chosen]
        st.session_state["bl_conc_text"] = c_str
        st.session_state["bl_abs_text"] = a_str


with tab2:
    st.header("Beer-Lambert Law Calibration (Module 3)")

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

    bl_input_col, bl_plot_col = st.columns([1.0, 1.8], gap="large")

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

            # 1. Inputs for comma-separated concentrations, absorbances, and path length
            conc_text = st.text_input(
                "Concentrations (M, comma-separated):",
                key="bl_conc_text",
            )
            abs_text = st.text_input(
                "Absorbances (comma-separated):",
                key="bl_abs_text",
            )
            path_length = st.number_input(
                "Path length l (cm):",
                min_value=0.0001,
                value=1.0,
                step=0.1,
            )
            unknown_abs_text = st.text_input(
                "Unknown sample absorbance (optional):",
                value="",
            )

    # Helper function to convert a comma-separated string into a numpy array of floats
    def parse_number_list(text):
        parts = [item.strip() for item in text.split(",") if item.strip() != ""]
        if not parts:
            return None
        return np.array([float(x) for x in parts], dtype=float)

    # Validate inputs and handle bad input with clear error messages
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
            # 2. Fit a straight line (Absorbance = slope * Concentration + intercept) using numpy.polyfit
            slope, intercept = np.polyfit(concentrations, absorbances, 1)

            # Beer-Lambert law: A = ε * l * c  =>  slope = ε * l  =>  ε = slope / path_length
            molar_absorptivity = slope / path_length

            # Calculate R² (goodness of linear fit)
            predicted_abs = slope * concentrations + intercept
            ss_res = np.sum((absorbances - predicted_abs) ** 2)
            ss_tot = np.sum((absorbances - np.mean(absorbances)) ** 2)
            r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0

            # Check optional unknown sample absorbance
            estimated_conc = None
            unknown_abs = None
            unknown_transmittance = None
            unknown_clean = unknown_abs_text.strip()
            if unknown_clean != "":
                try:
                    unknown_abs = float(unknown_clean)
                    if slope == 0:
                        st.error("Cannot estimate concentration because the fitted line has a slope of 0.")
                    else:
                        estimated_conc = (unknown_abs - intercept) / slope
                        unknown_transmittance = 100.0 * (10.0 ** (-unknown_abs))
                except ValueError:
                    st.error("Invalid unknown absorbance. Please enter a single valid number.")

            # Display key calibration metrics cleanly across broad columns
            conc_display = (
                f"{estimated_conc:.5f} M"
                if estimated_conc is not None and 0 < abs(estimated_conc) < 0.01
                else (f"{estimated_conc:.4f} M" if estimated_conc is not None else "")
            )
            if estimated_conc is not None:
                m_cols = st.columns(4, gap="medium")
                with m_cols[0]:
                    st.metric("Molar Absorptivity (ε)", f"{molar_absorptivity:.2f} M⁻¹ cm⁻¹")
                with m_cols[1]:
                    st.metric("Linearity (R²)", f"{r_squared:.4f}")
                with m_cols[2]:
                    st.metric("Estimated Unknown Concentration", conc_display)
                with m_cols[3]:
                    st.metric("Unknown Transmittance (%T)", f"{unknown_transmittance:.2f}%")
            else:
                m_cols = st.columns(3, gap="medium")
                with m_cols[0]:
                    st.metric("Molar Absorptivity (ε)", f"{molar_absorptivity:.2f} M⁻¹ cm⁻¹")
                with m_cols[1]:
                    st.metric("Linearity (R²)", f"{r_squared:.4f}")
                with m_cols[2]:
                    st.metric("Slope (ε × l)", f"{slope:.4f} M⁻¹")

            # Helpful Beer-Lambert chemistry alerts
            if slope <= 0:
                st.warning("Slope is zero or negative — in Beer-Lambert's Law, absorbance normally increases with concentration.")
            if r_squared < 0.95:
                st.warning(f"Low linearity (R² = {r_squared:.4f}). Real samples can deviate from Beer-Lambert at high concentrations.")
            if unknown_abs is not None and unknown_abs > 1.5:
                st.warning("Absorbance > 1.5: Real spectrophotometers lose accuracy here; consider diluting the sample.")
            if estimated_conc is not None and estimated_conc < 0:
                st.warning("Estimated concentration is negative (absorbance is below the fitted y-intercept / blank).")
            elif estimated_conc is not None and (estimated_conc < concentrations.min() or estimated_conc > concentrations.max()):
                st.warning("Unknown sample is outside your standard concentration range (extrapolated).")

            with st.container(border=True):
                st.write(
                    f"**Best-fit equation:** `Absorbance = {slope:.4f} × Concentration + {intercept:+.4f}` "
                    f"· **R² = {r_squared:.4f}**"
                )

                # Plot data points and best-fit line with vibrant glowing accents
                fig_bl, ax_bl = plt.subplots(figsize=(8.2, 4.3))
                fig_bl.patch.set_facecolor("#ffffff")
                ax_bl.set_facecolor("#f8faff")

                ax_bl.scatter(concentrations, absorbances, color="#06b6d4", s=220, alpha=0.22, zorder=2)
                ax_bl.scatter(
                    concentrations,
                    absorbances,
                    color="#0d9488",
                    edgecolors="#ffffff",
                    linewidth=1.5,
                    s=85,
                    label="Standard Data",
                    zorder=3,
                )

                # Extend best-fit line to cover unknown sample if it lies outside standards
                x_min = float(concentrations.min())
                x_max = float(concentrations.max())
                if estimated_conc is not None:
                    x_min = min(x_min, float(estimated_conc))
                    x_max = max(x_max, float(estimated_conc))

                x_line = np.linspace(x_min, x_max, 120)
                y_line = slope * x_line + intercept
                ax_bl.plot(x_line, y_line, color="#ec4899", linewidth=2.6, label="Best-Fit Line")

                if estimated_conc is not None and unknown_abs is not None:
                    ax_bl.hlines(
                        unknown_abs,
                        xmin=x_min,
                        xmax=estimated_conc,
                        colors="#f59e0b",
                        linestyles=":",
                        linewidth=1.6,
                    )
                    ax_bl.vlines(
                        estimated_conc,
                        ymin=min(0.0, float(y_line.min())),
                        ymax=unknown_abs,
                        colors="#f59e0b",
                        linestyles=":",
                        linewidth=1.6,
                    )
                    ax_bl.scatter(
                        [estimated_conc],
                        [unknown_abs],
                        color="#f59e0b",
                        edgecolors="#0f172a",
                        marker="*",
                        s=260,
                        label=f"Unknown (c = {conc_display})",
                        zorder=4,
                    )

                ax_bl.set_title("Beer-Lambert Calibration Curve", color="#1e293b", fontweight="bold", fontsize=13)
                ax_bl.set_xlabel("Concentration (M)", color="#334155")
                ax_bl.set_ylabel("Absorbance", color="#334155")
                ax_bl.spines["top"].set_visible(False)
                ax_bl.spines["right"].set_visible(False)
                ax_bl.legend()
                ax_bl.grid(True, linestyle="--", alpha=0.45, color="#cbd5e1")
                st.pyplot(fig_bl)
                plt.close(fig_bl)

            # Calibration standards data table with % Transmittance
            with st.container(border=True):
                st.write("**Calibration Standards & Transmittance (%T)**")
                cal_rows = []
                for conc_val, abs_val, pred_val in zip(concentrations, absorbances, predicted_abs):
                    trans_pct = 100.0 * (10.0 ** (-abs_val))
                    cal_rows.append({
                        "Concentration (M)": round(float(conc_val), 5),
                        "Measured A": round(float(abs_val), 4),
                        "Fitted A": round(float(pred_val), 4),
                        "Transmittance (%T)": round(float(trans_pct), 2),
                    })
                st.table(cal_rows, hide_index=True, height=240)

