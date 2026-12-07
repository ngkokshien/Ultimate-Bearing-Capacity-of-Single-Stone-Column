import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.utils import resample

# ==============================================================================
# PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="Single Stone Column Bearing Capacity Predictor (v2.0)",
    page_icon=None,
    layout="centered",
)

# ==============================================================================
# DATASET & MODEL CONFIGURATION (EMBEDDED FOR LONG-TERM REPRODUCIBILITY)
# ==============================================================================
MODEL_VERSION = "v2.0 (Tuned SVR - Revised Manuscript Release)"
LAST_UPDATED = "2026"
MAINTAINER = "Universiti Teknologi MARA (UiTM) | Contact: chewyeeming@uitm.edu.my"

BOUNDS = {
    "Cu": (3.40, 100.00),
    "Phi": (35.10, 46.00),
    "Ar": (0.05, 1.22),
}

RAW_DATA = [
    ("Bergado & Lam (1987)", 15.0, 39.1, 1.0, 495.2),
    ("Bergado & Lam (1987)", 15.0, 38.4, 1.0, 459.8),
    ("Bergado & Lam (1987)", 15.0, 37.2, 1.0, 459.8),
    ("Bergado & Lam (1987)", 15.0, 37.3, 1.0, 459.8),
    ("Bergado & Lam (1987)", 15.0, 35.9, 1.0, 424.4),
    ("Bergado & Lam (1987)", 15.0, 37.6, 1.0, 424.4),
    ("Bergado & Lam (1987)", 15.0, 35.1, 1.0, 318.3),
    ("Bergado & Lam (1987)", 15.0, 36.2, 1.0, 318.3),
    ("Bergado & Lam (1987)", 15.0, 35.6, 1.0, 283.0),
    ("Bergado & Lam (1987)", 15.0, 37.4, 1.0, 459.8),
    ("Bergado & Lam (1987)", 15.0, 37.9, 1.0, 424.4),
    ("Bergado & Lam (1987)", 15.0, 42.5, 1.0, 495.2),
    ("Bergado & Lam (1987)", 15.0, 44.7, 1.0, 530.6),
    ("Bergado et al. (1987)", 30.0, 45.0, 1.0, 721.5),
    ("Bergado et al. (1987)", 30.0, 45.0, 0.444, 396.1),
    ("Bergado et al. (1987)", 30.0, 45.0, 0.25, 558.8),
    ("Bergado et al. (1987)", 30.0, 45.0, 0.16, 482.1),
    ("Hughes et al. (1975)", 22.0, 38.0, 1.22, 628.0),
    ("Han & Ye (1991)", 12.0, 45.0, 0.46, 177.0),
    ("Han & Ye (1991)", 12.0, 45.0, 0.46, 252.0),
    ("Han & Ye (1991)", 12.0, 45.0, 1.0, 378.0),
    ("Lillis et al. (2004)", 100.0, 45.0, 1.0, 1346.0),
    ("Maurya et al. (2005)", 8.5, 46.0, 0.05, 63.7),
    ("Yoo & Lee (2012)", 35.0, 45.0, 1.0, 866.3),
    ("Stuedlein & Holtz (2012/2013)", 59.0, 45.0, 0.302, 555.0),
    ("Stuedlein & Holtz (2012/2013)", 54.0, 45.0, 0.242, 532.0),
    ("Stuedlein & Holtz (2012/2013)", 59.0, 45.0, 0.302, 645.0),
    ("Stuedlein & Holtz (2012/2013)", 75.0, 45.0, 0.302, 624.0),
    ("Stuedlein & Holtz (2012/2013)", 65.0, 45.0, 0.302, 615.0),
    ("Ghazavi & Nazari Afshar (2013)", 15.0, 46.0, 0.0576, 87.6),
    ("Ghazavi & Nazari Afshar (2013)", 15.0, 46.0, 0.10, 93.7),
    ("Ghazavi & Nazari Afshar (2013)", 15.0, 46.0, 0.16, 107.9),
    ("Tan & Zhao (2018)", 3.4, 38.0, 1.0, 90.0),
    ("Tan et al. (2021)", 10.0, 43.0, 1.0, 310.0),
    ("Tan et al. (2021)", 20.0, 43.0, 1.0, 620.0),
    ("Tan et al. (2021)", 30.0, 43.0, 1.0, 930.0),
    ("Tan et al. (2021)", 40.0, 43.0, 1.0, 1240.0),
    ("Tan et al. (2021)", 50.0, 43.0, 1.0, 1550.0),
    ("Tan et al. (2021)", 60.0, 43.0, 1.0, 1850.0),
    ("Tan et al. (2021)", 30.0, 35.8, 0.56, 185.0),
    ("Tan et al. (2021)", 30.0, 35.8, 0.25, 145.0),
    ("Tan et al. (2021)", 30.0, 35.8, 0.14, 125.0),
    ("Tan et al. (2021)", 30.0, 35.8, 0.09, 110.0),
    ("Rahman et al. (2025)", 16.0, 43.0, 1.0, 430.0),
    ("Rahman et al. (2025)", 16.0, 43.0, 0.14, 280.0),
    ("Rahman et al. (2025)", 16.0, 43.0, 0.28, 315.0),
]


@st.cache_resource
def load_model_and_uncertainty():
    """Fit tuned SVR pipeline and bootstrap ensemble once per app session."""
    df = pd.DataFrame(RAW_DATA, columns=["Source", "Cu", "Phi", "Ar", "q_ult"])
    X = df[["Cu", "Phi", "Ar"]]
    y = df["q_ult"]

    svr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVR(kernel="rbf", C=1500.0, epsilon=10.0, gamma="scale")),
    ])
    svr_pipeline.fit(X, y)

    # 5-fold out-of-fold residuals for aleatoric uncertainty
    kf5 = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = cross_val_predict(svr_pipeline, X, y, cv=kf5)
    cv_residuals = y.values - oof_preds

    # Bootstrap ensemble (300 resamples) for epistemic uncertainty
    boot_models = []
    for b in range(300):
        X_b, y_b = resample(X, y, random_state=42 + b)
        m_b = Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVR(kernel="rbf", C=1500.0, epsilon=10.0, gamma="scale")),
        ])
        m_b.fit(X_b, y_b)
        boot_models.append(m_b)

    return df, svr_pipeline, boot_models, cv_residuals


def hughes_withers_reference(cu, phi, ar, z=1.0, gamma=16.0):
    """Analytical benchmark (Hughes & Withers, 1974) with Ar capped at 1.0."""
    phi_rad = np.radians(phi)
    kp = (1.0 + np.sin(phi_rad)) / (1.0 - np.sin(phi_rad))
    q_col = (z * gamma + 4.0 * cu) * kp
    q_soil = 5.14 * cu
    ar_eff = min(ar, 1.0)
    return ar_eff * q_col + (1.0 - ar_eff) * q_soil


df_data, svr_model, boot_ensemble, oof_residuals = load_model_and_uncertainty()

# ==============================================================================
# SIDEBAR: MODEL CARD, METADATA & DATA TRANSPARENCY
# ==============================================================================
with st.sidebar:
    st.header("Model Card & Metadata")
    st.markdown(
        f"""
        - **Version:** `{MODEL_VERSION}`
        - **Last Updated:** {LAST_UPDATED}
        - **Algorithm:** Support Vector Regression (RBF Kernel)
        - **Tuned Hyperparameters:** `C = 1500`, `epsilon = 10.0`, `gamma = 'scale'`
        - **Preprocessing:** `StandardScaler` (fitted inside CV pipeline)
        - **Training Database:** 46 records (12 published studies, $L/D > 4$, bulging-governed)
        """
    )

    st.subheader("Validated Performance")
    st.markdown(
        """
        - **Repeated 5-Fold CV (50 splits):**
          - $R^2 = 0.798 \\pm 0.175$
          - $\\text{RMSE} = 129.29 \\pm 68.32\\text{ kPa}$
          - $\\text{MAE} = 84.88 \\pm 31.78\\text{ kPa}$
        - **Source-Grouped CV (12 studies):**
          - Pooled $R^2 = 0.468$, $\\text{RMSE} = 273.50\\text{ kPa}$
        """
    )

    st.subheader("Valid Calibration Ranges")
    st.table(pd.DataFrame({
        "Parameter": ["Cu (kPa)", "Phi (deg)", "Ar (-)", "q_ult (kPa)"],
        "Min": [3.40, 35.10, 0.05, 63.70],
        "Max": [100.00, 46.00, 1.22, 1850.00],
    }))

    st.download_button(
        label="Download Training Dataset (CSV)",
        data=df_data.to_csv(index=False).encode("utf-8"),
        file_name="single_stone_column_dataset_46.csv",
        mime="text/csv",
    )

    st.caption(f"Maintenance: {MAINTAINER}")

# ==============================================================================
# MAIN INTERFACE
# ==============================================================================
st.title("Single Stone Column Bearing Capacity Predictor")
st.caption(
    "Preliminary AI estimator for ultimate bearing pressure ($q_{ult}$) of "
    "isolated stone-column-reinforced plate load tests ($L/D > 4$, bulging failure)."
)

st.warning(
    "**Preliminary Design Notice:** This web application is a research-based "
    "preliminary estimation tool trained on 46 compiled test records. It does "
    "NOT replace site-specific geotechnical investigation, field load testing, "
    "or qualified geotechnical engineering design."
)

st.divider()
st.subheader("Input Geotechnical Parameters")
st.markdown(
    "Enter parameters within the calibrated training domain shown below. "
    "Unsupported extrapolation outside these limits is automatically flagged."
)

col1, col2, col3 = st.columns(3)

with col1:
    cu_val = st.number_input(
        "Undrained Shear Strength, Cu (kPa)",
        value=30.0,
        step=1.0,
        format="%.2f",
        help="Valid training range: 3.40 to 100.00 kPa",
    )
    st.caption(f"Valid range: {BOUNDS['Cu'][0]:.2f} - {BOUNDS['Cu'][1]:.2f} kPa")

with col2:
    phi_val = st.number_input(
        "Aggregate Friction Angle, Phi (deg)",
        value=40.0,
        step=0.5,
        format="%.2f",
        help="Valid training range: 35.10 to 46.00 deg",
    )
    st.caption(f"Valid range: {BOUNDS['Phi'][0]:.2f} - {BOUNDS['Phi'][1]:.2f} deg")

with col3:
    ar_val = st.number_input(
        "Area Replacement Ratio, Ar = Ac/Ap (-)",
        value=0.60,
        step=0.05,
        format="%.3f",
        help="Valid training range: 0.05 to 1.22 (Ar > 1.0 when plate < column)",
    )
    st.caption(f"Valid range: {BOUNDS['Ar'][0]:.2f} - {BOUNDS['Ar'][1]:.2f}")

# Check for out-of-range extrapolation
out_of_bounds = []
if not (BOUNDS["Cu"][0] <= cu_val <= BOUNDS["Cu"][1]):
    out_of_bounds.append(f"Cu = {cu_val:.2f} kPa (valid: 3.40 - 100.00 kPa)")
if not (BOUNDS["Phi"][0] <= phi_val <= BOUNDS["Phi"][1]):
    out_of_bounds.append(f"Phi = {phi_val:.2f} deg (valid: 35.10 - 46.00 deg)")
if not (BOUNDS["Ar"][0] <= ar_val <= BOUNDS["Ar"][1]):
    out_of_bounds.append(f"Ar = {ar_val:.3f} (valid: 0.05 - 1.22)")

# Check for sparse boundary regions inside valid domain
boundary_notes = []
if 75.0 < cu_val <= 100.0:
    boundary_notes.append(
        "Cu > 75 kPa lies in a sparsely populated region of the training database "
        "(only one record at Cu = 100 kPa); interpret with extra engineering caution."
    )
if 1.0 < ar_val <= 1.22:
    boundary_notes.append(
        "Ar > 1.0 corresponds to a loading plate smaller than the column cross-section "
        "(represented by one record at Ar = 1.22); interpret with caution."
    )
if 45.0 < phi_val <= 46.0:
    boundary_notes.append(
        "Phi > 45 deg lies near the upper boundary of the training domain."
    )

predict_clicked = st.button("Predict Ultimate Bearing Capacity", type="primary", use_container_width=True)

if predict_clicked:
    if out_of_bounds:
        st.error(
            "**Extrapolation Blocked:** One or more inputs fall outside the "
            "calibrated training domain of the SVR model:\n- "
            + "\n- ".join(out_of_bounds)
            + "\n\nPlease adjust inputs within valid ranges to prevent unreliable "
            "RBF kernel extrapolation."
        )
    else:
        if boundary_notes:
            st.warning("**Sparse Boundary Region Advisory:**\n- " + "\n- ".join(boundary_notes))

        x_input = pd.DataFrame([[cu_val, phi_val, ar_val]], columns=["Cu", "Phi", "Ar"])
        q_pred = max(0.0, float(svr_model.predict(x_input)[0]))

        # Non-parametric 95% Bootstrap Prediction Interval (epistemic + aleatoric noise)
        rng = np.random.default_rng(42)
        boot_preds = np.array([m.predict(x_input)[0] for m in boot_ensemble])
        noise_draws = rng.choice(oof_residuals, size=len(boot_ensemble), replace=True)
        pi_draws = np.maximum(0.0, boot_preds + noise_draws)
        pi_low, pi_high = np.percentile(pi_draws, [2.5, 97.5])

        # Analytical benchmark reference
        q_hw = hughes_withers_reference(cu_val, phi_val, ar_val)

        st.success("Prediction Completed Within Calibrated Domain")

        m1, m2, m3 = st.columns(3)
        m1.metric(
            label="SVR Point Prediction (q_ult)",
            value=f"{q_pred:.1f} kPa",
        )
        m2.metric(
            label="Bootstrap 95% Prediction Interval",
            value=f"{pi_low:.0f} - {pi_high:.0f} kPa",
        )
        m3.metric(
            label="Hughes & Withers (1974) Ref.",
            value=f"{q_hw:.1f} kPa",
        )

        st.info(
            f"**Uncertainty Interpretation:** Based on 300 bootstrap SVR resamples "
            f"combined with 5-fold cross-validation residuals, the 95% prediction "
            f"interval spans **{pi_low:.1f} kPa to {pi_high:.1f} kPa**. The lower "
            f"bound reflects conservative estimation uncertainty due to inter-site "
            f"variability across the 12 literature campaigns. Always apply appropriate "
            f"geotechnical factors of safety in accordance with governing design codes."
        )

with st.expander("Methodology, Assumptions & Applicability Domain"):
    st.markdown(
        """
        1. **Target Definition:** $q_{ult}$ represents the ultimate bearing pressure of
           a ground-surface plate load test on an isolated, unencased stone column
           ($A_r = A_c / A_p$).
        2. **Failure Mechanism Scope:** Valid strictly for ordinary (unencased) single
           stone columns with $L/D > 4$ governed by lateral bulging failure at zero
           embedment depth. Not applicable to geosynthetic-encased columns, floating
           short columns ($L/D \\le 4$), or full column groups governed by block failure.
        3. **Reproducibility:** The training dataset (46 records), `StandardScaler`
           preprocessing, and tuned SVR parameters are fully embedded in the open-source
           application script to guarantee version stability and reproducible predictions.
        """
    )