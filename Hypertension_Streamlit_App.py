import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from io import StringIO

# ---------------------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Hypertension EDA | Research Questions",
    page_icon="🩺",
    layout="wide"
)

# ---------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------
@st.cache_data
def load_data():
    data = pd.read_csv("/workspaces/Hypertension_EDA/hypertension_cleaned_data.csv")

    # Keep category ordering where these columns are present.
    category_orders = {
        "BP_Category": ["Normal", "Elevated", "Stage 1 Hypertension", "Stage 2 Hypertension"],
        "Salt_Intake": ["Low", "Normal", "High", "Very High"],
        "Physical_Activity": ["Sedentary", "Light", "Moderate", "Active"],
        "Stress_Level": ["Low", "Moderate", "High", "Very High"],
        "Alcohol_Consumption": ["None", "Occasional", "Moderate", "Heavy"],
        "BMI_Category": ["Underweight", "Normal", "Overweight", "Obese"],
        "Age_Group": ["18-30", "31-40", "41-50", "51-60", "60+"],
    }
    for col, order in category_orders.items():
        if col in data.columns:
            data[col] = pd.Categorical(data[col], categories=order, ordered=True)

    if "Hypertension" in data.columns:
        data["HTN_Binary"] = (
            data["Hypertension"].astype(str).str.strip().str.lower() == "yes"
        ).astype(int)

    try:
        raw = pd.read_csv("raw_hypertension.csv", keep_default_na=False)
        raw.replace(r"^\s*$", np.nan, regex=True, inplace=True)
    except FileNotFoundError:
        raw = None

    return data, raw


df, df_raw = load_data()

st.title("🩺 Primary Care Hypertension Population Explorer")
st.markdown(
    "**Exploratory Data Analysis organised around four research questions**, "
    "with a separate data-quality tab and a combined-analysis tab."
)
st.warning(
    "Population-level exploratory analysis only. The charts show associations, "
    "not causation, and must not be used to diagnose or make treatment decisions "
    "for an individual patient."
)

# ---------------------------------------------------------------------
# VALIDATE REQUIRED COLUMNS
# ---------------------------------------------------------------------
required_columns = [
    "Gender", "Age_Group", "Family_History_HTN", "Smoking_Status",
    "Hypertension", "BP_Category", "Systolic_BP_mmHg", "Diastolic_BP_mmHg"
]
missing_required = [c for c in required_columns if c not in df.columns]
if missing_required:
    st.error("The cleaned dataset is missing required columns: " + ", ".join(missing_required))
    st.stop()

# ---------------------------------------------------------------------
# SIDEBAR FILTERS
# ---------------------------------------------------------------------
st.sidebar.header("🔍 Patient Cohort Filters")
st.sidebar.caption("These filters apply to all research, combined-analysis and cohort-summary visualisations.")

def all_options(column):
    return sorted(df[column].dropna().astype(str).unique().tolist())

selected_gender = st.sidebar.multiselect(
    "Gender", all_options("Gender"), default=all_options("Gender")
)
selected_age = st.sidebar.multiselect(
    "Age group", all_options("Age_Group"), default=all_options("Age_Group")
)
selected_family_history = st.sidebar.multiselect(
    "Family history of hypertension",
    all_options("Family_History_HTN"),
    default=all_options("Family_History_HTN")
)
selected_smoking = st.sidebar.multiselect(
    "Smoking status", all_options("Smoking_Status"), default=all_options("Smoking_Status")
)

filtered_df = df[
    df["Gender"].astype(str).isin(selected_gender)
    & df["Age_Group"].astype(str).isin(selected_age)
    & df["Family_History_HTN"].astype(str).isin(selected_family_history)
    & df["Smoking_Status"].astype(str).isin(selected_smoking)
].copy()

st.sidebar.metric("Filtered cohort", f"{len(filtered_df):,} / {len(df):,}")

# ---------------------------------------------------------------------
# SHARED HELPERS
# ---------------------------------------------------------------------
def add_cohort_summary(data):
    if data.empty:
        st.warning("No records match the current sidebar filters. Adjust the filters to continue.")
        return False
    prevalence = data["HTN_Binary"].mean() * 100
    c1, c2, c3 = st.columns(3)
    c1.metric("Patients in analysis", f"{len(data):,}")
    c2.metric("Hypertension prevalence", f"{prevalence:.1f}%")
    c3.metric("Mean blood pressure", 
              f"{data['Systolic_BP_mmHg'].mean():.1f} / {data['Diastolic_BP_mmHg'].mean():.1f} mmHg")
    return True


def category_prevalence(data, column):
    summary = (
        data.groupby(column, observed=False)
        .agg(
            Patients=("HTN_Binary", "size"),
            HTN_Cases=("HTN_Binary", "sum"),
            HTN_Prevalence=("HTN_Binary", "mean"),
            Mean_SBP=("Systolic_BP_mmHg", "mean"),
            Mean_DBP=("Diastolic_BP_mmHg", "mean"),
        )
        .reset_index()
    )
    summary["HTN_Prevalence"] = summary["HTN_Prevalence"] * 100
    return summary.dropna(subset=[column])


def show_category_observation(summary, column_label):
    valid = summary[summary["Patients"] > 0]
    if len(valid) < 2:
        st.info("There are not enough non-empty groups to compare.")
        return
    high = valid.loc[valid["HTN_Prevalence"].idxmax()]
    low = valid.loc[valid["HTN_Prevalence"].idxmin()]
    st.info(
        f"**Observation:** The highest observed hypertension prevalence is in "
        f"**{high.iloc[0]}** ({high['HTN_Prevalence']:.1f}%), while the lowest is in "
        f"**{low.iloc[0]}** ({low['HTN_Prevalence']:.1f}%). "
        f"These are descriptive differences and do not establish causation."
    )


def show_numeric_observation(data, column, label):
    if column not in data.columns or data[column].notna().sum() < 3:
        st.info(f"Insufficient non-missing data to describe {label}.")
        return
    corr = data[[column, "HTN_Binary"]].corr(numeric_only=True).iloc[0, 1]
    if pd.isna(corr):
        st.info(f"A correlation could not be calculated for {label}.")
    else:
        direction = "positive" if corr > 0 else "negative" if corr < 0 else "no"
        st.info(
            f"**Observation:** The Pearson correlation between {label} and the binary "
            f"hypertension indicator is {corr:.3f} ({direction} association). "
            "This is an exploratory association, not evidence of causality."
        )




def wilson_interval(successes, total, z=1.96):
    """Wilson 95% confidence interval for a binomial proportion, in percent."""
    if total <= 0:
        return np.nan, np.nan
    p = successes / total
    denom = 1 + (z * z / total)
    centre = (p + z * z / (2 * total)) / denom
    margin = (z * np.sqrt((p * (1 - p) / total) + (z * z / (4 * total * total)))) / denom
    return max(0, (centre - margin) * 100), min(100, (centre + margin) * 100)


def prevalence_with_ci(data, column):
    work = data.dropna(subset=[column, "HTN_Binary"])
    if work.empty:
        return pd.DataFrame()
    rows = []
    for group, part in work.groupby(column, observed=True):
        n = len(part)
        cases = int(part["HTN_Binary"].sum())
        prevalence = part["HTN_Binary"].mean() * 100
        low, high = wilson_interval(cases, n)
        rows.append({
            "Group": str(group), "Patients": n, "HTN_Cases": cases,
            "Prevalence": prevalence, "CI_Lower": low, "CI_Upper": high
        })
    return pd.DataFrame(rows)


def add_prevalence_visuals(data, column, label, key_prefix):
    """Add prevalence, confidence-interval, composition and count plots for the filtered cohort."""
    summary = prevalence_with_ci(data, column)
    if summary.empty:
        st.info("There are no usable records for this factor after applying the filters.")
        return

    fig = px.bar(
        summary, x="Group", y="Prevalence", color="Group",
        text="Prevalence", title=f"Recorded hypertension prevalence by {label}",
        hover_data={"Patients": True, "HTN_Cases": True, "CI_Lower": ":.1f", "CI_Upper": ":.1f"},
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(showlegend=False, yaxis_title="Prevalence (%)", yaxis_range=[0, 100])
    st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_prevalence")

    ordered = summary.sort_values("Prevalence")
    forest = px.scatter(
        ordered, x="Prevalence", y="Group", size="Patients", color="Prevalence",
        color_continuous_scale="RdYlBu_r",
        error_x=ordered["CI_Upper"] - ordered["Prevalence"],
        error_x_minus=ordered["Prevalence"] - ordered["CI_Lower"],
        hover_data={"Patients": True, "HTN_Cases": True, "CI_Lower": ":.1f", "CI_Upper": ":.1f"},
        title=f"Prevalence with 95% confidence intervals: {label}",
    )
    forest.update_layout(xaxis_title="Prevalence (%)")
    st.plotly_chart(forest, use_container_width=True, key=f"{key_prefix}_forest")

    valid = data.dropna(subset=[column, "Hypertension"])
    if not valid.empty:
        comp = valid.groupby([column, "Hypertension"], observed=True).size().reset_index(name="Patients")
        comp["Within-group %"] = comp["Patients"] / comp.groupby(column)["Patients"].transform("sum") * 100
        comp_fig = px.bar(
            comp, x=column, y="Within-group %", color="Hypertension",
            barmode="stack", text="Within-group %",
            title=f"Hypertension-status composition within each {label} group",
            hover_data={"Patients": True, "Within-group %": ":.1f"},
        )
        comp_fig.update_traces(texttemplate="%{text:.1f}%", textposition="inside")
        comp_fig.update_layout(yaxis_range=[0, 100], yaxis_title="Patients within group (%)")
        st.plotly_chart(comp_fig, use_container_width=True, key=f"{key_prefix}_composition")

    count_fig = px.bar(
        summary, x="Group", y=["Patients", "HTN_Cases"], barmode="group",
        title=f"Patient records and hypertension cases by {label}",
    )
    st.plotly_chart(count_fig, use_container_width=True, key=f"{key_prefix}_counts")

    st.dataframe(summary.rename(columns={
        "Group": "Group", "Patients": "Patients (n)", "HTN_Cases": "HTN cases",
        "Prevalence": "Prevalence (%)", "CI_Lower": "95% CI lower (%)",
        "CI_Upper": "95% CI upper (%)"
    }).round(2), use_container_width=True, hide_index=True)

    if len(summary) >= 2:
        high = summary.loc[summary["Prevalence"].idxmax()]
        low = summary.loc[summary["Prevalence"].idxmin()]
        st.info(
            f"**Observation:** {high['Group']} has the highest observed prevalence "
            f"({high['Prevalence']:.1f}%, n={int(high['Patients'])}); "
            f"{low['Group']} has the lowest ({low['Prevalence']:.1f}%, n={int(low['Patients'])}). "
            "This is an unadjusted descriptive comparison, not a causal finding."
        )


def add_numeric_distribution_visuals(data, measure, label, key_prefix):
    """Distribution and relationship plots, all calculated from the filtered cohort."""
    work = data.copy()
    work[measure] = pd.to_numeric(work[measure], errors="coerce")
    work = work.dropna(subset=[measure])
    if work.empty:
        st.info(f"No non-missing values are available for {label} in this cohort.")
        return

    if "Hypertension" in work.columns:
        box = px.violin(
            work.dropna(subset=["Hypertension"]), x="Hypertension", y=measure,
            color="Hypertension", box=True, points="outliers",
            title=f"{label} distribution by recorded hypertension status",
        )
        st.plotly_chart(box, use_container_width=True, key=f"{key_prefix}_violin")

        hist = px.histogram(
            work, x=measure, color="Hypertension", marginal="box",
            nbins=25, barmode="overlay", opacity=0.6,
            title=f"Distribution of {label} by recorded status",
        )
    else:
        hist = px.histogram(work, x=measure, marginal="box", nbins=25, title=f"Distribution of {label}")
    st.plotly_chart(hist, use_container_width=True, key=f"{key_prefix}_hist")

    if "Hypertension" in work.columns:
        ecdf = px.ecdf(
            work.dropna(subset=["Hypertension"]), x=measure, color="Hypertension",
            title=f"Cumulative distribution (ECDF) of {label}",
        )
        ecdf.update_yaxes(title="Cumulative proportion")
        st.plotly_chart(ecdf, use_container_width=True, key=f"{key_prefix}_ecdf")

    numeric = [
        c for c in ["BMI", "Waist_Circumference_cm", "Fasting_Glucose_mg_dL",
                    "Cholesterol_mg_dL", "Creatinine_mg_dL", "Sleep_Hours",
                    "Systolic_BP_mmHg", "Diastolic_BP_mmHg"]
        if c in work.columns and pd.to_numeric(work[c], errors="coerce").notna().sum() >= 3
    ]
    if len(numeric) >= 2:
        corr = work[numeric].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
        corr_fig = px.imshow(
            corr, text_auto=".2f", zmin=-1, zmax=1, aspect="auto",
            color_continuous_scale="RdBu_r",
            title="Spearman correlation between clinical measurements (filtered cohort)",
        )
        st.plotly_chart(corr_fig, use_container_width=True, key=f"{key_prefix}_corr")

    bp_cols = [c for c in ["Systolic_BP_mmHg", "Diastolic_BP_mmHg"] if c in work.columns]
    if bp_cols and len(work) >= 10:
        bp_measure = bp_cols[0]
        pair = work.dropna(subset=[bp_measure])
        if len(pair) >= 10:
            density = px.density_contour(
                pair, x=measure, y=bp_measure,
                color="Hypertension" if "Hypertension" in pair.columns else None,
                title=f"Density contours: {label} and {bp_measure.replace('_', ' ')}",
            )
            density.update_traces(contours_coloring="fill")
            st.plotly_chart(density, use_container_width=True, key=f"{key_prefix}_density")


# ---------------------------------------------------------------------
# SEVEN-TAB NAVIGATION
# ---------------------------------------------------------------------
tabs = st.tabs([
    "1. Data Information",
    "2. RQ1: Lifestyle Factors",
    "3. RQ2: Demographics",
    "4. RQ3: BMI & Body Measures",
    "5. RQ4: Clinical Biomarkers",
    "6. Combined Graphs",
    "7. Cohort Summary & Interpretation"
])

# =====================================================================
# TAB 1 - DATA INFORMATION
# =====================================================================
with tabs[0]:
    st.header("Dataset Information and Data Quality")
    st.write(f"**Rows:** {df.shape[0]:,}  |  **Columns:** {df.shape[1]:,}")

    st.subheader("First five records — `head()`")
    st.dataframe(df.head(), use_container_width=True)

    st.subheader("Last five records — `tail()`")
    st.dataframe(df.tail(), use_container_width=True)

    st.subheader("Dataset structure — `info()`")
    info_buffer = StringIO()
    df.info(buf=info_buffer)
    st.text(info_buffer.getvalue())

    st.subheader("Descriptive statistics — `describe().T`")
    st.dataframe(df.describe(include="all").T, use_container_width=True)

    st.subheader("Duplicate records")
    duplicate_count = int(df.duplicated().sum())
    d1, d2 = st.columns(2)
    d1.metric("Duplicate rows", f"{duplicate_count:,}")
    d2.metric("Duplicate percentage", f"{(duplicate_count / len(df) * 100):.2f}%" if len(df) else "0%")
    if duplicate_count:
        st.dataframe(df[df.duplicated(keep=False)], use_container_width=True)
    else:
        st.success("No duplicate rows were found.")

    st.subheader("Missing values — `isnull().sum()`")
    missing_summary = pd.DataFrame({
        "Missing Values": filtered_df.isnull().sum(),
        "Missing Percentage": (filtered_df.isnull().mean() * 100).round(2)
    }).sort_values("Missing Values", ascending=False)
    st.dataframe(missing_summary, use_container_width=True)

    st.subheader("Interactive data-quality visualisations")
    missing_plot = missing_summary.reset_index(names="Column")
    missing_plot = missing_plot[missing_plot["Missing Values"] > 0]
    if not missing_plot.empty:
        missing_fig = px.bar(
            missing_plot.sort_values("Missing Values", ascending=True),
            x="Missing Values", y="Column", orientation="h",
            color="Missing Percentage", color_continuous_scale="Reds",
            hover_data={"Missing Percentage": ":.2f"},
            title="Missing values by column"
        )
        st.plotly_chart(missing_fig, use_container_width=True)

        st.subheader("Missingness pattern across records")
        missing_rows = filtered_df.isna().any(axis=1)
        sample_for_missing = filtered_df.loc[missing_rows].head(300)
        if not sample_for_missing.empty:
            missing_matrix = sample_for_missing.isna().astype(int)
            missing_pattern_fig = px.imshow(
                missing_matrix, aspect="auto",
                color_continuous_scale=["#f7fbff", "#cb181d"],
                labels={"x": "Variables", "y": "Records", "color": "Missing"},
                title="Missing-value pattern (up to 300 records with at least one missing value)",
            )
            st.plotly_chart(missing_pattern_fig, use_container_width=True)

    else:
        st.success("The dataset has no missing values to visualise.")

    numeric_for_distribution = df.select_dtypes(include=np.number).columns.tolist()
    numeric_for_distribution = [c for c in numeric_for_distribution if c != "HTN_Binary"]
    if numeric_for_distribution:
        selected_data_column = st.selectbox(
            "Choose a numerical variable to inspect",
            numeric_for_distribution,
            key="data_info_numeric_column"
        )
        bin_count = st.slider(
            "Histogram bins", min_value=5, max_value=60, value=25,
            key="data_info_hist_bins"
        )
        distribution_fig = px.histogram(
            filtered_df, x=selected_data_column, nbins=bin_count,
            marginal="box", opacity=0.8,
            title=f"Distribution of {selected_data_column}",
            labels={selected_data_column: selected_data_column}
        )
        st.plotly_chart(distribution_fig, use_container_width=True)

    if df_raw is not None:
        with st.expander("Raw dataset missing-value comparison"):
            raw_missing = pd.DataFrame({
                "Missing Values": df_raw.isnull().sum(),
                "Missing Percentage": (df_raw.isnull().mean() * 100).round(2)
            }).sort_values("Missing Values", ascending=False)
            st.dataframe(raw_missing, use_container_width=True)
    else:
        st.caption("Optional file `raw_hypertension.csv` was not found; raw-data comparison is unavailable.")

# =====================================================================
# TAB 2 - RQ1: LIFESTYLE FACTORS
# =====================================================================
with tabs[1]:
    st.header("Research Question 1: How are lifestyle factors associated with hypertension?")
    st.markdown(
        "This section explores dietary salt intake, physical activity, stress and alcohol consumption."
    )
    lifestyle_columns = {
        "Salt_Intake": "Dietary salt intake",
        "Physical_Activity": "Physical activity",
        "Stress_Level": "Stress level",
        "Alcohol_Consumption": "Alcohol consumption",
    }
    available = {k: v for k, v in lifestyle_columns.items() if k in filtered_df.columns}
    if available:
        selected_lifestyle = st.selectbox(
            "Choose a lifestyle factor",
            list(available.keys()),
            format_func=lambda x: available[x],
            key="rq1_factor"
        )
        summary = category_prevalence(filtered_df, selected_lifestyle)
        left, right = st.columns([3, 2])
        with left:
            fig = px.bar(
                summary, x=selected_lifestyle, y="HTN_Prevalence",
                color=selected_lifestyle, text="HTN_Prevalence",
                labels={"HTN_Prevalence": "Hypertension prevalence (%)",
                        selected_lifestyle: available[selected_lifestyle]},
                title=f"Hypertension prevalence by {available[selected_lifestyle]}"
            )
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig.update_layout(showlegend=False, yaxis_range=[0, 100])
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.subheader("Group-level results")
            display = summary.rename(columns={
                selected_lifestyle: "Group",
                "HTN_Prevalence": "HTN prevalence (%)",
                "HTN_Cases": "HTN cases",
                "Mean_SBP": "Mean SBP",
                "Mean_DBP": "Mean DBP"
            })
            st.dataframe(display.round(2), use_container_width=True, hide_index=True)
        show_category_observation(summary, available[selected_lifestyle])
        add_prevalence_visuals(filtered_df, selected_lifestyle, available[selected_lifestyle], "rq1")

        st.subheader("Additional interactive lifestyle comparisons")
        plot_metric = st.radio(
            "Compare groups using",
            ["Patient count", "Hypertension cases", "Mean systolic BP", "Mean diastolic BP"],
            horizontal=True, key="rq1_extra_metric"
        )
        metric_map = {
            "Patient count": "Patients",
            "Hypertension cases": "HTN_Cases",
            "Mean systolic BP": "Mean_SBP",
            "Mean diastolic BP": "Mean_DBP"
        }
        extra_fig = px.bar(
            summary, x=selected_lifestyle, y=metric_map[plot_metric],
            color=selected_lifestyle, text_auto=".1f",
            title=f"{plot_metric} by {available[selected_lifestyle]}"
        )
        extra_fig.update_layout(showlegend=False)
        st.plotly_chart(extra_fig, use_container_width=True)

        if "Systolic_BP_mmHg" in filtered_df.columns:
            bp_fig = px.violin(
                filtered_df, x=selected_lifestyle, y="Systolic_BP_mmHg",
                color=selected_lifestyle, box=True, points="outliers",
                title=f"Systolic BP distribution by {available[selected_lifestyle]}"
            )
            bp_fig.update_layout(showlegend=False)
            st.plotly_chart(bp_fig, use_container_width=True)
    else:
        st.warning("No lifestyle-factor columns from this research question were found in the dataset.")

# =====================================================================
# TAB 3 - RQ2: DEMOGRAPHICS
# =====================================================================
with tabs[2]:
    st.header("Research Question 2: How does hypertension vary across demographic groups?")
    st.markdown("This section examines age group, gender and family history of hypertension.")
    demographic_columns = {
        "Age_Group": "Age group",
        "Gender": "Gender",
        "Family_History_HTN": "Family history of hypertension"
    }
    available = {k: v for k, v in demographic_columns.items() if k in filtered_df.columns}
    if available:
        selected_demo = st.selectbox(
            "Choose a demographic factor", list(available.keys()),
            format_func=lambda x: available[x], key="rq2_factor"
        )
        summary = category_prevalence(filtered_df, selected_demo)
        fig = px.bar(
            summary, x=selected_demo, y="HTN_Prevalence",
            color=selected_demo, text="HTN_Prevalence",
            labels={"HTN_Prevalence": "Hypertension prevalence (%)",
                    selected_demo: available[selected_demo]},
            title=f"Hypertension prevalence by {available[selected_demo]}"
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(showlegend=False, yaxis_range=[0, 100])
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(summary.rename(columns={
            selected_demo: "Group",
            "HTN_Prevalence": "HTN prevalence (%)",
            "HTN_Cases": "HTN cases"
        }).round(2), use_container_width=True, hide_index=True)
        show_category_observation(summary, available[selected_demo])
        add_prevalence_visuals(filtered_df, selected_demo, available[selected_demo], "rq2")

        st.subheader("Additional interactive demographic comparisons")
        composition = (
            filtered_df.dropna(subset=[selected_demo, "Hypertension"])
            .groupby([selected_demo, "Hypertension"], observed=False)
            .size().reset_index(name="Patients")
        )

        # Calculate the percentage within each demographic group.
        # This avoids relying on px.bar(barnorm=...), which is unsupported.
        composition["Percentage"] = (
            composition["Patients"]
            / composition.groupby(selected_demo)["Patients"].transform("sum")
            * 100
        )

        composition_fig = px.bar(
            composition, x=selected_demo, y="Percentage",
            color="Hypertension", barmode="stack",
            text="Percentage",
            title=f"Hypertension-status composition within each {available[selected_demo].lower()} group",
            labels={
                "Percentage": "Percentage of patients (%)",
                selected_demo: available[selected_demo],
                "Hypertension": "Hypertension status"
            },
            hover_data={"Patients": True, "Percentage": ":.1f"}
        )
        composition_fig.update_traces(
            texttemplate="%{text:.1f}%",
            textposition="inside"
        )
        composition_fig.update_layout(
            yaxis_title="Percentage of patients (%)",
            yaxis_range=[0, 100],
            legend_title_text="Hypertension status"
        )
        st.plotly_chart(composition_fig, use_container_width=True)

        if selected_demo == "Age_Group" and "Systolic_BP_mmHg" in filtered_df.columns:
            age_bp = (
                filtered_df.groupby("Age_Group", observed=False)
                .agg(Mean_SBP=("Systolic_BP_mmHg", "mean"),
                     Mean_DBP=("Diastolic_BP_mmHg", "mean"),
                     Patients=("HTN_Binary", "size"))
                .reset_index().dropna(subset=["Age_Group"])
            )
            age_bp_long = age_bp.melt(
                id_vars=["Age_Group", "Patients"],
                value_vars=["Mean_SBP", "Mean_DBP"],
                var_name="Blood pressure measure", value_name="Mean BP (mmHg)"
            )
            age_fig = px.line(
                age_bp_long, x="Age_Group", y="Mean BP (mmHg)",
                color="Blood pressure measure", markers=True,
                hover_data=["Patients"],
                title="Mean blood pressure across age groups"
            )
            st.plotly_chart(age_fig, use_container_width=True)
    else:
        st.warning("No demographic columns were found.")

# =====================================================================
# TAB 4 - RQ3: BMI AND BODY MEASURES
# =====================================================================
with tabs[3]:
    st.header("Research Question 3: Are BMI and body measurements associated with hypertension?")
    st.markdown("This section investigates BMI category, BMI value and waist circumference.")
    body_columns = {
        "BMI_Category": "BMI category",
        "BMI": "Body Mass Index (kg/m²)",
        "Waist_Circumference_cm": "Waist circumference (cm)"
    }
    rq3_measure_options = {
        k: v for k, v in body_columns.items()
        if k in filtered_df.columns and k != "BMI_Category"
    }
    if rq3_measure_options:
        selected_rq3_measure = st.selectbox(
            "Choose a body measurement to focus on",
            list(rq3_measure_options.keys()),
            format_func=lambda x: rq3_measure_options[x],
            key="rq3_measure"
        )
    available = {k: v for k, v in body_columns.items() if k in filtered_df.columns}
    if "BMI_Category" in available:
        summary = category_prevalence(filtered_df, "BMI_Category")
        fig = px.bar(
            summary, x="BMI_Category", y="HTN_Prevalence",
            color="BMI_Category", text="HTN_Prevalence",
            title="Hypertension prevalence across BMI categories",
            labels={"HTN_Prevalence": "Hypertension prevalence (%)"}
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(showlegend=False, yaxis_range=[0, 100])
        st.plotly_chart(fig, use_container_width=True)
        show_category_observation(summary, "BMI category")
        add_prevalence_visuals(filtered_df, "BMI_Category", "BMI category", "rq3_bmi")

    if rq3_measure_options:
        label = rq3_measure_options[selected_rq3_measure]
        fig = px.box(
            filtered_df, x="Hypertension", y=selected_rq3_measure,
            color="Hypertension",
            title=f"{label} distribution by hypertension status",
            labels={selected_rq3_measure: label, "Hypertension": "Hypertension"}
        )
        st.plotly_chart(fig, use_container_width=True)
        show_numeric_observation(filtered_df, selected_rq3_measure, label)
        add_numeric_distribution_visuals(filtered_df, selected_rq3_measure, label, "rq3_measure")

        st.subheader("Additional interactive body-measurement plots")
        body_numeric = [
            c for c in ["BMI", "Waist_Circumference_cm", "Systolic_BP_mmHg",
                        "Diastolic_BP_mmHg"]
            if c in filtered_df.columns and c != selected_rq3_measure
        ]
        if body_numeric:
            compare_measure = st.selectbox(
                "Compare the selected measurement with",
                body_numeric, key="rq3_compare_measure"
            )
            body_scatter = px.scatter(
                filtered_df, x=selected_rq3_measure, y=compare_measure,
                color="Hypertension",
                hover_data=[c for c in ["BMI_Category", "Age_Group"]
                            if c in filtered_df.columns],
                title=f"{label} vs {compare_measure}"
            )
            st.plotly_chart(body_scatter, use_container_width=True)

        hist_bins = st.slider(
            "Distribution histogram bins", 5, 50, 20, key="rq3_hist_bins"
        )
        body_hist = px.histogram(
            filtered_df, x=selected_rq3_measure, color="Hypertension",
            nbins=hist_bins, marginal="box", barmode="overlay", opacity=0.65,
            title=f"{label} distribution by hypertension status"
        )
        st.plotly_chart(body_hist, use_container_width=True)

# =====================================================================
# TAB 5 - RQ4: CLINICAL BIOMARKERS
# =====================================================================
with tabs[4]:
    st.header("Research Question 4: How are clinical biomarkers and sleep associated with blood pressure?")
    st.markdown(
        "Explore fasting glucose, cholesterol, creatinine and sleep duration in relation to "
        "hypertension status and blood pressure measurements."
    )
    biomarker_labels = {
        "Fasting_Glucose_mg_dL": "Fasting glucose (mg/dL)",
        "Cholesterol_mg_dL": "Total cholesterol (mg/dL)",
        "Creatinine_mg_dL": "Serum creatinine (mg/dL)",
        "Sleep_Hours": "Sleep duration (hours)"
    }
    available = {k: v for k, v in biomarker_labels.items() if k in filtered_df.columns}
    if available:
        selected_bio = st.selectbox(
            "Choose a biomarker", list(available.keys()),
            format_func=lambda x: available[x], key="rq4_biomarker"
        )
        label = available[selected_bio]
        left, right = st.columns(2)
        with left:
            fig = px.scatter(
                filtered_df, x=selected_bio, y="Systolic_BP_mmHg",
                color="Hypertension", opacity=0.65,
                labels={selected_bio: label, "Systolic_BP_mmHg": "Systolic BP (mmHg)"},
                title=f"{label} vs systolic blood pressure"
            )
            st.plotly_chart(fig, use_container_width=True)
        with right:
            fig = px.box(
                filtered_df, x="Hypertension", y=selected_bio, color="Hypertension",
                labels={selected_bio: label},
                title=f"{label} by hypertension status"
            )
            st.plotly_chart(fig, use_container_width=True)
        show_numeric_observation(filtered_df, selected_bio, label)
        add_numeric_distribution_visuals(filtered_df, selected_bio, label, "rq4_biomarker")

        st.subheader("Additional interactive biomarker analysis")
        bp_outcome = st.radio(
            "Blood pressure outcome",
            ["Systolic_BP_mmHg", "Diastolic_BP_mmHg"],
            format_func=lambda x: "Systolic BP" if x == "Systolic_BP_mmHg" else "Diastolic BP",
            horizontal=True, key="rq4_bp_outcome"
        )
        outcome_label = "Systolic BP (mmHg)" if bp_outcome == "Systolic_BP_mmHg" else "Diastolic BP (mmHg)"
        biomarker_bp_fig = px.scatter(
            filtered_df, x=selected_bio, y=bp_outcome,
            color="Hypertension", opacity=0.7,
            hover_data=[c for c in ["Age_Group", "Gender"]
                        if c in filtered_df.columns],
            labels={selected_bio: label, bp_outcome: outcome_label},
            title=f"{label} vs {outcome_label}"
        )
        st.plotly_chart(biomarker_bp_fig, use_container_width=True)

        bio_bins = st.slider(
            "Biomarker histogram bins", 5, 50, 20, key="rq4_hist_bins"
        )
        bio_hist = px.histogram(
            filtered_df, x=selected_bio, color="Hypertension",
            nbins=bio_bins, marginal="box", barmode="overlay", opacity=0.65,
            title=f"{label} distribution by hypertension status"
        )
        st.plotly_chart(bio_hist, use_container_width=True)
    else:
        st.warning("No biomarker columns were found.")

# =====================================================================
# TAB 6 - COMBINED GRAPHS
# =====================================================================
with tabs[5]:
    st.header("Combined Graphs: Exploring Multiple Risk Factors Together")
    st.markdown(
        "These views combine two or more variables to explore potential interactions. "
        "Use the displayed group sizes when interpreting subgroup patterns."
    )
    # Combined graph 1: heatmap of prevalence across two categorical factors.
    categorical_options = [
        c for c in [
            "Age_Group", "Salt_Intake", "BMI_Category", "Physical_Activity",
            "Stress_Level", "Alcohol_Consumption", "Family_History_HTN", "Gender"
        ] if c in filtered_df.columns
    ]
    if len(categorical_options) >= 2:
        c1, c2 = st.columns(2)
        with c1:
            row_factor = st.selectbox(
                "Heatmap row factor", categorical_options, index=0, key="combined_row"
            )
        with c2:
            col_default = 1 if len(categorical_options) > 1 else 0
            col_factor = st.selectbox(
                "Heatmap column factor", categorical_options,
                index=col_default, key="combined_col"
            )
        if row_factor != col_factor:
            prevalence = filtered_df.pivot_table(
                index=row_factor, columns=col_factor, values="HTN_Binary",
                aggfunc="mean", observed=False
            ) * 100
            counts = filtered_df.pivot_table(
                index=row_factor, columns=col_factor, values="HTN_Binary",
                aggfunc="count", observed=False
            ).fillna(0)
            annotations = np.empty(prevalence.shape, dtype=object)
            for i in range(prevalence.shape[0]):
                for j in range(prevalence.shape[1]):
                    value = prevalence.iloc[i, j]
                    n = int(counts.iloc[i, j])
                    annotations[i, j] = f"{value:.1f}%<br>(n={n})" if pd.notna(value) else "N/A"
            heat = go.Figure(data=go.Heatmap(
                z=prevalence.values,
                x=[str(x) for x in prevalence.columns],
                y=[str(x) for x in prevalence.index],
                text=annotations, texttemplate="%{text}",
                colorscale="YlOrRd", zmin=0, zmax=100,
                colorbar={"title": "HTN prevalence (%)"}
            ))
            heat.update_layout(
                title=f"Hypertension prevalence by {row_factor} and {col_factor}",
                xaxis_title=col_factor, yaxis_title=row_factor, height=550
            )
            st.plotly_chart(heat, use_container_width=True)
            st.caption("Each heatmap cell includes the subgroup sample size (n). Very small groups may produce unstable percentages.")

            combo_rows = (
                filtered_df.dropna(subset=[row_factor, col_factor, "Hypertension"])
                .groupby([row_factor, col_factor, "Hypertension"], observed=True)
                .size().reset_index(name="Patients")
            )
            combo_rows["Combination"] = combo_rows[row_factor].astype(str) + " × " + combo_rows[col_factor].astype(str)
            combo_totals = combo_rows.groupby("Combination", as_index=False)["Patients"].sum()
            combo_cases = (
                combo_rows[combo_rows["Hypertension"].astype(str).str.lower().eq("yes")]
                .groupby("Combination", as_index=False)["Patients"].sum()
                .rename(columns={"Patients": "HTN_Cases"})
            )
            combo_totals = combo_totals.merge(combo_cases, on="Combination", how="left").fillna({"HTN_Cases": 0})
            combo_totals["Prevalence"] = combo_totals["HTN_Cases"] / combo_totals["Patients"] * 100
            tree_fig = px.treemap(
                combo_totals, path=["Combination"], values="Patients", color="Prevalence",
                color_continuous_scale="RdYlBu_r", range_color=[0, 100],
                hover_data={"Patients": True, "HTN_Cases": True, "Prevalence": ":.1f"},
                title="Combined subgroup size and recorded hypertension prevalence",
            )
            st.plotly_chart(tree_fig, use_container_width=True)

            combo_rows["Within-combination %"] = (
                combo_rows["Patients"] / combo_rows.groupby("Combination")["Patients"].transform("sum") * 100
            )
            combo_comp_fig = px.bar(
                combo_rows, x="Combination", y="Within-combination %",
                color="Hypertension", barmode="stack", text="Within-combination %",
                title="Hypertension-status composition within each combined subgroup",
                hover_data={"Patients": True, "Within-combination %": ":.1f"},
            )
            combo_comp_fig.update_traces(texttemplate="%{text:.1f}%", textposition="inside")
            combo_comp_fig.update_layout(yaxis_range=[0, 100], xaxis_tickangle=-35)
            st.plotly_chart(combo_comp_fig, use_container_width=True)

        else:
            st.warning("Choose two different factors for the heatmap.")

    # Combined graph 2: BMI against systolic BP, coloured by activity level.
    if {"BMI", "Systolic_BP_mmHg", "Physical_Activity"}.issubset(filtered_df.columns):
        st.subheader("BMI, physical activity and systolic blood pressure")
        combined_scatter = px.scatter(
            filtered_df, x="BMI", y="Systolic_BP_mmHg",
            color="Physical_Activity", symbol="Hypertension",
            opacity=0.7,
            labels={"BMI": "BMI (kg/m²)", "Systolic_BP_mmHg": "Systolic BP (mmHg)"},
            title="Combined relationship: BMI, activity level and hypertension"
        )
        st.plotly_chart(combined_scatter, use_container_width=True)

    # Combined graph 3: correlation matrix for numeric measures.
    numeric_cols = [
        c for c in [
            "Age", "BMI", "Waist_Circumference_cm", "Systolic_BP_mmHg",
            "Diastolic_BP_mmHg", "Fasting_Glucose_mg_dL",
            "Cholesterol_mg_dL", "Creatinine_mg_dL", "Sleep_Hours", "HTN_Binary"
        ] if c in filtered_df.columns
    ]
    if len(numeric_cols) >= 2:
        st.subheader("Correlation matrix for numerical variables")
        corr = filtered_df[numeric_cols].corr(numeric_only=True)
        corr_fig = px.imshow(
            corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1, title="Correlation matrix"
        )
        st.plotly_chart(corr_fig, use_container_width=True)
        st.caption("Correlation measures linear association only. It does not establish causality.")

        st.subheader("Interactive multivariable scatter matrix")
        scatter_candidates = [
            c for c in ["BMI", "Waist_Circumference_cm", "Systolic_BP_mmHg",
                        "Diastolic_BP_mmHg", "Fasting_Glucose_mg_dL",
                        "Cholesterol_mg_dL", "Sleep_Hours"]
            if c in filtered_df.columns
        ]
        if len(scatter_candidates) >= 2:
            default_scatter = scatter_candidates[:min(4, len(scatter_candidates))]
            selected_scatter_vars = st.multiselect(
                "Select numerical variables (choose 2–4)",
                scatter_candidates, default=default_scatter,
                key="combined_scatter_matrix_vars"
            )
            if 2 <= len(selected_scatter_vars) <= 4:
                scatter_matrix = px.scatter_matrix(
                    filtered_df, dimensions=selected_scatter_vars,
                    color="Hypertension", opacity=0.65,
                    title="Pairwise relationships between selected numerical variables"
                )
                scatter_matrix.update_traces(diagonal_visible=False)
                scatter_matrix.update_layout(height=800)
                st.plotly_chart(scatter_matrix, use_container_width=True)
            else:
                st.info("Select between two and four numerical variables to display the scatter matrix.")
        else:
            st.info("At least two numerical variables are required for a scatter matrix.")

with tabs[6]:
    st.divider()
    st.header("Overall Interpretation of the Analysis")

    st.markdown(
        """
        The interpretation below is linked to the selections made inside each research-question
        tab. It uses the shared patient-cohort filters from the sidebar as well as the factor
        selected at the top of each relevant tab. Change a tab selection or a sidebar filter
        and Streamlit will recalculate the corresponding findings.
        """
    )

    def selected_factor_summary(data, column, label):
        """Return a data-derived summary for the selected categorical factor."""
        if column not in data.columns:
            st.info(f"{label} is not available in the dataset.")
            return

        summary = category_prevalence(data, column)
        summary = summary[summary["Patients"] > 0].copy()
        if summary.empty:
            st.info(f"No usable {label} records remain after applying the filters.")
            return

        display = summary.rename(columns={
            column: "Category",
            "Patients": "Patients",
            "HTN_Cases": "Hypertension cases",
            "HTN_Prevalence": "Hypertension prevalence (%)",
            "Mean_SBP": "Mean systolic BP (mmHg)",
            "Mean_DBP": "Mean diastolic BP (mmHg)",
        })
        st.dataframe(display.round(2), use_container_width=True, hide_index=True)

        high = summary.loc[summary["HTN_Prevalence"].idxmax()]
        low = summary.loc[summary["HTN_Prevalence"].idxmin()]

        if len(summary) == 1:
            st.info(
                f"**{label}:** The selected cohort contains only the **{high[column]}** "
                f"category. Its observed hypertension prevalence is "
                f"**{high['HTN_Prevalence']:.1f}%** "
                f"({int(high['HTN_Cases'])} of {int(high['Patients'])} patients), "
                "so a comparison with another category is not possible."
            )
        else:
            gap = float(high["HTN_Prevalence"] - low["HTN_Prevalence"])
            st.info(
                f"**{label}:** The highest observed prevalence is in **{high[column]}** "
                f"({high['HTN_Prevalence']:.1f}%; {int(high['HTN_Cases'])}/"
                f"{int(high['Patients'])} patients). The lowest is in **{low[column]}** "
                f"({low['HTN_Prevalence']:.1f}%; {int(low['HTN_Cases'])}/"
                f"{int(low['Patients'])} patients). The difference is "
                f"**{gap:.1f} percentage points**."
            )


    def selected_numeric_summary(data, column, label, compare_bp=True):
        """Summarise the selected numeric variable using the filtered cohort."""
        if column not in data.columns:
            st.info(f"{label} is not available in the dataset.")
            return

        work = data[[column, "Hypertension", "HTN_Binary"]].copy()
        work[column] = pd.to_numeric(work[column], errors="coerce")
        work = work.dropna(subset=[column])

        if work.empty:
            st.info(f"No non-missing {label} values remain after applying the filters.")
            return

        overall = work[column].agg(["count", "mean", "median", "min", "max"])
        metric_cols = st.columns(5)
        metric_cols[0].metric("Records", f"{int(overall['count']):,}")
        metric_cols[1].metric("Mean", f"{overall['mean']:.2f}")
        metric_cols[2].metric("Median", f"{overall['median']:.2f}")
        metric_cols[3].metric("Minimum", f"{overall['min']:.2f}")
        metric_cols[4].metric("Maximum", f"{overall['max']:.2f}")

        grouped = work.groupby("Hypertension", observed=True)[column].agg(
            Records="count", Mean="mean", Median="median"
        ).reset_index()
        st.dataframe(grouped.round(2), use_container_width=True, hide_index=True)

        status_lookup = {
            str(row["Hypertension"]).strip().lower(): row
            for _, row in grouped.iterrows()
        }
        yes_row = status_lookup.get("yes")
        no_row = status_lookup.get("no")

        if yes_row is not None and no_row is not None:
            difference = float(yes_row["Mean"] - no_row["Mean"])
            direction = "higher" if difference > 0 else "lower" if difference < 0 else "the same"
            st.markdown(
                f"**Observed difference:** The mean {label} in the hypertension-labelled "
                f"group is **{abs(difference):.2f} units {direction}** than in the "
                f"non-hypertension group ({yes_row['Mean']:.2f} vs {no_row['Mean']:.2f}; "
                f"n={int(yes_row['Records'])} vs n={int(no_row['Records'])})."
            )
        else:
            st.info(
                "Both hypertension-status groups are not represented among the non-missing "
                "records, so a two-group comparison cannot be made."
            )

        if compare_bp:
            valid_corr = work[[column, "HTN_Binary"]].dropna()
            if len(valid_corr) >= 3 and valid_corr[column].nunique() > 1:
                corr = valid_corr[column].corr(valid_corr["HTN_Binary"])
                if pd.notna(corr):
                    st.caption(
                        f"Pearson correlation between {label} and the binary hypertension "
                        f"indicator: r = {corr:.3f} (n={len(valid_corr):,})."
                    )


    # FILTERED COHORT SUMMARY — dedicated tab only
    def describe_filter(selected, all_values):
        if not selected:
            return "None selected"
        if set(selected) == set(all_values):
            return "All"
        return ", ".join(str(value) for value in selected)

    active_filter_description = {
        "Gender": describe_filter(selected_gender, all_options("Gender")),
        "Age group": describe_filter(selected_age, all_options("Age_Group")),
        "Family history": describe_filter(
            selected_family_history, all_options("Family_History_HTN")
        ),
        "Smoking status": describe_filter(
            selected_smoking, all_options("Smoking_Status")
        ),
    }

    st.markdown("**Shared patient-cohort filters**")
    filter_cols = st.columns(4)
    for col, (filter_name, filter_value) in zip(filter_cols, active_filter_description.items()):
        col.metric(filter_name, filter_value)

    if filtered_df.empty:
        st.warning(
            "No records match the current sidebar filters. The overall interpretation "
            "cannot be calculated until the cohort filters include at least one record."
        )
    else:
        cohort_n = len(filtered_df)
        cohort_cases = int(filtered_df["HTN_Binary"].sum())
        cohort_prevalence = float(filtered_df["HTN_Binary"].mean() * 100)

        metric_cols = st.columns(3)
        metric_cols[0].metric("Patients in filtered cohort", f"{cohort_n:,}")
        metric_cols[1].metric("Hypertension cases", f"{cohort_cases:,}")
        metric_cols[2].metric("Hypertension prevalence", f"{cohort_prevalence:.1f}%")

        st.markdown(
            f"All research-question interpretations below use **{cohort_n:,} patients** "
            f"remaining after the shared sidebar filters. There are **{cohort_cases:,} "
            f"hypertension cases**, giving a prevalence of **{cohort_prevalence:.1f}%** "
            "in this cohort."
        )

        # -----------------------------------------------------------------
        # RQ1 - use the factor selected in the RQ1 tab.
        # -----------------------------------------------------------------
        st.subheader("RQ1 – Lifestyle Factors")
        rq1_options = {
            "Salt_Intake": "Dietary salt intake",
            "Physical_Activity": "Physical activity",
            "Stress_Level": "Stress level",
            "Alcohol_Consumption": "Alcohol consumption",
        }
        rq1_available = {k: v for k, v in rq1_options.items() if k in filtered_df.columns}
        if rq1_available:
            rq1_selected = st.session_state.get("rq1_factor", next(iter(rq1_available)))
            if rq1_selected not in rq1_available:
                rq1_selected = next(iter(rq1_available))
            st.markdown(f"**Factor currently selected in the RQ1 tab:** {rq1_available[rq1_selected]}")
            selected_factor_summary(filtered_df, rq1_selected, rq1_available[rq1_selected])
        else:
            st.info("No RQ1 lifestyle variables are available in the filtered dataset.")

        # -----------------------------------------------------------------
        # RQ2 - use the factor selected in the RQ2 tab.
        # -----------------------------------------------------------------
        st.subheader("RQ2 – Demographic Factors")
        rq2_options = {
            "Age_Group": "Age group",
            "Gender": "Gender",
            "Family_History_HTN": "Family history of hypertension",
        }
        rq2_available = {k: v for k, v in rq2_options.items() if k in filtered_df.columns}
        if rq2_available:
            rq2_selected = st.session_state.get("rq2_factor", next(iter(rq2_available)))
            if rq2_selected not in rq2_available:
                rq2_selected = next(iter(rq2_available))
            st.markdown(f"**Factor currently selected in the RQ2 tab:** {rq2_available[rq2_selected]}")
            selected_factor_summary(filtered_df, rq2_selected, rq2_available[rq2_selected])
        else:
            st.info("No RQ2 demographic variables are available in the filtered dataset.")

        # -----------------------------------------------------------------
        # RQ3 - reflect the BMI category and selected body-measurement control.
        # -----------------------------------------------------------------
        st.subheader("RQ3 – BMI & Body Measurements")
        if "BMI_Category" in filtered_df.columns:
            st.markdown("**BMI category distribution and hypertension prevalence**")
            selected_factor_summary(filtered_df, "BMI_Category", "BMI category")

        rq3_numeric_options = {
            "BMI": "Body Mass Index (kg/m²)",
            "Waist_Circumference_cm": "Waist circumference (cm)",
        }
        rq3_available = {k: v for k, v in rq3_numeric_options.items() if k in filtered_df.columns}
        if rq3_available:
            rq3_selected = st.session_state.get("rq3_measure", next(iter(rq3_available)))
            if rq3_selected not in rq3_available:
                rq3_selected = next(iter(rq3_available))
            st.markdown(f"**Body measurement selected in the RQ3 tab:** {rq3_available[rq3_selected]}")
            selected_numeric_summary(
                filtered_df, rq3_selected, rq3_available[rq3_selected]
            )
        else:
            st.info("No BMI or waist-circumference numeric variables are available.")

        # -----------------------------------------------------------------
        # RQ4 - use the biomarker selected in the RQ4 tab.
        # -----------------------------------------------------------------
        st.subheader("RQ4 – Clinical Biomarkers")
        rq4_options = {
            "Fasting_Glucose_mg_dL": "Fasting glucose (mg/dL)",
            "Cholesterol_mg_dL": "Total cholesterol (mg/dL)",
            "Creatinine_mg_dL": "Creatinine (mg/dL)",
            "Sleep_Hours": "Sleep duration (hours)",
        }
        rq4_available = {k: v for k, v in rq4_options.items() if k in filtered_df.columns}
        if rq4_available:
            rq4_selected = st.session_state.get("rq4_biomarker", next(iter(rq4_available)))
            if rq4_selected not in rq4_available:
                rq4_selected = next(iter(rq4_available))
            rq4_label = rq4_available[rq4_selected]
            st.markdown(f"**Biomarker selected in the RQ4 tab:** {rq4_label}")

            biomarker_work = filtered_df[[rq4_selected, "Systolic_BP_mmHg", "Diastolic_BP_mmHg"]].copy()
            for col in [rq4_selected, "Systolic_BP_mmHg", "Diastolic_BP_mmHg"]:
                biomarker_work[col] = pd.to_numeric(biomarker_work[col], errors="coerce")

            correlation_rows = []
            for outcome, outcome_label in [
                ("Systolic_BP_mmHg", "Systolic BP"),
                ("Diastolic_BP_mmHg", "Diastolic BP"),
            ]:
                pair = biomarker_work[[rq4_selected, outcome]].dropna()
                if len(pair) >= 3 and pair[rq4_selected].nunique() > 1 and pair[outcome].nunique() > 1:
                    corr = float(pair[rq4_selected].corr(pair[outcome]))
                    correlation_rows.append({
                        "Selected biomarker": rq4_label,
                        "Blood pressure measure": outcome_label,
                        "Pearson correlation (r)": round(corr, 3),
                        "Records used": len(pair),
                    })

            if correlation_rows:
                st.dataframe(
                    pd.DataFrame(correlation_rows),
                    use_container_width=True,
                    hide_index=True,
                )
                for row in correlation_rows:
                    r = row["Pearson correlation (r)"]
                    direction = "positive" if r > 0 else "negative" if r < 0 else "no linear"
                    st.markdown(
                        f"- In the filtered cohort, {rq4_label} has a {direction} linear "
                        f"association with {row['Blood pressure measure']} "
                        f"(r = {r:.3f}; n = {row['Records used']:,})."
                    )
            else:
                st.info(
                    "There are insufficient non-missing or varying values to calculate "
                    "the selected biomarker's correlation with blood pressure."
                )

            selected_numeric_summary(filtered_df, rq4_selected, rq4_label, compare_bp=False)
        else:
            st.info("No RQ4 biomarker or sleep variables are available in the filtered dataset.")

        # -----------------------------------------------------------------
        # Combined graphs - reflect the two factors selected in the combined tab.
        # -----------------------------------------------------------------
        st.subheader("Combined Graphs – Selected heatmap factors")
        combined_options = [
            c for c in [
                "Age_Group", "Salt_Intake", "BMI_Category", "Physical_Activity",
                "Stress_Level", "Alcohol_Consumption", "Family_History_HTN", "Gender"
            ] if c in filtered_df.columns
        ]
        if len(combined_options) >= 2:
            combined_row = st.session_state.get("combined_row", combined_options[0])
            combined_col = st.session_state.get(
                "combined_col", combined_options[1] if len(combined_options) > 1 else combined_options[0]
            )
            if combined_row not in combined_options:
                combined_row = combined_options[0]
            if combined_col not in combined_options:
                combined_col = combined_options[1] if len(combined_options) > 1 else combined_options[0]

            st.markdown(
                f"**Heatmap selections in the Combined Graphs tab:** "
                f"Rows = {combined_row}; Columns = {combined_col}"
            )
            if combined_row != combined_col:
                combo = filtered_df.pivot_table(
                    index=combined_row,
                    columns=combined_col,
                    values="HTN_Binary",
                    aggfunc="mean",
                    observed=False,
                ) * 100
                if not combo.empty and combo.notna().any().any():
                    combo_counts = filtered_df.pivot_table(
                        index=combined_row,
                        columns=combined_col,
                        values="HTN_Binary",
                        aggfunc="count",
                        observed=False,
                    )
                    valid_cells = combo.stack().dropna()
                    if not valid_cells.empty:
                        high_cell = valid_cells.idxmax()
                        low_cell = valid_cells.idxmin()
                        st.markdown(
                            f"The highest observed combined-group prevalence is for "
                            f"**{combined_row} = {high_cell[0]}** and "
                            f"**{combined_col} = {high_cell[1]}** "
                            f"({valid_cells.max():.1f}%). The lowest is for "
                            f"**{combined_row} = {low_cell[0]}** and "
                            f"**{combined_col} = {low_cell[1]}** "
                            f"({valid_cells.min():.1f}%)."
                        )
                        st.caption(
                            "These are descriptive subgroup comparisons. Check the "
                            "corresponding heatmap cell counts before interpreting small groups."
                        )
                else:
                    st.info("No valid two-factor subgroup results are available for the current filters.")
            else:
                st.info("The same factor is selected for both heatmap axes. Choose two different factors.")
        else:
            st.info("At least two categorical variables are required for the combined heatmap.")

        st.subheader("Overall conclusion for the current selections")
        st.markdown(
            f"The interpretation is based on **{cohort_n:,} patients** after applying "
            f"the shared sidebar filters. Within this cohort, **{cohort_cases:,}** patients "
            f"are labelled as having hypertension (**{cohort_prevalence:.1f}%**). The "
            f"RQ1, RQ2, RQ3, RQ4 and combined-graph findings above each use the variable "
            "currently selected in their respective tab. Changing any of those tab-level "
            "selections updates the corresponding interpretation on the next Streamlit rerun."
        )