from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Hypertension Data Explorer",
    page_icon="🩺",
    layout="wide",
)

DATA_FILE = Path(__file__).parent / "hypertension_cleaned_data.csv"

NUMERIC_COLUMNS = [
    "Age", "BMI", "Waist_Circumference_cm", "Sleep_Hours",
    "Creatinine_mg_dL", "Fasting_Glucose_mg_dL", "Cholesterol_mg_dL",
    "Systolic_BP_mmHg", "Diastolic_BP_mmHg",
]

CATEGORY_COLUMNS = [
    "Gender", "Salt_Intake", "Physical_Activity", "Alcohol_Consumption",
    "Smoking_Status", "Stress_Level", "Family_History_HTN", "BP_Category",
    "Hypertension", "Age_Group", "BMI_Category",
]

DERIVED_NUMERIC_COLUMNS = ["Pulse_Pressure_mmHg", "Mean_Arterial_Pressure_mmHg"]
ANALYSIS_NUMERIC_COLUMNS = NUMERIC_COLUMNS + DERIVED_NUMERIC_COLUMNS


@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
    else:
        data = pd.read_csv(DATA_FILE)

    # Convert expected numeric fields safely and retain the supplied categories.
    for column in NUMERIC_COLUMNS:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    return data


def pct(value):
    return f"{value:.1f}%"


def show_insights(title, insights, note=None):
    """Display concise, data-driven observations for the current filtered view."""
    st.subheader(title)
    for item in insights:
        st.markdown(f"- {item}")
    if note:
        st.caption(note)


st.title("🩺 Hypertension Data Explorer")
st.write(
    "Explore the relationships between demographics, lifestyle characteristics, "
    "clinical measurements and recorded hypertension status."
)
st.caption(
    "Descriptive analysis of the supplied cleaned dataset. Charts show associations "
    "in these records; they do not establish cause and effect or provide a diagnosis."
)

with st.sidebar:
    st.header("Data and filters")
    uploaded = st.file_uploader("Upload a replacement CSV (optional)", type=["csv"])

try:
    df = load_data(uploaded)
except FileNotFoundError:
    st.error("Dataset file not found. Place hypertension_cleaned_data.csv in the same folder as app.py, or upload it in the sidebar.")
    st.stop()
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

required = set(NUMERIC_COLUMNS + CATEGORY_COLUMNS)
missing_columns = sorted(required - set(df.columns))
if missing_columns:
    st.error("The CSV is missing required columns: " + ", ".join(missing_columns))
    st.stop()

# Feature engineering: descriptive measures derived from the supplied BP readings.
# Pulse pressure = SBP - DBP; estimated mean arterial pressure = DBP + (pulse pressure / 3).
df["Pulse_Pressure_mmHg"] = df["Systolic_BP_mmHg"] - df["Diastolic_BP_mmHg"]
df["Mean_Arterial_Pressure_mmHg"] = (
    df["Diastolic_BP_mmHg"] + df["Pulse_Pressure_mmHg"] / 3
)

with st.sidebar:
    st.markdown("---")
    filter_defaults = {
        "filter_gender": sorted(df["Gender"].dropna().unique().tolist()),
        "filter_age": sorted(df["Age_Group"].dropna().unique().tolist()),
        "filter_bmi": sorted(df["BMI_Category"].dropna().unique().tolist()),
        "filter_bp": sorted(df["BP_Category"].dropna().unique().tolist()),
        "filter_htn": sorted(df["Hypertension"].dropna().unique().tolist()),
        "filter_salt": sorted(df["Salt_Intake"].dropna().unique().tolist()),
        "filter_activity": sorted(df["Physical_Activity"].dropna().unique().tolist()),
        "filter_smoking": sorted(df["Smoking_Status"].dropna().unique().tolist()),
        "filter_stress": sorted(df["Stress_Level"].dropna().unique().tolist()),
    }
    if st.button("↺ Reset all filters", use_container_width=True):
        for key, value in filter_defaults.items():
            st.session_state[key] = value
        st.rerun()

    gender_options = sorted(df["Gender"].dropna().unique().tolist())
    age_options = sorted(df["Age_Group"].dropna().unique().tolist())
    bmi_options = sorted(df["BMI_Category"].dropna().unique().tolist())
    bp_options = sorted(df["BP_Category"].dropna().unique().tolist())
    htn_options = sorted(df["Hypertension"].dropna().unique().tolist())

    genders = st.multiselect("Gender", gender_options, default=gender_options, key="filter_gender")
    age_groups = st.multiselect("Age group", age_options, default=age_options, key="filter_age")
    bmi_categories = st.multiselect("BMI category", bmi_options, default=bmi_options, key="filter_bmi")
    bp_categories = st.multiselect("Blood pressure category", bp_options, default=bp_options, key="filter_bp")
    htn_status = st.multiselect("Hypertension status", htn_options, default=htn_options, key="filter_htn")

    st.markdown("**Lifestyle filters**")
    salt_options = sorted(df["Salt_Intake"].dropna().unique().tolist())
    activity_options = sorted(df["Physical_Activity"].dropna().unique().tolist())
    smoking_options = sorted(df["Smoking_Status"].dropna().unique().tolist())
    stress_options = sorted(df["Stress_Level"].dropna().unique().tolist())
    salt = st.multiselect("Salt intake", salt_options, default=salt_options, key="filter_salt")
    activity = st.multiselect("Physical activity", activity_options, default=activity_options, key="filter_activity")
    smoking = st.multiselect("Smoking status", smoking_options, default=smoking_options, key="filter_smoking")
    stress = st.multiselect("Stress level", stress_options, default=stress_options, key="filter_stress")
    st.caption("All options are selected initially. Clear selections to narrow the dashboard.")

filtered = df[
    df["Gender"].isin(genders)
    & df["Age_Group"].isin(age_groups)
    & df["BMI_Category"].isin(bmi_categories)
    & df["BP_Category"].isin(bp_categories)
    & df["Hypertension"].isin(htn_status)
    & df["Salt_Intake"].isin(salt)
    & df["Physical_Activity"].isin(activity)
    & df["Smoking_Status"].isin(smoking)
    & df["Stress_Level"].isin(stress)
].copy()

if filtered.empty:
    st.warning("No records match the selected filters. Broaden your selections in the sidebar.")
    st.stop()

total = len(filtered)
htn_count = (filtered["Hypertension"] == "Yes").sum()
htn_rate = htn_count / total * 100
mean_sys = filtered["Systolic_BP_mmHg"].mean()
mean_dia = filtered["Diastolic_BP_mmHg"].mean()
mean_age = filtered["Age"].mean()

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Records", f"{total:,}", delta=f"{total / len(df) * 100:.1f}% of dataset")
m2.metric("Hypertension records", f"{htn_count:,}")
m3.metric("Hypertension proportion", pct(htn_rate))
m4.metric("Mean systolic BP", f"{mean_sys:.1f} mmHg")
m5.metric("Mean diastolic BP", f"{mean_dia:.1f} mmHg")
st.caption(
    f"Filtered view: {total:,} of {len(df):,} records · "
    f"Mean age: {mean_age:.1f} years · All metrics update with sidebar filters."
)

if total < 30:
    st.warning(
        f"Small filtered sample: only {total} records remain. Percentages and group comparisons "
        "may be unstable; interpret them cautiously."
    )

st.caption(
    "Filter summary: "
    + ", ".join([
        f"Gender: {len(genders)} selected", f"Age groups: {len(age_groups)} selected",
        f"BMI groups: {len(bmi_categories)} selected", f"BP categories: {len(bp_categories)} selected",
        f"Lifestyle groups: salt {len(salt)}, activity {len(activity)}, smoking {len(smoking)}, stress {len(stress)}"
    ])
)

data_overview_tab, interactive_tab = st.tabs(
    ["SECTION 1 — DATA OVERVIEW", "SECTION 2 — INTERACTIVE VISUALISATION"]
)

with data_overview_tab:
    understanding_subtab, overview_subtab, data_quality_subtab = st.tabs(
        ["Data understanding", "Population overview", "Data quality and records"]
    )

    with understanding_subtab:
        st.subheader("Dataset structure and understanding")
        st.write(
            "This section describes the dataset before interpreting its patterns. "
            "Review the number of records, variables, data types, distributions, "
            "category values and potential duplicate records."
        )

        understand_cols = st.columns(4)
        understand_cols[0].metric("Records", f"{len(df):,}")
        understand_cols[1].metric("Variables", f"{df.shape[1]}")
        understand_cols[2].metric("Numerical variables", f"{len(df.select_dtypes(include='number').columns)}")
        understand_cols[3].metric("Categorical / other", f"{len(df.select_dtypes(exclude='number').columns)}")

        st.markdown("#### 1. Dataset information")
        st.markdown(
            "- **Unit of observation:** one row represents one patient record, based on the supplied dataset description.\n"
            "- **Target variable:** `Hypertension` (Yes/No).\n"
            "- **Variable themes:** demographic, anthropometric, lifestyle and clinical measurements.\n"
            "- **Analysis purpose:** explore distributions and associations with recorded hypertension status."
        )

        st.markdown("#### 2. Variable groups")
        variable_groups = {
            "Demographic": ["Age", "Gender", "Age_Group"],
            "Anthropometric": ["BMI", "BMI_Category", "Waist_Circumference_cm"],
            "Lifestyle": ["Salt_Intake", "Physical_Activity", "Alcohol_Consumption",
                          "Smoking_Status", "Stress_Level", "Sleep_Hours"],
            "Clinical": ["Creatinine_mg_dL", "Fasting_Glucose_mg_dL", "Cholesterol_mg_dL",
                         "Systolic_BP_mmHg", "Diastolic_BP_mmHg", "BP_Category",
                         "Pulse_Pressure_mmHg", "Mean_Arterial_Pressure_mmHg"],
            "Target / family history": ["Hypertension", "Family_History_HTN"],
        }
        group_rows = []
        for group_name, candidates in variable_groups.items():
            present = [column for column in candidates if column in df.columns]
            group_rows.append({
                "Variable group": group_name,
                "Variables available": ", ".join(present),
                "Count": len(present),
            })
        st.dataframe(pd.DataFrame(group_rows), use_container_width=True, hide_index=True)

        st.markdown("#### 3. Data types and unique values")
        dtype_table = pd.DataFrame({
            "Column": df.columns,
            "Data type": [str(dtype) for dtype in df.dtypes],
            "Non-null values": [int(df[col].notna().sum()) for col in df.columns],
            "Unique values": [int(df[col].nunique(dropna=True)) for col in df.columns],
        })
        st.dataframe(dtype_table, use_container_width=True, hide_index=True)

        st.markdown("#### 4. Duplicate record checking")
        duplicate_mask = df.duplicated(keep=False)
        duplicate_rows_count = int(df.duplicated(keep="first").sum())
        rows_in_duplicate_groups = int(duplicate_mask.sum())
        duplicate_groups = int(df.loc[duplicate_mask].drop_duplicates().shape[0] - df.loc[duplicate_mask].drop_duplicates().shape[0])
        # Count exact duplicate groups by comparing unique repeated rows with the full duplicated-row set.
        if rows_in_duplicate_groups:
            duplicate_group_keys = df.loc[duplicate_mask].drop_duplicates()
            duplicate_groups = len(duplicate_group_keys)
        else:
            duplicate_groups = 0

        dup_a, dup_b = st.columns(2)
        dup_a.metric("Repeated rows after first occurrence", f"{duplicate_rows_count:,}")
        dup_b.metric("Rows in duplicate groups", f"{rows_in_duplicate_groups:,}")

        if duplicate_rows_count == 0:
            st.success("No exact duplicate rows were detected when comparing all columns in the currently loaded dataset.")
        else:
            st.warning(
                f"{duplicate_rows_count:,} repeated row(s) were detected. "
                "The preview includes all rows belonging to exact-duplicate groups."
            )
            duplicate_preview = df.loc[duplicate_mask].copy()
            st.dataframe(duplicate_preview, use_container_width=True, hide_index=True)
            st.download_button(
                "Download duplicate-row review",
                data=duplicate_preview.to_csv(index=False).encode("utf-8"),
                file_name="duplicate_rows_review.csv",
                mime="text/csv",
            )

        with st.expander("How duplicate checking works and what to do next"):
            st.markdown(
                "**Method:** `DataFrame.duplicated(keep='first')` compares each row with earlier rows across all columns. "
                "It counts repeated occurrences after the first copy.\n\n"
                "**Interpretation:** an exact duplicate may be an accidental repeated entry, but it should be reviewed "
                "before removal. Two records with identical measured values are not necessarily the same patient if "
                "the dataset has no patient identifier.\n\n"
                "**Decision:** this dashboard reports duplicates; it does not silently delete them. "
                "Record any removal decision and its rationale in your Task 2 preprocessing work."
            )

        st.markdown("#### 5. Numerical summary")
        numeric_for_summary = [col for col in NUMERIC_COLUMNS if col in df.columns]
        if numeric_for_summary:
            summary_stats = df[numeric_for_summary].describe().T.reset_index().rename(columns={"index": "Variable"})
            summary_stats = summary_stats.rename(columns={
                "count": "Non-null", "mean": "Mean", "std": "Std. deviation",
                "min": "Minimum", "25%": "Q1", "50%": "Median",
                "75%": "Q3", "max": "Maximum",
            })
            st.dataframe(summary_stats, use_container_width=True, hide_index=True)

        st.markdown("#### 6. Categorical value overview")
        categorical_for_summary = [col for col in CATEGORY_COLUMNS if col in df.columns]
        selected_category = st.selectbox(
            "Select a categorical variable to inspect",
            categorical_for_summary,
            key="understanding_category",
        )
        category_profile = (
            df[selected_category].fillna("Missing").value_counts()
            .rename_axis("Category").reset_index(name="Records")
        )
        category_profile["Percentage"] = category_profile["Records"] / len(df) * 100
        st.dataframe(category_profile, use_container_width=True, hide_index=True)

        st.info(
            "This profile describes the loaded file. It does not claim that records were removed, "
            "values imputed or categories encoded. Document those preprocessing actions separately "
            "using evidence from your Task 2 workflow."
        )

    with overview_subtab:
            st.subheader("Patient population profile")
            profile_cols = st.columns(4)
            gender_counts = filtered["Gender"].value_counts(dropna=False)
            gender_summary = " · ".join(f"{name}: {count:,}" for name, count in gender_counts.items())
            profile_cols[0].metric("Minimum age", f"{filtered['Age'].min():.1f} years")
            profile_cols[1].metric("Maximum age", f"{filtered['Age'].max():.1f} years")
            profile_cols[2].metric("Mean age", f"{filtered['Age'].mean():.1f} years")
            profile_cols[3].metric("Mean BMI", f"{filtered['BMI'].mean():.1f}")
            st.caption(f"Gender composition in the current selection: {gender_summary}")

            derived_left, derived_right = st.columns(2)
            derived_left.metric("Mean pulse pressure", f"{filtered['Pulse_Pressure_mmHg'].mean():.1f} mmHg")
            derived_right.metric("Mean estimated MAP", f"{filtered['Mean_Arterial_Pressure_mmHg'].mean():.1f} mmHg")
            with st.expander("How are the additional blood pressure measures calculated?"):
                st.markdown(
                    "- **Pulse pressure:** systolic BP − diastolic BP.\n"
                    "- **Estimated mean arterial pressure (MAP):** diastolic BP + (pulse pressure ÷ 3).\n\n"
                    "These are derived descriptive features for population-level exploration, not diagnostic thresholds. "
                    "The MAP formula is an approximation and should be interpreted cautiously."
                )

            st.subheader("Hypertension overview")
            left, right = st.columns(2)

            status_counts = filtered["Hypertension"].value_counts().rename_axis("Status").reset_index(name="Records")
            with left:
                fig = px.pie(
                    status_counts, names="Status", values="Records", hole=0.48,
                    title="Recorded hypertension status",
                )
                st.plotly_chart(fig, use_container_width=True)

            bp_order = ["Normal", "Elevated", "Stage 1 Hypertension", "Stage 2 Hypertension"]
            bp_counts = filtered["BP_Category"].value_counts().reindex(bp_order, fill_value=0).rename_axis("Category").reset_index(name="Records")
            with right:
                fig = px.bar(
                    bp_counts, x="Category", y="Records", color="Category",
                    title="Blood pressure category distribution",
                )
                fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Number of records")
                st.plotly_chart(fig, use_container_width=True)

            st.subheader("Hypertension proportion across age groups")
            age_rate = (
                filtered.groupby("Age_Group", observed=False)
                .agg(Records=("Hypertension", "size"),
                     Hypertension_records=("Hypertension", lambda s: (s == "Yes").sum()))
                .reset_index()
            )
            age_rate["Hypertension proportion (%)"] = age_rate["Hypertension_records"] / age_rate["Records"] * 100
            age_order = ["18-30", "31-40", "41-50", "51-60", "60+"]
            age_rate["Age_Group"] = pd.Categorical(age_rate["Age_Group"], categories=age_order, ordered=True)
            age_rate = age_rate.sort_values("Age_Group")
            fig = px.bar(
                age_rate, x="Age_Group", y="Hypertension proportion (%)",
                hover_data=["Records", "Hypertension_records"],
                title="Hypertension proportion by age group",
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Age-group composition by hypertension status")
            age_status = filtered.groupby(["Age_Group", "Hypertension"], observed=False).size().reset_index(name="Records")
            age_status["Within age group (%)"] = age_status["Records"] / age_status.groupby("Age_Group", observed=False)["Records"].transform("sum") * 100
            fig = px.bar(age_status, x="Age_Group", y="Within age group (%)", color="Hypertension",
                         barmode="stack", hover_data=["Records"],
                         title="Hypertension status composition within each age group")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Each age-group bar is scaled to 100%, making proportions easier to compare when group sizes differ.")

            st.subheader("Key figures in the current selection")
            highest_bp = filtered["BP_Category"].value_counts()
            most_common_bp = highest_bp.index[0] if len(highest_bp) else "N/A"
            st.write(f"- Most common blood pressure category: **{most_common_bp}**.")
            st.write(f"- Average BMI: **{filtered['BMI'].mean():.1f}**.")
            st.write(f"- Average sleep duration: **{filtered['Sleep_Hours'].mean():.1f} hours**.")
            # Dynamic observations based on the same filtered records shown in the charts.
            age_insights = age_rate.dropna(subset=["Hypertension proportion (%)"])
            age_insights = age_insights[age_insights["Records"] > 0]
            highest_age = age_insights.sort_values("Hypertension proportion (%)", ascending=False).iloc[0] if not age_insights.empty else None
            top_bp_count = int(highest_bp.iloc[0]) if len(highest_bp) else 0
            overview_insights = [
                f"Hypertension is recorded for **{htn_rate:.1f}%** of the currently filtered records ({htn_count:,} out of {total:,}).",
                f"**{most_common_bp}** is the most frequently recorded blood pressure category, representing {top_bp_count:,} records ({top_bp_count / total * 100:.1f}%).",
                f"The mean BMI in this selection is **{filtered['BMI'].mean():.1f}**, while mean sleep duration is **{filtered['Sleep_Hours'].mean():.1f} hours**."
            ]
            if highest_age is not None:
                overview_insights.append(
                    f"The highest observed hypertension proportion among the displayed age groups is **{highest_age['Age_Group']}** "
                    f"at {highest_age['Hypertension proportion (%)']:.1f}% ({int(highest_age['Hypertension_records']):,} of {int(highest_age['Records']):,} records)."
                )
            show_insights(
                "Observations and inferences",
                overview_insights,
                "These statements describe patterns in the selected dataset only. Differences between groups do not establish causation or individual risk."
            )


    with data_quality_subtab:
            st.subheader("Explore the filtered records")
            st.write("Use the table controls to sort and inspect records. Download the filtered data for further analysis.")
            visible_columns = st.multiselect(
                "Columns to display",
                df.columns.tolist(),
                default=df.columns.tolist(),
            )
            if visible_columns:
                st.dataframe(filtered[visible_columns], use_container_width=True, hide_index=True)
            else:
                st.warning("Choose at least one column to display.")

            st.download_button(
                "⬇️ Download filtered data as CSV",
                data=filtered.to_csv(index=False).encode("utf-8"),
                file_name="hypertension_filtered_data.csv",
                mime="text/csv",
            )

            st.subheader("Data preparation and quality notes")
            st.info(
                "This application is loading the supplied cleaned CSV. It can report the quality of the file "
                "currently loaded, but it cannot independently verify how many records were removed or "
                "which imputation/encoding decisions were made earlier. Document those historical decisions "
                "from your Task 2 preprocessing notebook rather than inferring them here."
            )

            st.subheader("Dataset profile")
            p1, p2, p3 = st.columns(3)
            p1.metric("Rows in source data", f"{len(df):,}")
            p2.metric("Columns", f"{df.shape[1]}")
            p3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")

            missing = df.isna().sum().rename("Missing values").reset_index().rename(columns={"index": "Column"})
            st.dataframe(missing, use_container_width=True, hide_index=True)
            missing_plot = missing[missing["Missing values"] > 0].sort_values("Missing values", ascending=True)
            if not missing_plot.empty:
                fig = px.bar(missing_plot, x="Missing values", y="Column", orientation="h",
                             title="Missing values by column")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.success("No missing values were detected in the supplied dataset.")

            missing_by_column = df.isna().sum().sort_values(ascending=False)
            highest_missing_column = missing_by_column.index[0]
            highest_missing_count = int(missing_by_column.iloc[0])
            duplicate_count = int(df.duplicated().sum())
            data_insights = [
                f"The source dataset contains **{len(df):,} rows and {df.shape[1]} columns**; the current filters retain **{len(filtered):,} rows** ({len(filtered) / len(df) * 100:.1f}%).",
                f"There are **{int(df.isna().sum().sum()):,} missing cells** across the source dataset. **{highest_missing_column}** has the largest column-level missing count ({highest_missing_count:,}).",
                f"The source dataset contains **{duplicate_count:,} exact duplicate rows** based on all columns."
            ]
            show_insights(
                "Observations and inferences",
                data_insights,
                "Missing values and duplicate rows are reported as found in the supplied CSV; this dashboard does not automatically remove or impute them."
            )

            st.download_button(
                "Download complete source data",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="hypertension_dataset.csv",
                mime="text/csv",
            )




with interactive_tab:
    lifestyle_subtab, clinical_subtab, advanced_subtab = st.tabs(
        ["Lifestyle and demographics", "Clinical measurements", "Advanced visualisations"]
    )
    with lifestyle_subtab:
            st.subheader("Lifestyle and demographic patterns")
            factor = st.selectbox(
                "Compare hypertension proportion by",
                ["Gender", "Age_Group", "BMI_Category", "Salt_Intake", "Physical_Activity",
                 "Alcohol_Consumption", "Smoking_Status", "Stress_Level", "Family_History_HTN"],
                index=3,
            )
            grouped = (
                filtered.groupby(factor, dropna=False)
                .agg(Records=("Hypertension", "size"),
                     Hypertension_records=("Hypertension", lambda s: (s == "Yes").sum()))
                .reset_index()
            )
            grouped["Hypertension proportion (%)"] = grouped["Hypertension_records"] / grouped["Records"] * 100
            grouped = grouped.sort_values("Hypertension proportion (%)", ascending=False)
            fig = px.bar(
                grouped, x=factor, y="Hypertension proportion (%)",
                color="Hypertension proportion (%)",
                hover_data=["Records", "Hypertension_records"],
                title=f"Hypertension proportion by {factor.replace('_', ' ')}",
            )
            fig.update_layout(xaxis_title=factor.replace("_", " "), coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Hypertension status composition across lifestyle groups")
            composition_factor = st.selectbox(
                "Lifestyle factor for composition chart",
                ["Salt_Intake", "Physical_Activity", "Smoking_Status", "Stress_Level", "Alcohol_Consumption", "Family_History_HTN"],
                key="composition_factor",
            )
            composition = filtered.groupby([composition_factor, "Hypertension"], dropna=False).size().reset_index(name="Records")
            composition["Percentage within group"] = composition["Records"] / composition.groupby(composition_factor)["Records"].transform("sum") * 100
            fig = px.bar(composition, x=composition_factor, y="Percentage within group",
                         color="Hypertension", barmode="stack", hover_data=["Records"],
                         title=f"Hypertension status within each {composition_factor.replace('_', ' ').lower()} group")
            fig.update_layout(xaxis_title=composition_factor.replace("_", " "))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Bars are normalised to 100% within each group. Check hover counts before comparing small groups.")

            st.subheader("Lifestyle category counts")
            count_factor = st.selectbox(
                "Show record counts for",
                ["Salt_Intake", "Physical_Activity", "Alcohol_Consumption",
                 "Smoking_Status", "Stress_Level"],
            )
            counts = filtered[count_factor].value_counts().rename_axis("Category").reset_index(name="Records")
            fig = px.bar(counts, x="Category", y="Records", title=f"Records by {count_factor.replace('_', ' ')}")
            st.plotly_chart(fig, use_container_width=True)

            st.divider()
            st.subheader("Clinical group comparison")
            st.write("Compare two categories from the currently filtered population.")
            compare_factor = st.selectbox(
                "Group patients by",
                ["Age_Group", "Gender", "Salt_Intake", "Physical_Activity", "Smoking_Status",
                 "Stress_Level", "BMI_Category", "Family_History_HTN"],
                key="clinical_compare_factor",
            )
            compare_groups = sorted(filtered[compare_factor].dropna().unique().tolist())
            if len(compare_groups) >= 2:
                compare_left, compare_right = st.columns(2)
                with compare_left:
                    group_a = st.selectbox("First group", compare_groups, index=0, key="compare_group_a")
                with compare_right:
                    group_b = st.selectbox("Second group", compare_groups, index=1, key="compare_group_b")

                comparison_rows = []
                for group_name in [group_a, group_b]:
                    subset = filtered[filtered[compare_factor] == group_name]
                    comparison_rows.append({
                        "Group": group_name,
                        "Patients (n)": len(subset),
                        "Hypertension (%)": (subset["Hypertension"].eq("Yes").mean() * 100),
                        "Mean systolic BP": subset["Systolic_BP_mmHg"].mean(),
                        "Mean diastolic BP": subset["Diastolic_BP_mmHg"].mean(),
                        "Mean BMI": subset["BMI"].mean(),
                        "Mean age": subset["Age"].mean(),
                    })
                comparison_df = pd.DataFrame(comparison_rows)
                st.dataframe(
                    comparison_df.style.format({
                        "Hypertension (%)": "{:.1f}%", "Mean systolic BP": "{:.1f}",
                        "Mean diastolic BP": "{:.1f}", "Mean BMI": "{:.1f}", "Mean age": "{:.1f}",
                    }), use_container_width=True, hide_index=True
                )
                if group_a == group_b:
                    st.info("Choose two different groups to compare their differences.")
                else:
                    a_row, b_row = comparison_rows
                    diff = a_row["Hypertension (%)"] - b_row["Hypertension (%)"]
                    st.markdown(
                        f"Observed hypertension proportion difference (**{group_a} − {group_b}**): "
                        f"**{diff:+.1f} percentage points**."
                    )
                    if min(a_row["Patients (n)"], b_row["Patients (n)"]) < 30:
                        st.warning("At least one comparison group contains fewer than 30 records. Treat the comparison as exploratory and interpret cautiously.")
            else:
                st.info("At least two groups are required for a comparison. Broaden the sidebar filters.")

            st.info(
                "A higher proportion in one group is an observed pattern in this dataset. "
                "It should not be interpreted as evidence that the factor caused hypertension."
            )

            # Summarise the factor currently selected in the comparison chart.
            lifestyle_insights = []
            if not grouped.empty:
                highest_group = grouped.iloc[0]
                lowest_group = grouped.sort_values("Hypertension proportion (%)").iloc[0]
                lifestyle_insights.append(
                    f"For **{factor.replace('_', ' ')}**, **{highest_group[factor]}** has the highest observed hypertension proportion "
                    f"({highest_group['Hypertension proportion (%)']:.1f}%, n={int(highest_group['Records']):,})."
                )
                lifestyle_insights.append(
                    f"**{lowest_group[factor]}** has the lowest observed proportion "
                    f"({lowest_group['Hypertension proportion (%)']:.1f}%, n={int(lowest_group['Records']):,})."
                )
                lifestyle_insights.append(
                    f"The difference between these group proportions is "
                    f"{highest_group['Hypertension proportion (%)'] - lowest_group['Hypertension proportion (%)']:.1f} percentage points."
                )
            if not counts.empty:
                most_common = counts.iloc[0]
                lifestyle_insights.append(
                    f"In the separate **{count_factor.replace('_', ' ')}** count chart, **{most_common['Category']}** is the most common category ({int(most_common['Records']):,} records)."
                )
            show_insights(
                "Observations and inferences",
                lifestyle_insights,
                "These are unadjusted comparisons. Group sizes and other characteristics may differ, so the results should not be interpreted as causal effects."
            )


    with clinical_subtab:
            st.subheader("Blood pressure and clinical measurements")
            left, right = st.columns(2)
            with left:
                fig = px.histogram(
                    filtered, x="Systolic_BP_mmHg", nbins=30,
                    title="Systolic blood pressure distribution",
                    labels={"Systolic_BP_mmHg": "Systolic BP (mmHg)"},
                )
                st.plotly_chart(fig, use_container_width=True)
            with right:
                fig = px.histogram(
                    filtered, x="Diastolic_BP_mmHg", nbins=30,
                    title="Diastolic blood pressure distribution",
                    labels={"Diastolic_BP_mmHg": "Diastolic BP (mmHg)"},
                )
                st.plotly_chart(fig, use_container_width=True)

            x_metric = st.selectbox("X-axis measurement", ["Age", "BMI", "Waist_Circumference_cm", "Sleep_Hours", "Fasting_Glucose_mg_dL", "Cholesterol_mg_dL"])
            y_metric = st.selectbox("Y-axis measurement", ["Systolic_BP_mmHg", "Diastolic_BP_mmHg", "BMI", "Fasting_Glucose_mg_dL"], index=0)
            fig = px.scatter(
                filtered, x=x_metric, y=y_metric, color="Hypertension",
                hover_data=["Age", "Gender", "BP_Category"],
                opacity=0.65, title=f"{y_metric.replace('_', ' ')} vs {x_metric.replace('_', ' ')}",
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Compare clinical measurements by hypertension status")
            box_metric = st.selectbox(
                "Clinical measurement",
                ["BMI", "Waist_Circumference_cm", "Fasting_Glucose_mg_dL", "Cholesterol_mg_dL",
                 "Creatinine_mg_dL", "Sleep_Hours", "Systolic_BP_mmHg", "Diastolic_BP_mmHg"],
                key="box_metric",
            )
            fig = px.box(filtered, x="Hypertension", y=box_metric, color="Hypertension", points="outliers",
                         title=f"{box_metric.replace('_', ' ')} distribution by hypertension status")
            fig.update_layout(xaxis_title="Recorded hypertension status", yaxis_title=box_metric.replace("_", " "))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("The box shows the median and interquartile range. Points beyond whiskers are potential statistical outliers, not necessarily errors.")

            fig = px.scatter(filtered, x="Systolic_BP_mmHg", y="Diastolic_BP_mmHg",
                             color="BP_Category", symbol="Hypertension", opacity=0.65,
                             hover_data=["Age", "BMI", "Gender"],
                             title="Systolic versus diastolic blood pressure")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("This plot shows how systolic and diastolic measurements vary together across recorded BP categories.")

            st.subheader("Correlation between numerical variables")
            corr = filtered[NUMERIC_COLUMNS].corr(numeric_only=True)
            fig = px.imshow(
                corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1, title="Pearson correlation matrix",
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Correlation measures linear association; it does not establish causation.")

            # Find the strongest absolute correlation with systolic blood pressure.
            systolic_corr = corr["Systolic_BP_mmHg"].drop(labels=["Systolic_BP_mmHg"], errors="ignore").dropna()
            clinical_insights = [
                f"Mean systolic blood pressure is **{filtered['Systolic_BP_mmHg'].mean():.1f} mmHg** and mean diastolic blood pressure is **{filtered['Diastolic_BP_mmHg'].mean():.1f} mmHg** in this selection.",
                f"The median BMI is **{filtered['BMI'].median():.1f}**, compared with a mean BMI of **{filtered['BMI'].mean():.1f}**."
            ]
            if not systolic_corr.empty:
                related_metric = systolic_corr.abs().idxmax()
                related_value = systolic_corr[related_metric]
                direction = "positive" if related_value > 0 else "negative" if related_value < 0 else "no linear"
                clinical_insights.append(
                    f"Among the displayed numerical variables, **{related_metric.replace('_', ' ')}** has the strongest correlation with systolic BP "
                    f"(Pearson r = {related_value:.2f}, a {direction} association)."
                )
            pair_corr = filtered[[x_metric, y_metric]].corr(numeric_only=True).iloc[0, 1] if x_metric != y_metric else 1.0
            clinical_insights.append(
                f"The selected scatter-plot variables (**{x_metric.replace('_', ' ')}** and **{y_metric.replace('_', ' ')}**) have a Pearson correlation of **{pair_corr:.2f}** in the filtered records."
            )
            show_insights(
                "Observations and inferences",
                clinical_insights,
                "Correlations describe linear relationships in this sample. They do not show that one measurement causes another and should not be used for diagnosis."
            )


    with advanced_subtab:
            st.header("Advanced interactive visualisations")
            st.write(
                "Explore the filtered records using hierarchical, compositional, distributional "
                "and relationship-based charts. Hover over chart elements for additional details."
            )

            sun_left, sun_right = st.columns(2)
            with sun_left:
                st.subheader("Interactive sunburst")
                sun_levels = st.multiselect(
                    "Sunburst hierarchy (choose 2–4 levels)",
                    ["Age_Group", "Gender", "BMI_Category", "Salt_Intake", "Physical_Activity",
                     "Smoking_Status", "Stress_Level", "Hypertension"],
                    default=["Age_Group", "Gender", "Hypertension"],
                    key="sunburst_levels",
                )
                if len(sun_levels) >= 2:
                    sun_data = filtered.groupby(sun_levels, dropna=False).size().reset_index(name="Records")
                    fig = px.sunburst(
                        sun_data, path=sun_levels, values="Records",
                        title="Hierarchical composition of the selected records",
                    )
                    fig.update_traces(hovertemplate="%{label}<br>Records: %{value:,}<br>Share of total: %{percentRoot:.1%}<extra></extra>")
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Select at least two hierarchy levels to display the sunburst.")

            with sun_right:
                st.subheader("Interactive pie / donut chart")
                pie_column = st.selectbox(
                    "Category for pie chart",
                    ["Hypertension", "BP_Category", "Gender", "Age_Group", "BMI_Category",
                     "Salt_Intake", "Physical_Activity", "Smoking_Status", "Stress_Level"],
                    key="advanced_pie_column",
                )
                pie_style = st.radio("Pie style", ["Donut", "Pie"], horizontal=True, key="advanced_pie_style")
                pie_data = filtered[pie_column].fillna("Missing").value_counts().rename_axis("Category").reset_index(name="Records")
                fig = px.pie(
                    pie_data, names="Category", values="Records",
                    hole=0.48 if pie_style == "Donut" else 0,
                    title=f"Distribution by {pie_column.replace('_', ' ')}",
                )
                fig.update_traces(textposition="inside", textinfo="percent+label",
                                  hovertemplate="%{label}<br>Records: %{value:,}<br>Share: %{percent}<extra></extra>")
                st.plotly_chart(fig, use_container_width=True)

            st.divider()
            st.subheader("Interactive treemap")
            tree_left, tree_right = st.columns(2)
            with tree_left:
                tree_levels = st.multiselect(
                    "Treemap hierarchy",
                    ["Age_Group", "Gender", "BMI_Category", "Salt_Intake", "Physical_Activity",
                     "Smoking_Status", "Stress_Level", "Hypertension", "BP_Category"],
                    default=["Salt_Intake", "Physical_Activity", "Hypertension"],
                    key="treemap_levels",
                )
            with tree_right:
                tree_measure = st.selectbox(
                    "Treemap colour",
                    ["Hypertension proportion (%)", "Number of records"],
                    key="treemap_measure",
                )
            if len(tree_levels) >= 2:
                tree_data = filtered.groupby(tree_levels, dropna=False).agg(
                    Records=("Hypertension", "size"),
                    Hypertension_records=("Hypertension", lambda x: (x == "Yes").sum()),
                ).reset_index()
                tree_data["Hypertension proportion (%)"] = (
                    tree_data["Hypertension_records"] / tree_data["Records"] * 100
                )
                fig = px.treemap(
                    tree_data, path=tree_levels, values="Records",
                    color=tree_measure,
                    color_continuous_scale="RdYlBu_r",
                    hover_data={"Records": True, "Hypertension_records": True,
                                "Hypertension proportion (%)": ":.1f"},
                    title="Treemap: group size and hypertension pattern",
                )
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Rectangle area represents the number of records. Colour represents the selected measure. Click a rectangle to drill down; use the chart's breadcrumb to move back.")
            else:
                st.info("Select at least two hierarchy levels to display the treemap.")

            st.divider()
            st.subheader("Heatmaps")
            heatmap_kind = st.radio(
                "Choose heatmap",
                ["Numerical correlation", "Hypertension proportion by two categories"],
                horizontal=True,
                key="advanced_heatmap_kind",
            )
            if heatmap_kind == "Numerical correlation":
                heat_columns = st.multiselect(
                    "Numerical variables",
                    ANALYSIS_NUMERIC_COLUMNS,
                    default=["Age", "BMI", "Sleep_Hours", "Fasting_Glucose_mg_dL",
                             "Cholesterol_mg_dL", "Systolic_BP_mmHg", "Diastolic_BP_mmHg"],
                    key="advanced_corr_columns",
                )
                if len(heat_columns) >= 2:
                    corr_data = filtered[heat_columns].corr(numeric_only=True)
                    fig = px.imshow(
                        corr_data, text_auto=".2f", zmin=-1, zmax=1,
                        color_continuous_scale="RdBu_r", aspect="auto",
                        title="Pearson correlation heatmap",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Choose at least two numerical variables.")
            else:
                category_x = st.selectbox(
                    "Rows", ["Age_Group", "Gender", "BMI_Category", "Salt_Intake",
                             "Physical_Activity", "Smoking_Status", "Stress_Level"],
                    key="cat_heat_x",
                )
                category_y = st.selectbox(
                    "Columns", ["Gender", "Age_Group", "BMI_Category", "Salt_Intake",
                                "Physical_Activity", "Smoking_Status", "Stress_Level"],
                    index=1, key="cat_heat_y",
                )
                if category_x == category_y:
                    st.info("Choose two different categorical variables.")
                else:
                    cat_heat = filtered.pivot_table(
                        index=category_x, columns=category_y, values="Hypertension",
                        aggfunc=lambda x: (x == "Yes").mean() * 100,
                        observed=False,
                    )
                    fig = px.imshow(
                        cat_heat, text_auto=".1f", aspect="auto",
                        color_continuous_scale="YlOrRd",
                        labels={"color": "Hypertension (%)"},
                        title=f"Hypertension proportion: {category_x.replace('_', ' ')} vs {category_y.replace('_', ' ')}",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption("Each cell shows the percentage of records labelled 'Yes' in that category combination. Interpret small groups cautiously.")

            st.divider()
            st.subheader("Line plots and age-based trends")
            line_metric = st.selectbox(
                "Measurement to plot",
                ["Systolic_BP_mmHg", "Diastolic_BP_mmHg", "BMI", "Fasting_Glucose_mg_dL",
                 "Cholesterol_mg_dL", "Sleep_Hours", "Waist_Circumference_cm"],
                key="age_line_metric",
            )
            line_group = st.selectbox(
                "Split line by",
                ["Overall", "Hypertension", "Gender"],
                key="age_line_group",
            )
            age_trend = filtered.copy()
            age_trend["Age band"] = pd.cut(
                age_trend["Age"],
                bins=[0, 20, 30, 40, 50, 60, 70, 80, 120],
                labels=["≤20", "21–30", "31–40", "41–50", "51–60", "61–70", "71–80", "80+"],
                include_lowest=True,
            )
            group_keys = ["Age band"] if line_group == "Overall" else ["Age band", line_group]
            trend = age_trend.groupby(group_keys, observed=False)[line_metric].agg(["mean", "count"]).reset_index()
            color_key = None if line_group == "Overall" else line_group
            fig = px.line(
                trend, x="Age band", y="mean", color=color_key, markers=True,
                hover_data={"count": True, "mean": ":.2f"},
                title=f"Mean {line_metric.replace('_', ' ')} across age bands",
                labels={"mean": f"Mean {line_metric.replace('_', ' ')}", "Age band": "Age band"},
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption("This is an age-group trend, not a time-series chart. The dataset has no date or timestamp field, so chronological change over time cannot be measured.")

            st.divider()
            st.subheader("Box plot comparison")
            box_variable = st.selectbox(
                "Numerical variable",
                ANALYSIS_NUMERIC_COLUMNS,
                index=1,
                key="advanced_box_variable",
            )
            box_group = st.selectbox(
                "Compare groups by",
                ["Hypertension", "BP_Category", "Gender", "Age_Group", "BMI_Category",
                 "Salt_Intake", "Physical_Activity", "Smoking_Status", "Stress_Level"],
                key="advanced_box_group",
            )
            fig = px.box(
                filtered, x=box_group, y=box_variable, color=box_group,
                points="outliers", notched=False,
                title=f"{box_variable.replace('_', ' ')} distribution by {box_group.replace('_', ' ')}",
            )
            fig.update_layout(showlegend=False, xaxis_title=box_group.replace("_", " "),
                              yaxis_title=box_variable.replace("_", " "))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Compare medians, interquartile ranges and potential outliers. Outlying observations are not automatically data errors.")

            st.divider()
            st.subheader("Interactive scatter plot")
            scatter_x = st.selectbox("X-axis", ANALYSIS_NUMERIC_COLUMNS, index=0, key="advanced_scatter_x")
            scatter_y = st.selectbox("Y-axis", ANALYSIS_NUMERIC_COLUMNS, index=7, key="advanced_scatter_y")
            scatter_color = st.selectbox(
                "Colour points by",
                ["Hypertension", "BP_Category", "Gender", "BMI_Category", "Salt_Intake"],
                key="advanced_scatter_color",
            )
            if scatter_x == scatter_y:
                st.info("Choose different variables for the X-axis and Y-axis.")
            else:
                fig = px.scatter(
                    filtered, x=scatter_x, y=scatter_y, color=scatter_color,
                    hover_data=["Age", "Gender", "Hypertension", "BP_Category"],
                    opacity=0.65, title=f"{scatter_y.replace('_', ' ')} vs {scatter_x.replace('_', ' ')}",
                )
                st.plotly_chart(fig, use_container_width=True)

            st.subheader("Interactive observations and interpretations")
            insight_focus = st.selectbox(
                "Choose the visualisation to interpret",
                ["Sunburst hierarchy", "Pie chart", "Treemap", "Heatmap",
                 "Age-based line plot", "Box plot", "Scatter plot"],
                key="advanced_insight_focus",
            )

            dynamic_insights = []

            if insight_focus == "Sunburst hierarchy":
                if len(sun_levels) >= 2 and not sun_data.empty:
                    largest_path = sun_data.sort_values("Records", ascending=False).iloc[0]
                    path_text = " → ".join(str(largest_path[col]) for col in sun_levels)
                    dynamic_insights.append(
                        f"The largest combination in the selected hierarchy is **{path_text}**, "
                        f"with **{int(largest_path['Records']):,} records** "
                        f"({largest_path['Records'] / total * 100:.1f}% of the filtered dataset)."
                    )
                else:
                    dynamic_insights.append("Select at least two hierarchy levels to generate an observation.")

            elif insight_focus == "Pie chart":
                if not pie_data.empty:
                    top_slice = pie_data.iloc[0]
                    dynamic_insights.append(
                        f"**{top_slice['Category']}** is the largest category for **{pie_column.replace('_', ' ')}**, "
                        f"representing {top_slice['Records'] / total * 100:.1f}% of the filtered records "
                        f"({int(top_slice['Records']):,} records)."
                    )
                    dynamic_insights.append(
                        f"The chart contains **{len(pie_data)} categories**. Percentages describe composition, not disease risk."
                    )

            elif insight_focus == "Treemap":
                if len(tree_levels) >= 2 and not tree_data.empty:
                    largest_tile = tree_data.sort_values("Records", ascending=False).iloc[0]
                    tile_path = " → ".join(str(largest_tile[col]) for col in tree_levels)
                    dynamic_insights.append(
                        f"The largest treemap segment is **{tile_path}**, containing "
                        f"**{int(largest_tile['Records']):,} records**."
                    )
                    dynamic_insights.append(
                        f"Its observed hypertension proportion is **{largest_tile['Hypertension proportion (%)']:.1f}%**. "
                        "Rectangle size represents record count."
                    )
                else:
                    dynamic_insights.append("Select at least two hierarchy levels to generate a treemap interpretation.")

            elif insight_focus == "Heatmap":
                if heatmap_kind == "Numerical correlation" and len(heat_columns) >= 2:
                    pairs = []
                    for row_i, row_name in enumerate(corr_data.index):
                        for col_i, col_name in enumerate(corr_data.columns):
                            if col_i > row_i and pd.notna(corr_data.iloc[row_i, col_i]):
                                pairs.append((abs(corr_data.iloc[row_i, col_i]), row_name, col_name, corr_data.iloc[row_i, col_i]))
                    if pairs:
                        _, first, second, rval = max(pairs)
                        direction = "positive" if rval > 0 else "negative"
                        dynamic_insights.append(
                            f"The strongest selected numerical relationship is between **{first.replace('_', ' ')}** "
                            f"and **{second.replace('_', ' ')}** (Pearson r = {rval:.2f}), a {direction} linear association."
                        )
                    else:
                        dynamic_insights.append("There are not enough valid numerical pairs to interpret this heatmap.")
                elif heatmap_kind == "Hypertension proportion by two categories" and category_x != category_y:
                    stacked = cat_heat.stack().dropna()
                    if not stacked.empty:
                        max_pos, min_pos = stacked.idxmax(), stacked.idxmin()
                        dynamic_insights.append(
                            f"The highest observed hypertension proportion is **{cat_heat.loc[max_pos]:.1f}%** "
                            f"for **{max_pos[0]} / {max_pos[1]}**."
                        )
                        dynamic_insights.append(
                            f"The lowest observed proportion is **{cat_heat.loc[min_pos]:.1f}%** "
                            f"for **{min_pos[0]} / {min_pos[1]}**."
                        )
                    else:
                        dynamic_insights.append("The selected category combination has insufficient data.")
                else:
                    dynamic_insights.append("Choose valid heatmap variables to generate an interpretation.")

            elif insight_focus == "Age-based line plot":
                valid_trend = trend.dropna(subset=["mean"])
                if not valid_trend.empty:
                    highest_band = valid_trend.loc[valid_trend["mean"].idxmax()]
                    lowest_band = valid_trend.loc[valid_trend["mean"].idxmin()]
                    dynamic_insights.append(
                        f"The highest mean **{line_metric.replace('_', ' ')}** occurs in age band "
                        f"**{highest_band['Age band']}** ({highest_band['mean']:.2f})."
                    )
                    dynamic_insights.append(
                        f"The lowest mean occurs in age band **{lowest_band['Age band']}** "
                        f"({lowest_band['mean']:.2f})."
                    )
                    dynamic_insights.append(
                        f"The line is split by **{line_group.lower()}**. This is an age-band comparison, not a calendar time series."
                    )
                else:
                    dynamic_insights.append("There are insufficient non-missing measurements for this line plot.")

            elif insight_focus == "Box plot":
                box_summary = filtered.groupby(box_group, dropna=False)[box_variable].agg(["median", "count"]).dropna(subset=["median"])
                if not box_summary.empty:
                    high_group = box_summary["median"].idxmax()
                    low_group = box_summary["median"].idxmin()
                    dynamic_insights.append(
                        f"The highest median **{box_variable.replace('_', ' ')}** is in **{high_group}** "
                        f"({box_summary.loc[high_group, 'median']:.2f}, n={int(box_summary.loc[high_group, 'count']):,})."
                    )
                    dynamic_insights.append(
                        f"The lowest median is in **{low_group}** "
                        f"({box_summary.loc[low_group, 'median']:.2f}, n={int(box_summary.loc[low_group, 'count']):,})."
                    )
                    dynamic_insights.append("Compare the interquartile ranges and whiskers as well as the medians.")
                else:
                    dynamic_insights.append("There are insufficient valid measurements for this box plot.")

            elif insight_focus == "Scatter plot":
                scatter_subset = filtered[[scatter_x, scatter_y]].dropna()
                if len(scatter_subset) >= 2 and scatter_subset[scatter_x].nunique() > 1 and scatter_subset[scatter_y].nunique() > 1:
                    scatter_r = scatter_subset.corr(numeric_only=True).iloc[0, 1]
                    dynamic_insights.append(
                        f"**{scatter_x.replace('_', ' ')}** and **{scatter_y.replace('_', ' ')}** have a Pearson correlation "
                        f"of **{scatter_r:.2f}** across {len(scatter_subset):,} complete records."
                    )
                    dynamic_insights.append(
                        f"Points are coloured by **{scatter_color.replace('_', ' ')}**. Examine clusters and spread without assuming causation."
                    )
                else:
                    dynamic_insights.append("There are insufficient distinct, non-missing values to interpret this scatter plot.")

            for observation in dynamic_insights:
                st.markdown(f"- {observation}")

            st.caption(
                f"These observations update using the current sidebar filters ({total:,} records) "
                "and selected chart settings. They describe associations, not causes or individual medical risk."
            )

st.markdown("---")
st.caption(
    "Hypertension Data Explorer · Educational population-level exploration only. "
    "Not a diagnostic tool and not intended for individual treatment or healthcare decisions."
)
