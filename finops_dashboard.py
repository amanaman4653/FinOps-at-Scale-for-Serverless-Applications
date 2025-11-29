import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress

# ---------------------------------------------------
# STREAMLIT CONFIG
# ---------------------------------------------------
st.set_page_config(page_title="FinOps Dashboard", layout="wide")

# ---------------------------------------------------
# LOAD DATA (The Definitive Fix)
# ---------------------------------------------------
DATA_FILE = "Serverless_Data.csv"


@st.cache_data
def load_data():
    # Define the 10 correct column names for manual assignment
    COLUMN_NAMES = [
        "FunctionName", "Environment", "InvocationsPerMonth", "AvgDurationMs",
        "MemoryMB", "ColdStartRate", "ProvisionedConcurrency",
        "GBSeconds", "DataTransferGB", "CostUSD"
    ]

    # --- MANUAL PROCESSING FIX FOR MALFORMED CSV ---
    # 1. Read the data as a single column (due to malformed quoting in the CSV).
    # We skip the header row (index 0) since we provide the names manually.
    df_raw = pd.read_csv(DATA_FILE, header=None, skiprows=1, engine='python')

    # 2. Extract the single column, strip the outer quotes, and split by comma.
    data_series = df_raw.iloc[:, 0].astype(str).str.strip('"')
    df_split = data_series.str.split(',', expand=True)

    # 3. Assign the correct column names
    df_split.columns = COLUMN_NAMES
    df = df_split
    # --- END MANUAL FIX ---

    # Define the numeric columns list
    numeric_cols = [
        "InvocationsPerMonth", "AvgDurationMs", "MemoryMB",
        "ColdStartRate", "ProvisionedConcurrency",
        "GBSeconds", "DataTransferGB", "CostUSD"
    ]

    for col in numeric_cols:
        if col in df.columns:
            # Use errors='coerce' to turn non-numeric values into NaN
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Final cleanup: Filters out rows where CostUSD is missing (empty rows)
    df = df.dropna(subset=["CostUSD"])
    return df


try:
    df = load_data()
except FileNotFoundError:
    st.error(f"CSV file not found. Make sure {DATA_FILE} is in the same folder.")
    st.stop()
except Exception as e:
    st.error(f"An unexpected error occurred during final data preparation: {e}")
    st.stop()

# ---------------------------------------------------
# HEADER
# ---------------------------------------------------
st.title("💰 RetailNova FinOps at Scale")
st.markdown("Analyze serverless cost drivers and provide optimization recommendations across all 6 FinOps exercises.")
st.markdown("---")


# ---------------------------------------------------
# EXERCISE 1 — Top Cost Contributors
# ---------------------------------------------------
def exercise_1(df):
    # REMOVED "PARETO"
    st.header("1️⃣ Top Cost Contributors (80/20 Breakdown)")

    total_cost = df["CostUSD"].sum()
    st.metric("Total Monthly Serverless Spend", f"${total_cost:,.2f}")

    # Compute 80/20 breakdown
    df_top_cost = df.sort_values("CostUSD", ascending=False).reset_index(drop=True)
    df_top_cost["CumulativeCost"] = df_top_cost["CostUSD"].cumsum()
    df_top_cost["CumulativePercent"] = df_top_cost["CumulativeCost"] / total_cost

    # Identify 80% threshold
    above_threshold = df_top_cost[df_top_cost["CumulativePercent"] >= 0.80]
    if above_threshold.empty:
        st.warning("No cost data available.")
        return

    top_count = above_threshold.index[0] + 1
    top_df = df_top_cost.head(top_count)

    st.subheader(f"Top {top_count} Functions Contributing to ~80% of Spend")
    last_percent = top_df["CumulativePercent"].iloc[-1] * 100

    st.write(
        f"These functions contribute approximately **{last_percent:.2f}%** "
        f"of the total monthly serverless spend. Focus optimization efforts here."
    )

    st.dataframe(
        top_df[["FunctionName", "Environment", "CostUSD", "CumulativePercent"]]
        .style.format({"CostUSD": "${:,.2f}", "CumulativePercent": "{:.2%}"})
    )

    # Plot cost vs invocation frequency
    st.subheader("Cost vs Invocation Frequency")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(df["InvocationsPerMonth"] / 1e6, df["CostUSD"], s=60, edgecolors="black")
    ax.set_xlabel("Invocations Per Month (Millions)")
    ax.set_ylabel("Cost (USD)")
    ax.set_title("Cost vs Invocation Frequency")
    st.pyplot(fig)


# ---------------------------------------------------
# EXERCISE 2 — Memory Right-Sizing
# ---------------------------------------------------
def exercise_2(df):
    st.header("2️⃣ Memory Right-Sizing")

    # FIX: Lower memory threshold to 512MB to capture candidates (High Memory >= 512MB, Low Duration <= 200ms)
    filtered = df[(df["MemoryMB"] >= 512) & (df["AvgDurationMs"] <= 200)]

    st.write(
        "Functions with **High Memory** ($\ge 512$MB) but **Low Duration** ($\le 200$ms) are prime candidates for right-sizing (Over-provisioned memory).")

    if filtered.empty:
        st.info("No right-sizing candidates found.")
        return

    GBSEC_PRICE = 0.92
    filtered = filtered.copy()
    # Predict cost impact of lowering memory by 50%
    filtered["PotentialSavingsUSD"] = (filtered["GBSeconds"] / 2) * GBSEC_PRICE

    st.dataframe(
        filtered[["FunctionName", "Environment", "AvgDurationMs",
                  "MemoryMB", "CostUSD", "PotentialSavingsUSD"]]
        .style.format({
            "AvgDurationMs": "{:,.0f}",
            "MemoryMB": "{:,.0f}",
            "CostUSD": "${:,.2f}",
            "PotentialSavingsUSD": "${:,.2f}"
        })
    )

    st.success(
        f"Estimated savings if memory is reduced by 50%: "
        f"**${filtered['PotentialSavingsUSD'].sum():,.2f}** per month."
    )


# ---------------------------------------------------
# EXERCISE 3 — Provisioned Concurrency Optimization
# ---------------------------------------------------
def exercise_3(df):
    st.header("3️⃣ Provisioned Concurrency Optimization")

    # FIX: Use np.isclose(0.0) for reliable comparison of ColdStartRate effectively being zero (PC Misuse).
    filtered = df[(df["ProvisionedConcurrency"] > 0) & np.isclose(df["ColdStartRate"], 0.0)]

    st.write("PC enabled + 0% cold starts = unnecessary fixed cost (Provisioned Concurrency misuse).")

    if filtered.empty:
        st.info("No PC misuse found.")
        return

    st.dataframe(
        filtered[["FunctionName", "Environment", "ProvisionedConcurrency",
                  "MemoryMB", "ColdStartRate", "CostUSD"]]
        .style.format({"ColdStartRate": "{:.2%}", "CostUSD": "${:,.2f}"})
    )

    st.warning(
        "Recommendation: Reduce or remove **Provisioned Concurrency** for these functions to eliminate fixed costs.")


# ---------------------------------------------------
# EXERCISE 4 — Low-Value Workloads
# ---------------------------------------------------
def exercise_4(df):
    st.header("4️⃣ Low-Value / Underutilized Workloads")

    total_inv = df["InvocationsPerMonth"].sum()
    inv_threshold = total_inv * 0.01

    st.write(f"1% invocation threshold (for low-value): **{inv_threshold:,.0f}** calls")

    # Filter: < 1% of total invocations, but high cost ($10 threshold) and not dev
    filtered = df[
        (df["InvocationsPerMonth"] < inv_threshold)
        & (df["CostUSD"] > 10)
        & (df["Environment"] != "development")
        ]

    if filtered.empty:
        st.info("No high-cost, low-value workloads found.")
        return

    filtered = filtered.copy()
    filtered["PercentInv"] = filtered["InvocationsPerMonth"] / total_inv

    st.dataframe(
        filtered[["FunctionName", "Environment", "InvocationsPerMonth",
                  "PercentInv", "AvgDurationMs", "MemoryMB", "CostUSD"]]
        .style.format({
            "InvocationsPerMonth": "{:,.0f}",
            "PercentInv": "{:.4%}",
            "AvgDurationMs": "{:,.0f}",
            "CostUSD": "${:,.2f}"
        })
    )
    st.info(
        "Recommendation: Investigate decommissioning or re-platforming these workloads (Redundant dev/staging functions).")


# ---------------------------------------------------
# EXERCISE 5 — Cost Forecasting Model
# ---------------------------------------------------
def exercise_5(df):
    st.header("5️⃣ Cost Forecasting Model")

    # Assignment-derived coefficients
    B0 = 1.72
    B1 = 1.15e-05
    B2 = 0.92
    B3 = 0.24

    # Cost model equation
    st.latex(r"""
        \text{CostUSD} \approx 1.72
        + 1.15 \times 10^{-5} \cdot \text{Invocations}
        + 0.92 \cdot \text{GBSeconds}
        + 0.24 \cdot \text{DataTransferGB}
    """)

    st.table(pd.DataFrame({
        "Variable": ["Intercept", "Invocations", "GBSeconds (Compute)", "DataTransferGB (Egress)"],
        "Coefficient": [B0, B1, B2, B3],
        "Meaning": [
            "Base cost estimate (Fixed cost or residual error)",
            f"${B1 * 1_000_000:.2f} per 1M invocations",
            f"${B2:.2f} per GB-second of compute usage",
            f"${B3:.2f} per GB of data egress charge"
        ]
    }))


# ---------------------------------------------------
# EXERCISE 6 — Containerization Candidates
# ---------------------------------------------------
def exercise_6(df):
    st.header("6️⃣ Containerization Candidates")

    total_inv = df["InvocationsPerMonth"].sum()
    inv_threshold = total_inv * 0.01

    # Filter criteria for containers: Long-running (>3s), High memory (>2GB), Low invocation frequency
    candidates = df[
        (df["AvgDurationMs"] > 3000)
        & (df["MemoryMB"] >= 2048)
        & (df["InvocationsPerMonth"] < inv_threshold)
        ]

    st.write(
        "Workloads that are **Long-running** (>3s), **High memory** (>2GB), and **Low frequency** are better suited for containers to reduce GB-second usage dramatically.")

    if candidates.empty:
        st.info("No strong containerization candidates found.")
        return

    st.dataframe(
        candidates[["FunctionName", "Environment", "InvocationsPerMonth",
                    "AvgDurationMs", "MemoryMB", "GBSeconds", "CostUSD"]]
        .style.format({
            "InvocationsPerMonth": "{:,.0f}",
            "AvgDurationMs": "{:,.0f}",
            "MemoryMB": "{:,.0f}",
            "CostUSD": "${:,.2f}"
        })
    )

    st.success(
        "Recommendation: Migrate these long-running ETL functions to services like AWS Fargate/ECS or GCP Cloud Run (Long-running workloads better suited for containers).")


# ---------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------
page = st.sidebar.radio(
    "Navigate",
    [
        "1: Top Cost Breakdown",  # Renamed
        "2: Memory Right-Sizing",
        "3: PC Optimization",
        "4: Low-Value Workloads",
        "5: Cost Forecasting",
        "6: Container Candidates",
    ]
)

if page == "1: Top Cost Breakdown":  # Renamed
    exercise_1(df)
elif page == "2: Memory Right-Sizing":
    exercise_2(df)
elif page == "3: PC Optimization":
    exercise_3(df)
elif page == "4: Low-Value Workloads":
    exercise_4(df)
elif page == "5: Cost Forecasting":
    exercise_5(df)
elif page == "6: Container Candidates":
    exercise_6(df)