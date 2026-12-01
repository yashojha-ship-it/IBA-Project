import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

st.set_page_config(page_title="Wine Quality Analytics Dashboard", layout="wide")

# ==============================================================================
# 1. HEADING & DATASET OVERVIEW
# ==============================================================================
st.title("🍷 Wine Quality Optimization — Business Analytics Dashboard")
st.markdown("""
* **Dataset:** UCI White Wine Quality (`winequality-white.csv`) — 4,898 physicochemical lab tests across 11 chemical attributes and a sensory quality rating (0–10).
* **What it is about:** Links measurable lab chemistry (alcohol, acidity, residual sugar, chlorides, sulfur dioxide, pH) to human sensory quality scores.
* **Why we used it:** 100% numeric with zero missing values; ideal for turning subjective wine tasting into an objective, repeatable quality-control system before bottling.
""")
st.markdown("---")

# Load & Audit Data
df_raw = pd.read_csv("winequality-white.csv", sep=";")
df_raw.columns = [c.replace(" ", "_") for c in df_raw.columns]
dup_count = int(df_raw.duplicated().sum())
df = df_raw.drop_duplicates().reset_index(drop=True)
df["is_premium"] = (df["quality"] >= 7).astype(int)

# ==============================================================================
# 2. FOUR TYPES OF ANALYTICS
# ==============================================================================

# ------------------------------------------------------------------------------
# SUB-HEADER 1: DESCRIPTIVE ANALYTICS
# ------------------------------------------------------------------------------
st.header("1. Descriptive Analytics: What Happened?")
st.markdown("""
* **What is calculated:** Data quality audit (missing values & duplicates), central tendency (Mean, Median), spread (SD, IQR, Coefficient of Variation `CV%`), and class proportions (`is_premium`: quality ≥ 7).
* **Key values found:** `3,961` unique wine batches (`937` exact duplicates removed, `0` missing values). Only **20.8%** reach Premium status (`79.2%` Standard). `residual_sugar` shows the widest relative spread (**CV = 82.2%**, Mean `5.92` vs. Median `4.70`).
* **Business interpretation:** High-grade batches are scarce (~1 in 5), and right-skewed sugar levels confirm the winery produces both dry table wines and a smaller tail of sweet dessert wines.
""")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Unique Batches", f"{len(df):,}")
c2.metric("Duplicates Removed", f"{dup_count}")
c3.metric("Premium Share (≥7)", f"{df['is_premium'].mean():.1%}")
c4.metric("Avg Alcohol %", f"{df['alcohol'].mean():.2f}%")

col_d1, col_d2 = st.columns([1.2, 1])
with col_d1:
    desc = df[["alcohol", "volatile_acidity", "residual_sugar", "chlorides", "pH", "quality"]].describe().T[["mean", "50%", "std"]]
    desc["IQR"] = df[["alcohol", "volatile_acidity", "residual_sugar", "chlorides", "pH", "quality"]].quantile(0.75) - df[["alcohol", "volatile_acidity", "residual_sugar", "chlorides", "pH", "quality"]].quantile(0.25)
    desc["CV (%)"] = (desc["std"] / desc["mean"]) * 100
    st.dataframe(desc.round(3), use_container_width=True)

with col_d2:
    fig1, ax1 = plt.subplots(1, 2, figsize=(9, 3.8))
    sns.countplot(x="quality", data=df, ax=ax1[0], palette="Blues_d")
    ax1[0].set_title("Quality Score Distribution")
    sns.boxplot(x="is_premium", y="alcohol", data=df, ax=ax1[1], palette="Set2")
    ax1[1].set_title("Alcohol %: Standard (0) vs Premium (1)")
    plt.tight_layout()
    st.pyplot(fig1)

st.markdown("---")

# ------------------------------------------------------------------------------
# SUB-HEADER 2: DIAGNOSTIC ANALYTICS
# ------------------------------------------------------------------------------
st.header("2. Diagnostic Analytics: Why Did It Happen?")
st.markdown("""
* **What is calculated:** Contingency table (`pd.crosstab`) of alcohol tiers vs. premium rate, OLS explanatory regression (`quality ~ alcohol + volatile_acidity`), and K-Means clustering (`k=3`) to uncover natural wine profiles.
* **Key values found:** High-alcohol batches hit Premium quality **41.8%** of the time vs. just **5.0%** for low-alcohol batches. OLS ($R^2 = 0.259$, $p < 0.001$) shows `+1%` alcohol adds **`+0.346`** quality points, while `+1 g/dm³` volatile acidity drops quality by **`-1.833`** points. K-Means Cluster 1 (dry, high-alcohol) achieves a **30.6%** premium rate.
* **Business interpretation:** Elevated alcohol and low volatile acidity (avoiding vinegar spoilage) strongly associate with top ratings—though association does not prove causation without controlled fermentation trials.
""")

col_g1, col_g2 = st.columns(2)
with col_g1:
    df["alcohol_tier"] = pd.qcut(df["alcohol"], q=3, labels=["Low", "Medium", "High"])
    st.markdown("**Contingency Table: Alcohol Tier vs. Premium Rate**")
    st.dataframe(pd.crosstab(df["alcohol_tier"], df["is_premium"], normalize="index").round(3), use_container_width=True)

    ols = smf.ols("quality ~ alcohol + volatile_acidity", data=df).fit()
    st.markdown(f"**OLS Regression Coefficients ($R^2 = {ols.rsquared:.3f}$)**")
    st.dataframe(ols.summary2().tables[1][["Coef.", "Std.Err.", "t", "P>|t|"]].round(4), use_container_width=True)

with col_g2:
    feats = ["alcohol", "volatile_acidity", "residual_sugar", "chlorides", "pH"]
    df["cluster"] = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(StandardScaler().fit_transform(df[feats]))
    cluster_summary = df.groupby("cluster")[feats + ["is_premium"]].mean().round(3)
    st.markdown("**K-Means Segmentation: 3 Chemical Wine Profiles**")
    st.dataframe(cluster_summary, use_container_width=True)

    fig2, ax2 = plt.subplots(figsize=(6, 2.6))
    sns.barplot(x=cluster_summary.index, y=cluster_summary["is_premium"], palette="viridis", ax=ax2)
    ax2.set_title("Premium Wine Rate by K-Means Cluster")
    ax2.set_xlabel("Cluster ID")
    ax2.set_ylabel("Premium Share")
    plt.tight_layout()
    st.pyplot(fig2)

st.markdown("---")

# ------------------------------------------------------------------------------
# SUB-HEADER 3: PREDICTIVE ANALYTICS
# ------------------------------------------------------------------------------
st.header("3. Predictive Analytics: What Might Happen?")
st.markdown("""
* **What is calculated:** Stratified 80/20 train-test split (`793` unseen test batches) with leak-free scaling (`fit` on train only), comparing **Logistic Regression** (probability estimation) against a **Decision Tree (`max_depth=3`)**.
* **Key values found:** At the default `0.50` cutoff, Logistic Regression achieves **82.5% Accuracy**, **63.8% Precision**, and **36.4% Recall** (`TP=60, FP=34, FN=105, TN=594`), outperforming the Decision Tree (`81.1%` Accuracy, `56.9%` Precision).
* **Business interpretation:** Chemical lab tests reliably flag standard batches (`594` True Negatives) and identify premium candidates before expensive sensory panels or premium bottling commitments.
""")

X = df.drop(columns=["quality", "is_premium", "alcohol_tier", "cluster"])
y = df["is_premium"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

log_model = LogisticRegression(random_state=42, max_iter=1000).fit(X_train_sc, y_train)
y_prob = log_model.predict_proba(X_test_sc)[:, 1]
y_pred_log = (y_prob >= 0.50).astype(int)

tree_model = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)
y_pred_tree = tree_model.predict(X_test)

col_p1, col_p2, col_p3 = st.columns([1, 1, 1.2])
with col_p1:
    st.markdown("**Logistic Regression (Test Set)**")
    st.metric("Accuracy", f"{accuracy_score(y_test, y_pred_log):.1%}")
    st.write(f"Precision: **{precision_score(y_test, y_pred_log):.3f}** | Recall: **{recall_score(y_test, y_pred_log):.3f}**")
    st.dataframe(pd.DataFrame(confusion_matrix(y_test, y_pred_log), index=["Actual Std (0)", "Actual Prem (1)"], columns=["Pred Std (0)", "Pred Prem (1)"]))

with col_p2:
    st.markdown("**Decision Tree (`max_depth=3`)**")
    st.metric("Accuracy", f"{accuracy_score(y_test, y_pred_tree):.1%}")
    st.write(f"Precision: **{precision_score(y_test, y_pred_tree):.3f}** | Recall: **{recall_score(y_test, y_pred_tree):.3f}**")
    st.dataframe(pd.DataFrame(confusion_matrix(y_test, y_pred_tree), index=["Actual Std (0)", "Actual Prem (1)"], columns=["Pred Std (0)", "Pred Prem (1)"]))

with col_p3:
    fig3, ax3 = plt.subplots(figsize=(5, 3.2))
    sns.heatmap(confusion_matrix(y_test, y_pred_log), annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Pred Std", "Pred Prem"], yticklabels=["Actual Std", "Actual Prem"], ax=ax3)
    ax3.set_title("Logistic Regression Confusion Matrix")
    plt.tight_layout()
    st.pyplot(fig3)

st.markdown("---")

# ------------------------------------------------------------------------------
# SUB-HEADER 4: PRESCRIPTIVE / DECISION ANALYTICS
# ------------------------------------------------------------------------------
st.header("4. Prescriptive / Decision Analytics: What Should We Do?")
st.markdown("""
* **What is calculated:** Probability threshold calibration across cutoffs (`0.30`, `0.50`, `0.70`) evaluated against an asymmetric **Error-Cost / Payoff Matrix** (`+$15` per True Positive premium bottle, `-$25` per False Positive brand-damage mislabel, `-$8` per False Negative missed opportunity).
* **Key values found:** Cutoff `0.30` yields `-$1,665` (`115` FPs); cutoff `0.70` yields `-$1,100` (`150` FNs); cutoff **`0.50`** minimizes total error loss at **`-$790`** (`63.8%` Precision, `34` FPs).
* **Business interpretation:** Because mislabeling average wine as premium costs >3x more than downgrading a good batch, the winery must avoid aggressive `0.30` thresholds and operate at the **`0.50` cutoff** while targeting fermentation specs of `alcohol > 11.2%` and `volatile_acidity < 0.27`.
""")

user_cutoff = st.slider("Interactive Threshold Calibration (Adjust Probability Cutoff):", 0.10, 0.90, 0.50, 0.05)
cutoffs = sorted(list(set([0.30, 0.50, 0.70, round(user_cutoff, 2)])))

rows = []
for c in cutoffs:
    preds = (y_prob >= c).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds)
    payoff = (tp * 15) - (fp * 25) - (fn * 8)
    rows.append({"Cutoff": c, "TP": tp, "FP": fp, "FN": fn, "Precision": round(prec, 3), "Recall": round(rec, 3), "Net Payoff ($)": payoff})

payoff_df = pd.DataFrame(rows)

col_pr1, col_pr2 = st.columns([1.3, 1])
with col_pr1:
    st.dataframe(payoff_df, use_container_width=True)
with col_pr2:
    fig4, ax4 = plt.subplots(figsize=(5.5, 3))
    sns.barplot(x="Cutoff", y="Net Payoff ($)", data=payoff_df, palette="coolwarm", ax=ax4)
    ax4.axhline(0, color="black", linewidth=0.8)
    ax4.set_title("Net Business Payoff ($) by Probability Cutoff")
    plt.tight_layout()
    st.pyplot(fig4)

st.markdown("---")

# ==============================================================================
# 3. CONCLUSION
# ==============================================================================
st.header("5. Conclusion: Who Is This Dashboard Useful For?")
st.markdown("""
* **Winery Quality Assurance (QA) & Lab Teams:** Provides an instant automated pre-screening tool using routine chemical lab tests to flag batches worthy of reserve bottling without waiting for full sensory tasting panels.
* **Winemakers & Production Managers:** Establishes concrete fermentation guardrails (maintaining high alcohol conversion and strict volatile acidity control) to systematically increase the share of Grade 7+ batches.
* **Brand & Commercial Managers:** Aligns bottling decisions with financial risk by using the `0.50` probability cutoff to protect premium brand equity against costly False Positive mislabels.
""")