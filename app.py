import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import requests, io, warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (mean_squared_error, r2_score,
                             accuracy_score, classification_report,
                             confusion_matrix)

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── PALETTE ───────────────────────────────────────────────────────────────────
BEIGE    = "#F5F0E8"
CREAM    = "#EDE8DC"
WARM_WH  = "#FAF8F4"
STONE    = "#C8C2B6"
TAUPE    = "#9E9488"
CHARCOAL = "#3A3530"
INK      = "#1C1A18"
PASTEL   = ["#A8C4BC", "#E8B4A0", "#B8C9E0", "#D4B8D8", "#C8D8A8", "#F0C8A0"]

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,300;0,400;1,300;1,400&family=Jost:wght@200;300;400;500&display=swap');

*, *::before, *::after {{ box-sizing: border-box; }}
html, body, [class*="css"] {{
    font-family: 'Jost', sans-serif;
    font-weight: 300;
    color: {CHARCOAL};
}}
.stApp {{ background-color: {BEIGE}; }}

section[data-testid="stSidebar"] {{
    background-color: {CREAM} !important;
    border-right: 1px solid {STONE};
}}
section[data-testid="stSidebar"] * {{ color: {CHARCOAL} !important; }}
section[data-testid="stSidebar"] hr {{ border-color: {STONE}; }}

.hero {{
    padding: 3rem 0 2rem 0;
    border-bottom: 1px solid {STONE};
    margin-bottom: 2.5rem;
}}
.hero-eyebrow {{
    font-family: 'Jost', sans-serif; font-weight: 400;
    font-size: 0.68rem; letter-spacing: 0.24em; text-transform: uppercase;
    color: {TAUPE}; margin-bottom: 1rem;
}}
.hero-title {{
    font-family: 'Cormorant Garamond', serif; font-weight: 300;
    font-size: 3.4rem; line-height: 1.08; color: {INK}; margin: 0;
}}
.hero-title em {{ font-style: italic; color: {TAUPE}; }}
.hero-sub {{
    font-family: 'Jost', sans-serif; font-weight: 300;
    font-size: 0.78rem; color: {TAUPE}; margin-top: 1rem; letter-spacing: 0.1em;
}}
.sec-head {{
    font-family: 'Cormorant Garamond', serif; font-weight: 400;
    font-size: 1.6rem; color: {INK}; letter-spacing: 0.01em;
    margin: 2.2rem 0 0.4rem 0; padding-bottom: 0.5rem;
    border-bottom: 1px solid {STONE};
}}
.sec-label {{
    font-family: 'Jost', sans-serif; font-size: 0.66rem; font-weight: 400;
    letter-spacing: 0.2em; text-transform: uppercase;
    color: {TAUPE}; margin-bottom: 0.8rem;
}}
.m-card {{
    background: {WARM_WH}; border: 1px solid {STONE};
    border-radius: 3px; padding: 1.4rem 1.5rem;
}}
.m-label {{
    font-family: 'Jost', sans-serif; font-size: 0.65rem; font-weight: 400;
    letter-spacing: 0.2em; text-transform: uppercase; color: {TAUPE}; margin-bottom: 0.5rem;
}}
.m-value {{
    font-family: 'Cormorant Garamond', serif; font-size: 2.4rem;
    font-weight: 400; color: {INK}; line-height: 1;
}}
.m-unit {{ font-family: 'Jost', sans-serif; font-size: 0.7rem; color: {TAUPE}; margin-top: 0.3rem; }}

.info-box {{
    background: {WARM_WH}; border-left: 2px solid {STONE};
    border-radius: 0 3px 3px 0; padding: 1.1rem 1.5rem;
    font-family: 'Jost', sans-serif; font-size: 0.87rem;
    font-weight: 300; color: {CHARCOAL}; line-height: 1.75;
}}
.pred-box {{
    background: {WARM_WH}; border: 1px solid {STONE};
    border-radius: 3px; padding: 3rem 2rem; text-align: center; margin-top: 1.5rem;
}}
.pred-grade {{
    font-family: 'Cormorant Garamond', serif; font-size: 5.5rem;
    font-weight: 300; color: {INK}; line-height: 1;
}}
.pred-denom {{ font-family: 'Jost', sans-serif; font-size: 1rem; color: {TAUPE}; font-weight: 300; }}
.pred-badge {{
    display: inline-block; margin-top: 1.2rem;
    padding: 0.3rem 2rem; border-radius: 2px;
    font-family: 'Jost', sans-serif; font-size: 0.68rem;
    font-weight: 400; letter-spacing: 0.2em; text-transform: uppercase;
}}
.pass-b {{ background: #DCE9DC; color: #3A5A3A; border: 1px solid #A8C4A8; }}
.fail-b {{ background: #E9DCDC; color: #5A3A3A; border: 1px solid #C4A8A8; }}

.stButton > button {{
    background: {INK} !important; color: {BEIGE} !important;
    border: none !important; border-radius: 2px !important;
    font-family: 'Jost', sans-serif !important; font-size: 0.7rem !important;
    font-weight: 400 !important; letter-spacing: 0.2em !important;
    text-transform: uppercase !important; padding: 0.75rem 2rem !important;
    width: 100% !important; transition: opacity 0.2s !important;
}}
.stButton > button:hover {{ opacity: 0.7 !important; }}
.stSelectbox label, .stSlider label {{
    font-family: 'Jost', sans-serif !important; font-size: 0.78rem !important;
    font-weight: 300 !important; color: {CHARCOAL} !important;
}}
#MainMenu, footer, header {{ visibility: hidden; }}
.block-container {{ padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1100px; }}
</style>
""", unsafe_allow_html=True)


# ── CHART HELPER ──────────────────────────────────────────────────────────────
def make_fig(w=10, h=4.5, ncols=1):
    if ncols == 1:
        fig, ax = plt.subplots(figsize=(w, h))
        axlist = [ax]
    else:
        fig, axes = plt.subplots(1, ncols, figsize=(w, h))
        axlist = list(axes)
        ax = axes
    fig.patch.set_facecolor(WARM_WH)
    for a in axlist:
        a.set_facecolor(WARM_WH)
        for sp in a.spines.values():
            sp.set_edgecolor(STONE); sp.set_linewidth(0.7)
        a.tick_params(colors=TAUPE, labelsize=7.5, length=3)
        a.xaxis.label.set_color(TAUPE); a.xaxis.label.set_fontsize(8.5)
        a.yaxis.label.set_color(TAUPE); a.yaxis.label.set_fontsize(8.5)
        a.title.set_color(CHARCOAL); a.title.set_fontsize(9.5)
        a.title.set_fontfamily('serif')
        a.grid(True, alpha=0.3, color=STONE, linewidth=0.5)
        a.set_axisbelow(True)
    return (fig, axlist[0]) if ncols == 1 else (fig, axlist)


# ── DATA ──────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    URL = "https://raw.githubusercontent.com/dsrscientist/dataset1/master/student-mat.csv"
    try:
        r = requests.get(URL, timeout=12); r.raise_for_status()
        return pd.read_csv(io.StringIO(r.text), sep=';')
    except Exception:
        np.random.seed(42); n = 395
        df = pd.DataFrame({
            'school':np.random.choice(['GP','MS'],n),'sex':np.random.choice(['M','F'],n),
            'age':np.random.randint(15,22,n),'address':np.random.choice(['U','R'],n),
            'famsize':np.random.choice(['LE3','GT3'],n),'Pstatus':np.random.choice(['T','A'],n),
            'Medu':np.random.randint(0,5,n),'Fedu':np.random.randint(0,5,n),
            'traveltime':np.random.randint(1,5,n),'studytime':np.random.randint(1,4,n),
            'failures':np.random.choice([0,1,2,3],n,p=[0.67,0.2,0.08,0.05]),
            'schoolsup':np.random.choice(['yes','no'],n),'famsup':np.random.choice(['yes','no'],n),
            'paid':np.random.choice(['yes','no'],n),'activities':np.random.choice(['yes','no'],n),
            'higher':np.random.choice(['yes','no'],n,p=[0.82,0.18]),
            'internet':np.random.choice(['yes','no'],n,p=[0.74,0.26]),
            'romantic':np.random.choice(['yes','no'],n,p=[0.35,0.65]),
            'famrel':np.random.randint(1,6,n),'freetime':np.random.randint(1,6,n),
            'goout':np.random.randint(1,6,n),'Dalc':np.random.randint(1,5,n),
            'Walc':np.random.randint(1,5,n),'health':np.random.randint(1,6,n),
            'absences':np.random.randint(0,30,n),'G1':np.random.randint(4,19,n),
            'G2':np.random.randint(4,19,n),
        })
        df['G3'] = np.clip(df['G1']*0.3+df['G2']*0.4+df['studytime']*0.8
                           -df['failures']*1.5+np.random.normal(0,1.5,n),0,20).round().astype(int)
        return df


@st.cache_resource
def train_models(df):
    d = df.copy()
    # Define the specific features we want to use
    selected_features = ['absences', 'G1', 'G2', 'studytime', 'failures']
    
    # Cleaning
    d = d.dropna(subset=selected_features + ['G3'])
    
    X = d[selected_features]
    y = d['G3']
    
    # Classification target (Pass/Fail)
    y_pass = (y >= 10).astype(int)
    
    # Scaling
    sc = StandardScaler()
    Xs = sc.fit_transform(X)
    
    # Split
    Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=0.2, random_state=42)
    _, _, yptr, ypte = train_test_split(Xs, y_pass, test_size=0.2, random_state=42)
    
    # Models
    lr = LinearRegression().fit(Xtr, ytr)
    lg = LogisticRegression().fit(Xtr, yptr)
    
    yp = lr.predict(Xte)
    ypl = lg.predict(Xte)
    
    m = {
        'r2': r2_score(yte, yp),
        'rmse': np.sqrt(mean_squared_error(yte, yp)),
        'acc': accuracy_score(ypte, ypl),
        'rows': len(d),
        'cols': len(selected_features),
        'pass_rate': y_pass.mean() * 100
    }
    
    return lr, lg, sc, selected_features, m, d, Xte, yte, yp, ypte, ypl

df_raw = load_data()
lr,log_reg,scaler,feature_cols,metrics,df_clean,Xte,yte,yp_lr,ypte,yp_log = train_models(df_raw)


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"<div style='font-family:Cormorant Garamond,serif;font-size:1.35rem;font-weight:400;color:{INK};margin-bottom:0.15rem'>◈  Navigation</div>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:0.65rem;letter-spacing:0.15em;color:{TAUPE};margin-bottom:1.2rem;text-transform:uppercase'>Student Performance AI</div>", unsafe_allow_html=True)
    page = st.radio("", ["Overview","EDA & Charts","Models","Live Prediction"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown(f"<div style='font-size:0.65rem;letter-spacing:0.15em;color:{TAUPE};margin-bottom:0.7rem;text-transform:uppercase'>Dataset</div>", unsafe_allow_html=True)
    for k,v in [("Source","UCI / GitHub"),("Records",metrics['rows']),("Features",metrics['cols'])]:
        st.markdown(f"<div style='font-size:0.8rem;color:{CHARCOAL};margin-bottom:0.3rem'><span style='color:{TAUPE}'>{k}&nbsp;—&nbsp;</span>{v}</div>", unsafe_allow_html=True)


# ── HERO ──────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero">
  <div class="hero-eyebrow">◈ &nbsp; Data Science &amp; Machine Learning &nbsp;·&nbsp; Mini Project</div>
  <div class="hero-title">Smart Student<br><em>Performance</em> Prediction</div>
  <div class="hero-sub">Linear Regression &nbsp;·&nbsp; Logistic Regression &nbsp;·&nbsp; EDA &nbsp;·&nbsp; Python</div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "Overview":
    c1,c2,c3,c4 = st.columns(4)
    for col,(lbl,val,unit) in zip([c1,c2,c3,c4],[
        ("Dataset Size", metrics['rows'], "student records"),
        ("R² Score", f"{metrics['r2']:.3f}", "variance explained"),
        ("Accuracy", f"{metrics['acc']*100:.1f}%", "pass / fail model"),
        ("Pass Rate", f"{metrics['pass_rate']:.1f}%", "in dataset"),
    ]):
        col.markdown(f'<div class="m-card"><div class="m-label">{lbl}</div><div class="m-value">{val}</div><div class="m-unit">{unit}</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="sec-head">Problem Statement</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sec-label">Why this project exists</div>', unsafe_allow_html=True)
    st.markdown(f"""<div class="info-box">
    Many students struggle academically due to irregular attendance, inadequate study habits, and weak internal assessment scores.
    This system applies supervised machine learning to <strong>predict final student grades</strong> and <strong>classify Pass / Fail outcomes</strong>,
    enabling educators to identify at-risk students early and intervene meaningfully.
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sec-head">Dataset Preview</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sec-label">First 8 rows — UCI Student Performance</div>', unsafe_allow_html=True)
    st.dataframe(df_raw.head(8), use_container_width=True, hide_index=True)

    st.markdown('<div class="sec-head">Descriptive Statistics</div>', unsafe_allow_html=True)
    st.dataframe(df_raw.describe().round(2), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "EDA & Charts":

    st.markdown('<div class="sec-head">Grade Distributions</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-label">Histogram — G1, G2, G3</div>', unsafe_allow_html=True)
    fig, axes = make_fig(14, 4, ncols=3)
    for ax, col, clr in zip(axes, ['G1','G2','G3'], PASTEL[:3]):
        ax.hist(df_raw[col], bins=15, color=clr, edgecolor=WARM_WH, linewidth=0.7, alpha=0.95)
        ax.set_title(f'{col}  ·  Grade Distribution')
        ax.set_xlabel('Grade (0 – 20)'); ax.set_ylabel('Count')
    fig.tight_layout(pad=2.5); st.pyplot(fig); plt.close()

    st.markdown('<div class="sec-head">Grade vs Past Failures</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-label">Boxplot — G3 by Failure Count</div>', unsafe_allow_html=True)
    fig, ax = make_fig(10, 4.5)
    groups = [df_raw[df_raw['failures']==i]['G3'].values for i in sorted(df_raw['failures'].unique())]
    labels = [f'{i} failure{"s" if i!=1 else ""}' for i in sorted(df_raw['failures'].unique())]
    bp = ax.boxplot(groups, patch_artist=True, widths=0.5, tick_labels=labels,
                    medianprops=dict(color=CHARCOAL, linewidth=1.5),
                    whiskerprops=dict(color=STONE, linewidth=0.8),
                    capprops=dict(color=STONE, linewidth=0.8),
                    flierprops=dict(marker='o', markerfacecolor=STONE, markersize=3, linestyle='none'))
    for patch, clr in zip(bp['boxes'], PASTEL):
        patch.set_facecolor(clr); patch.set_alpha(0.88); patch.set_edgecolor(STONE)
    ax.set_title('Final Grade (G3) by Number of Past Failures')
    ax.set_ylabel('Final Grade (G3)')
    fig.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown('<div class="sec-head">G2 vs Final Grade</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-label">Scatter Plot — coloured by Sex</div>', unsafe_allow_html=True)
    fig, ax = make_fig(10, 4.5)
    for sex, clr in [('M', PASTEL[2]), ('F', PASTEL[1])]:
        grp = df_raw[df_raw['sex']==sex]
        ax.scatter(grp['G2'], grp['G3'], label=sex, color=clr,
                   alpha=0.6, edgecolors='none', s=32)
    ax.set_title('Second Period Grade (G2) vs Final Grade (G3)')
    ax.set_xlabel('G2'); ax.set_ylabel('G3')
    ax.legend(facecolor=WARM_WH, edgecolor=STONE, labelcolor=CHARCOAL,
              fontsize=8, title='Sex', title_fontsize=8)
    fig.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown('<div class="sec-head">Feature Correlations</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-label">Heatmap — Pearson Correlation Matrix</div>', unsafe_allow_html=True)
    num_cols = df_raw.select_dtypes(include=np.number).columns
    corr = df_raw[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(13, 8))
    fig.patch.set_facecolor(WARM_WH); ax.set_facecolor(WARM_WH)
    cmap = sns.diverging_palette(15, 150, s=35, l=68, as_cmap=True)
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap=cmap,
                linewidths=0.6, linecolor=BEIGE, ax=ax,
                cbar_kws={'shrink':0.7}, annot_kws={'size':7,'color':CHARCOAL})
    ax.set_title('Correlation Matrix', color=CHARCOAL, fontsize=10,
                 pad=12, fontfamily='serif')
    ax.tick_params(colors=TAUPE, labelsize=7.5)
    for sp in ax.spines.values(): sp.set_edgecolor(STONE)
    fig.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown('<div class="sec-head">Study Time vs Performance</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-label">Bar Chart — Average G3 by Study Time</div>', unsafe_allow_html=True)
    fig, ax = make_fig(9, 4)
    avg = df_raw.groupby('studytime')['G3'].mean()
    bars = ax.bar(avg.index, avg.values, color=PASTEL[:len(avg)],
                  edgecolor=WARM_WH, linewidth=0.7, width=0.52)
    for bar in bars:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
                f'{bar.get_height():.1f}', ha='center', color=CHARCOAL, fontsize=8.5)
    ax.set_title('Average Final Grade by Study Time Category')
    ax.set_xlabel('Study Time  (1 = <2h  ·  2 = 2–5h  ·  3 = 5–10h  ·  4 = >10h)')
    ax.set_ylabel('Average G3'); ax.set_xticks([1,2,3,4])
    fig.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown('<div class="sec-head">Pairwise Relationships</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-label">Pairplot — Key Numeric Features</div>', unsafe_allow_html=True)
    pair_cols = ['G1','G2','G3','studytime','absences','failures']
    pp = sns.pairplot(df_raw[pair_cols], diag_kind='kde',
                      plot_kws={'alpha':0.38,'edgecolor':'none','color':PASTEL[0],'s':16},
                      diag_kws={'fill':True,'color':PASTEL[2],'alpha':0.7})
    pp.figure.patch.set_facecolor(WARM_WH)
    for a in pp.axes.flatten():
        a.set_facecolor(WARM_WH)
        for sp in a.spines.values(): sp.set_edgecolor(STONE); sp.set_linewidth(0.6)
        a.tick_params(colors=TAUPE, labelsize=7)
        a.grid(True, alpha=0.25, color=STONE, linewidth=0.5)
    st.pyplot(pp.figure); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# MODELS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Models":

    st.markdown('<div class="sec-head">Linear Regression</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-label">Predicts exact G3 marks — continuous output</div>', unsafe_allow_html=True)

    c1,c2,c3 = st.columns(3)
    for col,(lbl,val,unit) in zip([c1,c2,c3],[
        ("R² Score", f"{metrics['r2']:.3f}", "variance explained"),
        ("RMSE", f"{metrics['rmse']:.3f}", "grade points error"),
        ("Test Samples", len(yte), "students evaluated"),
    ]):
        col.markdown(f'<div class="m-card"><div class="m-label">{lbl}</div><div class="m-value">{val}</div><div class="m-unit">{unit}</div></div>', unsafe_allow_html=True)

    st.write("")
    fig, axes = make_fig(13, 4.5, ncols=2)
    mn,mx = min(float(yte.min()),yp_lr.min()), max(float(yte.max()),yp_lr.max())
    axes[0].scatter(yte, yp_lr, color=PASTEL[0], alpha=0.6, edgecolors='none', s=32)
    axes[0].plot([mn,mx],[mn,mx], color=PASTEL[1], lw=1.5, ls='--', label='Perfect fit')
    axes[0].set_title('Actual vs Predicted Grade (G3)')
    axes[0].set_xlabel('Actual'); axes[0].set_ylabel('Predicted')
    axes[0].legend(fontsize=8, facecolor=WARM_WH, edgecolor=STONE, labelcolor=CHARCOAL)

    residuals = yte - yp_lr
    axes[1].scatter(yp_lr, residuals, color=PASTEL[3], alpha=0.6, edgecolors='none', s=32)
    axes[1].axhline(0, color=CHARCOAL, lw=1.2, ls='--')
    axes[1].set_title('Residual Plot')
    axes[1].set_xlabel('Predicted Grade'); axes[1].set_ylabel('Residuals')
    fig.tight_layout(pad=2.5); st.pyplot(fig); plt.close()

    st.markdown('<div class="sec-head">Logistic Regression</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-label">Classifies Pass (≥10) or Fail (<10)</div>', unsafe_allow_html=True)

    c1,c2 = st.columns(2)
    c1.markdown(f'<div class="m-card"><div class="m-label">Accuracy</div><div class="m-value">{metrics["acc"]*100:.1f}%</div><div class="m-unit">correct classifications</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="m-card"><div class="m-label">Pass Rate</div><div class="m-value">{metrics["pass_rate"]:.1f}%</div><div class="m-unit">students in dataset</div></div>', unsafe_allow_html=True)

    st.write("")
    cm = confusion_matrix(ypte, yp_log)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    fig.patch.set_facecolor(WARM_WH); ax.set_facecolor(WARM_WH)
    cmap2 = sns.light_palette(PASTEL[0], as_cmap=True)
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap2, ax=ax,
                xticklabels=['Fail','Pass'], yticklabels=['Fail','Pass'],
                linewidths=1.5, linecolor=BEIGE, cbar=False,
                annot_kws={'size':20, 'color':CHARCOAL})
    ax.set_title('Confusion Matrix', color=CHARCOAL, fontsize=10, pad=12, fontfamily='serif')
    ax.set_xlabel('Predicted', color=TAUPE, fontsize=8)
    ax.set_ylabel('Actual', color=TAUPE, fontsize=8)
    ax.tick_params(colors=TAUPE, labelsize=8)
    for sp in ax.spines.values(): sp.set_edgecolor(STONE)
    fig.tight_layout()
    _, mid, _ = st.columns([1,2,1]); mid.pyplot(fig); plt.close()

    with st.expander("View full classification report"):
        rpt = classification_report(ypte, yp_log, target_names=['Fail','Pass'], output_dict=True)
        st.dataframe(pd.DataFrame(rpt).T.round(3), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# LIVE PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Live Prediction":
    st.markdown('<div class="sec-head">Predict a Student\'s Grade</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-label">Simplified 5-Feature Model</div>', unsafe_allow_html=True)
    
    with st.form("pred"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="sec-label">Current Grades</div>', unsafe_allow_html=True)
            g1 = st.slider("First Period Grade (G1)", 0, 20, 10)
            g2 = st.slider("Second Period Grade (G2)", 0, 20, 10)
        with c2:
            st.markdown('<div class="sec-label">Habits & History</div>', unsafe_allow_html=True)
            st_time = st.slider("Study Time (1: <2h, 4: >10h)", 1, 4, 2)
            fails = st.slider("Past Class Failures", 0, 3, 0)
            abs_val = st.number_input("Absences", 0, 93, 4)
            
        submitted = st.form_submit_button("Predict")

    if submitted:
        # Create input array in the exact order of selected_features
        # Order: ['absences', 'G1', 'G2', 'studytime', 'failures']
        input_data = pd.DataFrame([[abs_val, g1, g2, st_time, fails]], 
                                  columns=feature_cols)
        
        Xi = scaler.transform(input_data)
        grade = round(float(np.clip(lr.predict(Xi)[0], 0, 20)), 1)
        passed = int(log_reg.predict(Xi)[0])

        badge = ('<span class="pred-badge pass-b">Pass</span>'
                 if passed else '<span class="pred-badge fail-b">Fail</span>')

        st.markdown(f"""
        <div class="pred-box">
          <div class="m-label">Predicted Final Grade</div>
          <div class="pred-grade">{grade}<span class="pred-denom"> / 20</span></div>
          <div>{badge}</div>
        </div>""", unsafe_allow_html=True)