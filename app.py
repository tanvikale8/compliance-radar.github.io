import os
import re
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import train_test_split, cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score

st.set_page_config(page_title="Compliance Lead Radar", page_icon="📡", layout="wide")

def find_col(df, keywords, exclude=None):
    for col in df.columns:
        clean = col.lower().replace("_", "").replace(" ", "")
        if exclude and any(ex in clean for ex in exclude):
            continue
        if all(k in clean for k in keywords):
            return col
    return None
@st.cache_data
def load_and_score_data():
    filepath = "maharashtra.csv" if os.path.exists("maharashtra.csv") else "sample_maharashtra.csv"
    df = pd.read_csv(filepath, low_memory=False)
    if len(df) > 150000:
        df = df.sample(150000, random_state=42)  # random rows, not just the first ones
    df.columns = [c.strip() for c in df.columns]

    col_cin = find_col(df, ['cin']) or df.columns[0]
    col_name = find_col(df, ['name']) or df.columns[1]
    col_status = find_col(df, ['companystatus']) or find_col(df, ['status'], exclude=['listing'])
    col_date = find_col(df, ['reg', 'date']) or find_col(df, ['date'])
    col_paidup = find_col(df, ['paid'])
    col_auth = find_col(df, ['auth'])
    col_activity = find_col(df, ['industrial']) or find_col(df, ['activity']) or find_col(df, ['nic'])
    col_roc = find_col(df, ['roc'])
    col_class = find_col(df, ['class'], exclude=['industrial'])

    df['CIN'] = df[col_cin].astype(str)
    df['Company Name'] = df[col_name].astype(str)
    df['Status_Clean'] = df[col_status].astype(str).str.strip().str.lower()
    df['Reg_Date'] = pd.to_datetime(df[col_date], errors='coerce') if col_date else pd.NaT
    df['Age (Yrs)'] = ((pd.Timestamp('2026-12-27') - df['Reg_Date']).dt.days / 365.25).fillna(0).clip(lower=0).round(0).astype(int)
    df['Paidup_Raw'] = pd.to_numeric(df[col_paidup], errors='coerce').fillna(-1) if col_paidup else -1
    df['Auth_Raw'] = pd.to_numeric(df[col_auth], errors='coerce').fillna(-1) if col_auth else -1
    df['Business Sector'] = df[col_activity].fillna('Unknown').astype(str).str.strip() if col_activity else 'Unknown'
    df['RoC Office'] = df[col_roc].fillna('Unknown').astype(str).str.strip() if col_roc else 'Unknown'
    df['Company Class'] = df[col_class].fillna('Unknown').astype(str).str.strip() if col_class else 'Unknown'

    df['Is_Struck_Off'] = df['Status_Clean'].str.contains('strike|struck', na=False).astype(int)
    df['Is_Active'] = (df['Status_Clean'] == 'active').astype(int)

    train_df = df[(df['Is_Active'] == 1) | (df['Is_Struck_Off'] == 1)].copy()

    if train_df['Is_Struck_Off'].nunique() < 2:
        raise ValueError(f"Need both Active and Struck Off rows. Status values found: {df['Status_Clean'].value_counts().head(10).to_dict()}")

    cat_cols = ['Business Sector', 'RoC Office', 'Company Class']
    encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    X_cat = encoder.fit_transform(train_df[cat_cols])
    X_num = train_df[['Age (Yrs)', 'Paidup_Raw', 'Auth_Raw']].values
    X = np.hstack([X_num, X_cat])
    y = train_df['Is_Struck_Off'].values

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = RandomForestClassifier(n_estimators=50, max_depth=8, random_state=42, n_jobs=-1,
                                   class_weight='balanced')
    model.fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])

    active_df = train_df[train_df['Is_Active'] == 1].copy()
    # Each company is scored by a model that did not train on it (5-fold cross-validation).
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    unseen = cross_val_predict(model, X, y, cv=folds, method='predict_proba')[:, 1]
    active_df['Resemblance Score'] = (unseen[(train_df['Is_Active'] == 1).values] * 100).round(1)

    ind_rates = train_df.groupby('Business Sector')['Is_Struck_Off'].mean().to_dict()
    avg_rate = train_df['Is_Struck_Off'].mean()

    def explain_row(row):
        reasons = []
        if ind_rates.get(row['Business Sector'], 0) > avg_rate * 1.15:
            reasons.append(f"High strike-off sector ({row['Business Sector']})")
        if 0 <= row['Paidup_Raw'] <= 100000:
            reasons.append("Low paid-up capital (<= ₹1L)")
        elif row['Paidup_Raw'] == -1:
            reasons.append("Paid-up capital not available")
        if row['Age (Yrs)'] >= 5:
            reasons.append(f"Mature age ({row['Age (Yrs)']} yrs)")
        return ", ".join(reasons) if reasons else "General profile match"

    # Hide real identities in the public demo
    active_df['Company'] = [f'Company #{i + 1}' for i in range(len(active_df))]
    active_df['Profile Facts'] = active_df.apply(explain_row, axis=1)
    active_df['Paid-Up Capital (₹)'] = active_df['Paidup_Raw'].apply(lambda x: "Not available" if x < 0 else f"₹{int(x):,}")
    return train_df, active_df.sort_values(by='Resemblance Score', ascending=False), filepath, auc

st.markdown("""
<style>
.block-container {padding-top: 3.5rem;}
.hero {position:relative; overflow:hidden; color:#fff; padding:2rem; border-radius:20px; margin-bottom:1rem;
 background:linear-gradient(120deg,#071426,#0b3b4a,#123a6b,#071426); background-size:300% 300%; animation:flow 10s ease infinite;}
.hero h1 {color:#fff; margin:0; padding:0; font-size:clamp(1.7rem,4.5vw,3rem);}
.hero h1 span {color:#2ee6c5;}
.hero p {margin:.6rem 0 0; font-size:1.1rem; max-width:70%; color:#d7e8f2;}
.radar {position:absolute; right:2rem; top:50%; width:130px; height:130px; margin-top:-65px; border-radius:50%;
 border:2px solid #2ee6c5; background:repeating-radial-gradient(circle,transparent 0 20px,rgba(46,230,197,.35) 21px 22px);}
.radar::before {content:""; position:absolute; inset:0; border-radius:50%;
 background:conic-gradient(rgba(46,230,197,.8),transparent 25%); animation:sweep 3s linear infinite;}
.radar::after {content:""; position:absolute; width:10px; height:10px; border-radius:50%; background:#ffb347;
 left:70%; top:28%; animation:blink 1.5s infinite;}
[data-testid="stMetric"] {background:linear-gradient(145deg,#0c1f38,#103a52); border-radius:16px; padding:1rem 1.2rem;
 border-bottom:4px solid #2ee6c5; animation:rise .8s ease both; transition:transform .25s, box-shadow .25s;}
[data-testid="stMetric"]:hover {transform:translateY(-6px); box-shadow:0 10px 25px rgba(46,230,197,.35);}
[data-testid="stMetric"] * {color:#fff !important;}
[data-testid="stMetricValue"] {color:#2ee6c5 !important;}
[data-testid="stMetricValue"] * {color:#2ee6c5 !important;}
button[data-baseweb="tab"] p {font-size:1.1rem; font-weight:600;}
[data-testid="stCaptionContainer"] p, [data-testid="stWidgetLabel"] p {font-size:1rem;}
@keyframes flow {0%,100% {background-position:0% 50%;} 50% {background-position:100% 50%;}}
@keyframes sweep {to {transform:rotate(360deg);}}
@keyframes blink {50% {opacity:.15;}}
@keyframes rise {from {opacity:0; transform:translateY(20px);} to {opacity:1; transform:none;}}
@media (max-width:640px) {.radar {display:none;} .hero p {max-width:100%;}}
@media (prefers-reduced-motion:reduce) {* {animation:none !important;}}
</style>
<div class="hero">
<div class="radar"></div>
<h1>Compliance <span>Lead Radar</span></h1>
<p>Maharashtra · Find active companies whose profile resembles past strike-offs, so compliance professionals know whom to check first.</p>
</div>
""", unsafe_allow_html=True)

try:
    all_df, leads_df, source_file, auc = load_and_score_data()
except Exception as e:
    st.error(f"Could not load the data: {e}")
    st.stop()

st.caption(f"Data file: {source_file} | Test ROC AUC: {auc:.2f} (0.5 is guessing, 1.0 is perfect)")
if source_file.startswith('sample'):
    st.warning('Showing SAMPLE data. Results are not real findings.')

m1, m2, m3, m4 = st.columns(4)
m1.metric("Records Analyzed", f"{len(all_df):,}")
m2.metric("Active Companies Scored", f"{len(leads_df):,}")
m3.metric("High-Resemblance Leads (75+)", f"{(leads_df['Resemblance Score'] >= 75).sum():,}")
m4.metric("Historical Strike-Off Rate", f"{(all_df['Is_Struck_Off'].mean()*100):.1f}%")

tab1, tab2, tab3 = st.tabs(["🎯 Lead Radar", "💬 Ask the Data", "⚠️ Honest Limitations"])

with tab1:
    st.subheader("Active Companies Most Similar to Past Strike-Offs")
    c1, c2, c3 = st.columns([2, 2, 1])
    sector_filter = c1.multiselect("Filter by Business Sector", options=sorted(leads_df['Business Sector'].unique()))
    roc_filter = c2.multiselect("Filter by RoC Office", options=sorted(leads_df['RoC Office'].unique()))
    min_score = c3.slider("Min Score", 0, 100, 50)

    filtered = leads_df[leads_df['Resemblance Score'] >= min_score]
    if sector_filter:
        filtered = filtered[filtered['Business Sector'].isin(sector_filter)]
    if roc_filter:
        filtered = filtered[filtered['RoC Office'].isin(roc_filter)]

    display_cols = ['Company', 'Resemblance Score', 'Profile Facts',
                    'Paid-Up Capital (₹)', 'Age (Yrs)', 'Business Sector', 'RoC Office']
    st.caption(f"Showing top {min(len(filtered), 500):,} of {len(filtered):,} matches, highest score first. "
               "Profile Facts are simple rules about each company, not the model's reasoning.")
    st.dataframe(
        filtered[display_cols].head(500), width="stretch", hide_index=True,
        column_config={"Resemblance Score": st.column_config.ProgressColumn(
            "Resemblance Score", min_value=0, max_value=100, format="%.1f")})

with tab2:
    st.subheader("Ask the Data (With Transparent Math)")
    st.caption("Answers four topics by keyword: sector, RoC office, age and capital. One topic per question. Clear the text box to use the buttons.")
    user_q = st.text_input(
        "Type a question about Maharashtra companies:",
        placeholder="e.g., Which business types have the most struck-off companies? OR Compare Mumbai vs Pune"
    )
    preset = st.radio(
        "Or click a sample question:",
        [
            "Which business types have the most struck-off companies?",
            "Which RoC office has the highest strike-off rate?",
            "What is the average age of struck-off companies vs active ones?",
            "How does paid-up capital affect strike-off rates?"
        ],
        horizontal=True
    )
    active_query = (user_q.strip() if user_q.strip() else preset).lower()

    words = set(re.findall(r'[a-z]+', active_query))  # whole words only

    if words & {'roc', 'rocs', 'mumbai', 'pune', 'city', 'cities', 'office', 'offices'}:
        summary = all_df.groupby('RoC Office').agg(Total=('CIN', 'count'), Struck_Off=('Is_Struck_Off', 'sum'))
        summary['Strike-Off Rate (%)'] = (summary['Struck_Off'] / summary['Total'] * 100).round(2)
        st.dataframe(summary.sort_values(by='Strike-Off Rate (%)', ascending=False), width="stretch")
        st.info("Calculation: Grouped all records by Company ROCcode, counted total entities (COUNT), summed Strike Off statuses (SUM), and computed (Struck_Off / Total) * 100.")

    elif words & {'age', 'ages', 'old', 'older', 'year', 'years'}:
        summary = all_df.groupby('Is_Struck_Off')['Age (Yrs)'].agg(['count', 'mean', 'median']).round(1)
        summary.index = ['Active Entities', 'Struck-Off Entities']
        st.dataframe(summary, width="stretch")
        st.info("Calculation: Computed Age = (Reference Date - Registration Date) / 365.25, then calculated group mean and median.")

    elif words & {'capital', 'capitals', 'money', 'paid', 'fund', 'funds'}:
        temp = all_df[all_df['Paidup_Raw'] >= 0].copy()
        temp['Capital Bracket'] = pd.cut(
            temp['Paidup_Raw'],
            bins=[-1, 100000, 1000000, 10000000, 1e15],
            labels=['<= ₹1 Lakh', '₹1L – ₹10L', '₹10L – ₹1 Cr', '> ₹1 Cr']
        )
        summary = temp.groupby('Capital Bracket', observed=False).agg(Total=('CIN', 'count'), Struck_Off=('Is_Struck_Off', 'sum'))
        summary['Strike-Off Rate (%)'] = (summary['Struck_Off'] / summary['Total'] * 100).round(2)
        st.dataframe(summary, width="stretch")
        st.info("Calculation: Excluded records with no capital value, bucketed Paidup Capital into 4 tiers, and divided Struck_Off / Total.")

    elif words & {'business', 'businesses', 'sector', 'sectors', 'industry', 'industries', 'type', 'types'}:
        summary = all_df.groupby('Business Sector').agg(Total=('CIN', 'count'), Struck_Off=('Is_Struck_Off', 'sum'))
        summary['Strike-Off Rate (%)'] = (summary['Struck_Off'] / summary['Total'] * 100).round(2)
        st.dataframe(summary.sort_values(by='Struck_Off', ascending=False).head(12), width="stretch")
        st.info("Calculation: Grouped all records by Company Industrial Classification, counted total firms (COUNT), summed Strike Off records (SUM), and calculated (Struck_Off / Total) * 100.")

    else:
        st.warning("I can't answer that yet. Ask about business sector, RoC office, age or capital.")

with tab3:
    st.subheader("Honest Limitations & Methodology Caveats")
    st.markdown("1. **Structural Resemblance is NOT Legal Non-Compliance:** A high score indicates statistical similarity (in age, capital, and industry) to historically struck-off companies. It does **not** prove missed statutory filings or legal violations.")
    st.markdown("2. **Missing Annual Filing History:** Public MCA master data on `data.gov.in` excludes actual filing logs (such as AOC-4 or MGT-7 submission dates).")

    st.markdown("3. **Age bias:** Age is counted up to today, not up to the strike-off date, and older companies have had more time to be struck off. This can inflate the score.")
    st.markdown(f"   Age alone gives a ROC AUC of {roc_auc_score(all_df['Is_Struck_Off'], all_df['Age (Yrs)']):.2f}, compared with {auc:.2f} for the model.")
    st.markdown("4. **One snapshot, one state:** The model cannot predict when or whether a company will be struck off.")
    st.markdown("5. **Sample limits:** At most 150,000 random records are used. Scores are not probabilities.")
