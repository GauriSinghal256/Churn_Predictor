import os, io, base64, json, sqlite3, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from flask import Flask, request, jsonify, send_from_directory
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
import pickle

app = Flask(__name__, static_folder='static')

# ── Palette ─────────────────────────────────────────────────────────────────
BG      = "#0d0f1a"
CARD    = "#131627"
ACCENT  = "#6c63ff"
ACCENT2 = "#ff6584"
GREEN   = "#43e97b"
YELLOW  = "#f9ca24"
TEXT    = "#e8eaf6"
MUTED   = "#7986cb"

plt.rcParams.update({
    'figure.facecolor': BG,
    'axes.facecolor':   CARD,
    'axes.edgecolor':   MUTED,
    'axes.labelcolor':  TEXT,
    'xtick.color':      MUTED,
    'ytick.color':      MUTED,
    'text.color':       TEXT,
    'grid.color':       '#1e2240',
    'grid.linewidth':   0.5,
    'font.family':      'monospace',
    'figure.dpi':       110,
})

DB_PATH = '/home/claude/churn.db'

# ── DB init ──────────────────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        input_data TEXT,
        churn_prob REAL,
        prediction TEXT
    )''')
    conn.commit(); conn.close()

init_db()

# ── Helpers ──────────────────────────────────────────────────────────────────
def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', facecolor=BG)
    buf.seek(0)
    data = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return data

# ── Model training ───────────────────────────────────────────────────────────
MODEL = None
FEATURE_COLS = None
LE_DICT = {}
SCALER = None
DF_GLOBAL = None

def train_model(df):
    global MODEL, FEATURE_COLS, LE_DICT, SCALER, DF_GLOBAL
    DF_GLOBAL = df.copy()

    df = df.copy()
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
    df['Churn_bin'] = (df['Churn'] == 'Yes').astype(int)

    cat_cols = ['gender','Partner','Dependents','PhoneService','MultipleLines',
                'InternetService','OnlineSecurity','TechSupport','Contract',
                'PaperlessBilling','PaymentMethod']
    num_cols = ['SeniorCitizen','tenure','MonthlyCharges','TotalCharges']

    for col in cat_cols:
        le = LabelEncoder()
        df[col + '_enc'] = le.fit_transform(df[col].astype(str))
        LE_DICT[col] = le

    FEATURE_COLS = [c + '_enc' for c in cat_cols] + num_cols
    X = df[FEATURE_COLS]
    y = df['Churn_bin']

    SCALER = StandardScaler()
    X_scaled = SCALER.fit_transform(X)

    X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=0.2,
                                               random_state=42, stratify=y)
    MODEL = GradientBoostingClassifier(n_estimators=120, max_depth=4,
                                        learning_rate=0.08, random_state=42)
    MODEL.fit(X_tr, y_tr)

    preds  = MODEL.predict(X_te)
    probs  = MODEL.predict_proba(X_te)[:,1]
    acc    = round(accuracy_score(y_te, preds)*100, 2)
    auc    = round(roc_auc_score(y_te, probs)*100, 2)
    rep    = classification_report(y_te, preds, output_dict=True)
    cm     = confusion_matrix(y_te, preds)
    fpr, tpr, _ = roc_curve(y_te, probs)

    importances = pd.Series(MODEL.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True).tail(10)
    return acc, auc, rep, cm, fpr, tpr, importances, df

# Load default dataset on startup
DEFAULT_CSV = '/home/claude/telco_churn.csv'

def load_and_train(csv_path):
    df = pd.read_csv(csv_path)
    return train_model(df)

ACC, AUC, REP, CM, FPR, TPR, IMPORTANCES, DF_TRAINED = load_and_train(DEFAULT_CSV)

# ── Chart generators ─────────────────────────────────────────────────────────
def chart_churn_dist():
    counts = DF_TRAINED['Churn'].value_counts()
    fig, ax = plt.subplots(figsize=(5,4))
    colors = [ACCENT2, GREEN]
    wedges, texts, autotexts = ax.pie(counts.values, labels=counts.index,
        autopct='%1.1f%%', colors=colors, startangle=90,
        wedgeprops=dict(width=0.65, edgecolor=BG, linewidth=2),
        textprops={'color': TEXT, 'fontsize': 11})
    for at in autotexts: at.set_fontsize(10); at.set_color(BG); at.set_fontweight('bold')
    ax.set_title('Churn Distribution', color=TEXT, fontsize=13, pad=12)
    fig.patch.set_facecolor(BG)
    return fig_to_b64(fig)

def chart_tenure_churn():
    fig, ax = plt.subplots(figsize=(6,4))
    for label, color in [('Yes', ACCENT2), ('No', ACCENT)]:
        data = DF_TRAINED[DF_TRAINED['Churn']==label]['tenure']
        ax.hist(data, bins=20, alpha=0.75, color=color, label=label, edgecolor=BG)
    ax.set_xlabel('Tenure (months)'); ax.set_ylabel('Count')
    ax.set_title('Tenure vs Churn', color=TEXT, fontsize=13)
    ax.legend(title='Churn', facecolor=CARD, edgecolor=MUTED, labelcolor=TEXT)
    ax.grid(True, axis='y')
    return fig_to_b64(fig)

def chart_monthly_charges():
    fig, ax = plt.subplots(figsize=(6,4))
    for label, color in [('Yes', ACCENT2), ('No', GREEN)]:
        data = DF_TRAINED[DF_TRAINED['Churn']==label]['MonthlyCharges']
        ax.hist(data, bins=18, alpha=0.72, color=color, label=label, edgecolor=BG)
    ax.set_xlabel('Monthly Charges ($)'); ax.set_ylabel('Count')
    ax.set_title('Monthly Charges vs Churn', color=TEXT, fontsize=13)
    ax.legend(title='Churn', facecolor=CARD, edgecolor=MUTED, labelcolor=TEXT)
    ax.grid(True, axis='y')
    return fig_to_b64(fig)

def chart_contract():
    grp = DF_TRAINED.groupby(['Contract','Churn']).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(6,4))
    x = np.arange(len(grp))
    w = 0.38
    ax.bar(x - w/2, grp.get('No', 0), w, color=ACCENT, label='No Churn', edgecolor=BG)
    ax.bar(x + w/2, grp.get('Yes', 0), w, color=ACCENT2, label='Churn', edgecolor=BG)
    ax.set_xticks(x); ax.set_xticklabels(grp.index, rotation=10)
    ax.set_title('Contract Type vs Churn', color=TEXT, fontsize=13)
    ax.set_ylabel('Count')
    ax.legend(facecolor=CARD, edgecolor=MUTED, labelcolor=TEXT)
    ax.grid(True, axis='y')
    return fig_to_b64(fig)

def chart_feature_importance():
    fig, ax = plt.subplots(figsize=(6,5))
    colors = [ACCENT if v < IMPORTANCES.values.max()*0.6 else ACCENT2 for v in IMPORTANCES.values]
    bars = ax.barh(IMPORTANCES.index, IMPORTANCES.values, color=colors, edgecolor=BG)
    ax.set_title('Top Feature Importances', color=TEXT, fontsize=13)
    ax.set_xlabel('Importance')
    ax.grid(True, axis='x')
    for bar, val in zip(bars, IMPORTANCES.values):
        ax.text(val+0.001, bar.get_y()+bar.get_height()/2,
                f'{val:.3f}', va='center', fontsize=8, color=TEXT)
    return fig_to_b64(fig)

def chart_confusion_matrix():
    fig, ax = plt.subplots(figsize=(4.5,4))
    sns.heatmap(CM, annot=True, fmt='d', ax=ax,
                cmap=sns.color_palette([CARD, ACCENT], as_cmap=True),
                linewidths=2, linecolor=BG,
                annot_kws={'size': 14, 'color': TEXT, 'weight': 'bold'})
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    ax.set_xticklabels(['No Churn','Churn'], color=TEXT)
    ax.set_yticklabels(['No Churn','Churn'], color=TEXT, rotation=0)
    ax.set_title('Confusion Matrix', color=TEXT, fontsize=13)
    return fig_to_b64(fig)

def chart_roc():
    fig, ax = plt.subplots(figsize=(5,4))
    ax.plot(FPR, TPR, color=ACCENT, lw=2.5, label=f'ROC (AUC={AUC/100:.2f})')
    ax.plot([0,1],[0,1], color=MUTED, lw=1.5, linestyle='--', label='Random')
    ax.fill_between(FPR, TPR, alpha=0.12, color=ACCENT)
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve', color=TEXT, fontsize=13)
    ax.legend(facecolor=CARD, edgecolor=MUTED, labelcolor=TEXT)
    ax.grid(True)
    return fig_to_b64(fig)

def chart_internet_churn():
    grp = DF_TRAINED.groupby(['InternetService','Churn']).size().unstack(fill_value=0)
    pct = (grp.T / grp.sum(axis=1) * 100).T
    fig, ax = plt.subplots(figsize=(6,4))
    x = np.arange(len(pct))
    w = 0.38
    ax.bar(x - w/2, pct.get('No',0), w, color=GREEN, label='No Churn', edgecolor=BG)
    ax.bar(x + w/2, pct.get('Yes',0), w, color=ACCENT2, label='Churn', edgecolor=BG)
    ax.set_xticks(x); ax.set_xticklabels(pct.index, rotation=10)
    ax.set_title('Internet Service vs Churn %', color=TEXT, fontsize=13)
    ax.set_ylabel('%')
    ax.legend(facecolor=CARD, edgecolor=MUTED, labelcolor=TEXT)
    ax.grid(True, axis='y')
    return fig_to_b64(fig)

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/api/overview')
def overview():
    total    = len(DF_TRAINED)
    churned  = int((DF_TRAINED['Churn']=='Yes').sum())
    retained = total - churned
    avg_tenure = round(DF_TRAINED['tenure'].mean(), 1)
    avg_monthly = round(DF_TRAINED['MonthlyCharges'].mean(), 2)
    return jsonify({
        'total': total, 'churned': churned, 'retained': retained,
        'churn_rate': round(churned/total*100,1),
        'accuracy': ACC, 'auc': AUC,
        'avg_tenure': avg_tenure, 'avg_monthly': avg_monthly,
        'precision': round(float(REP['1']['precision'])*100,1),
        'recall':    round(float(REP['1']['recall'])*100,1),
        'f1':        round(float(REP['1']['f1-score'])*100,1),
    })

@app.route('/api/charts')
def charts():
    return jsonify({
        'churn_dist':      chart_churn_dist(),
        'tenure_churn':    chart_tenure_churn(),
        'monthly_charges': chart_monthly_charges(),
        'contract':        chart_contract(),
        'feature_imp':     chart_feature_importance(),
        'confusion':       chart_confusion_matrix(),
        'roc':             chart_roc(),
        'internet':        chart_internet_churn(),
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json
    row = {
        'gender':           data.get('gender','Male'),
        'SeniorCitizen':    int(data.get('SeniorCitizen', 0)),
        'Partner':          data.get('Partner','No'),
        'Dependents':       data.get('Dependents','No'),
        'tenure':           float(data.get('tenure', 12)),
        'PhoneService':     data.get('PhoneService','Yes'),
        'MultipleLines':    data.get('MultipleLines','No'),
        'InternetService':  data.get('InternetService','DSL'),
        'OnlineSecurity':   data.get('OnlineSecurity','No'),
        'TechSupport':      data.get('TechSupport','No'),
        'Contract':         data.get('Contract','Month-to-month'),
        'PaperlessBilling': data.get('PaperlessBilling','Yes'),
        'PaymentMethod':    data.get('PaymentMethod','Electronic check'),
        'MonthlyCharges':   float(data.get('MonthlyCharges', 70)),
        'TotalCharges':     float(data.get('TotalCharges', 1000)),
    }
    cat_cols = ['gender','Partner','Dependents','PhoneService','MultipleLines',
                'InternetService','OnlineSecurity','TechSupport','Contract',
                'PaperlessBilling','PaymentMethod']
    num_cols = ['SeniorCitizen','tenure','MonthlyCharges','TotalCharges']
    feat = []
    for col in cat_cols:
        le = LE_DICT[col]
        val = row[col]
        if val not in le.classes_:
            val = le.classes_[0]
        feat.append(le.transform([val])[0])
    for col in num_cols:
        feat.append(row[col])
    X = SCALER.transform([feat])
    prob = float(MODEL.predict_proba(X)[0][1])
    pred = 'Churn' if prob >= 0.5 else 'No Churn'

    # Save to SQLite
    conn = sqlite3.connect(DB_PATH)
    conn.execute("INSERT INTO predictions (input_data, churn_prob, prediction) VALUES (?,?,?)",
                 (json.dumps(row), prob, pred))
    conn.commit(); conn.close()

    # Risk factors
    risks = []
    if row['Contract'] == 'Month-to-month': risks.append('Month-to-month contract')
    if row['tenure'] < 12:                  risks.append('Low tenure (<12 months)')
    if row['MonthlyCharges'] > 70:          risks.append('High monthly charges')
    if row['InternetService'] == 'Fiber optic': risks.append('Fiber optic service')
    if row['PaymentMethod'] == 'Electronic check': risks.append('Electronic check payment')

    return jsonify({'probability': round(prob*100,1), 'prediction': pred, 'risk_factors': risks})

@app.route('/api/upload', methods=['POST'])
def upload():
    global ACC, AUC, REP, CM, FPR, TPR, IMPORTANCES, DF_TRAINED
    f = request.files.get('file')
    if not f: return jsonify({'error': 'No file'}), 400
    try:
        df = pd.read_csv(f)
        required = {'Churn','tenure','MonthlyCharges','TotalCharges'}
        if not required.issubset(df.columns):
            return jsonify({'error': f'Missing columns: {required - set(df.columns)}'}), 400
        ACC, AUC, REP, CM, FPR, TPR, IMPORTANCES, DF_TRAINED = train_model(df)
        return jsonify({'message': f'Model retrained on {len(df)} rows. Accuracy: {ACC}%'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/history')
def history():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT timestamp, churn_prob, prediction FROM predictions ORDER BY id DESC LIMIT 20").fetchall()
    conn.close()
    return jsonify([{'timestamp': r[0], 'prob': round(r[1]*100,1), 'prediction': r[2]} for r in rows])

if __name__ == '__main__':
    app.run(debug=True, port=5050)
