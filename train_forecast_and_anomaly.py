# train_forecast_and_anomaly.py
import os
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime
import joblib

from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.dummy import DummyRegressor
from ai_routes import AnomalyFallback 

DB_PATH = os.path.join(os.path.dirname(__file__), 'expense_manager.db')
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)
FORECAST_MODEL_FILE = os.path.join(MODEL_DIR, 'gb_forecast.joblib')
ANOMALY_MODEL_FILE = os.path.join(MODEL_DIR, 'iso_anomaly.joblib')

def load_data():
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"Database not found at {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)
    tx = pd.read_sql('SELECT * FROM "transaction"', conn, parse_dates=['date'])
    conn.close()
    return tx

def prepare_monthly(tx):
    tx = tx.copy()
    # ensure date column
    tx['date'] = pd.to_datetime(tx['date'], errors='coerce')
    tx = tx[tx['date'].notnull()]
    # only expenses for forecasting
    if 'type' in tx.columns:
        expenses = tx[tx['type'].astype(str).str.lower() == 'expense'].copy()
    else:
        expenses = tx.copy()
    if expenses.empty:
        return pd.DataFrame()  # signal no data
    expenses['year'] = expenses['date'].dt.year
    expenses['month'] = expenses['date'].dt.month
    monthly = (expenses
               .groupby(['user_id','category_id','year','month'], as_index=False)
               .agg(total_amount=('amount','sum')))
    monthly = monthly.sort_values(['user_id','category_id','year','month'])
    # lag features per user+category
    def add_lags(g):
        g = g.copy()
        g['prev_amount_1'] = g['total_amount'].shift(1).fillna(0)
        g['prev_amount_2'] = g['total_amount'].shift(2).fillna(0)
        g['prev_amount_3'] = g['total_amount'].shift(3).fillna(0)
        g['rolling_mean_3'] = g['total_amount'].rolling(3, min_periods=1).mean().shift(1).fillna(0)
        return g
    monthly = monthly.groupby(['user_id','category_id']).apply(add_lags).reset_index(drop=True)
    monthly['month_sin'] = np.sin(2*np.pi*monthly['month']/12)
    monthly['month_cos'] = np.cos(2*np.pi*monthly['month']/12)
    return monthly

def train_forecaster(monthly):
    # if empty dataframe -> save dummy model
    if monthly.empty:
        print("No monthly expense data found. Saving DummyRegressor (predicts 0).")
        dummy = DummyRegressor(strategy="constant", constant=0.0)
        dummy.fit([[0]] , [0])  # trivial fit so it can be used
        joblib.dump(dummy, FORECAST_MODEL_FILE)
        return {"model":"dummy","mae":None, "trained_on":0}

    monthly = monthly.copy()
    monthly['target_next'] = monthly.groupby(['user_id','category_id'])['total_amount'].shift(-1)
    data = monthly.dropna(subset=['target_next'])
    if data.empty:
        print("Not enough (user,category,month) sequences to create a next-month target. Saving DummyRegressor (predicts last month).")
        # create a simple regressor that predicts prev_amount_1 (we'll wrap that as Dummy by training on prev_amount_1 -> target_next if any exists)
        # but since no rows to train on, fallback to constant 0
        dummy = DummyRegressor(strategy="constant", constant=0.0)
        dummy.fit([[0]] , [0])
        joblib.dump(dummy, FORECAST_MODEL_FILE)
        return {"model":"dummy","mae":None, "trained_on":0}

    features = ['year','month','month_sin','month_cos','prev_amount_1','prev_amount_2','prev_amount_3','rolling_mean_3']
    X = data[features].fillna(0)
    y = data['target_next'].astype(float)
    n_samples = len(X)
    print(f"Forecast training samples: {n_samples}")
    # if extremely small dataset, train on all (no split)
    if n_samples < 5:
        print("Very small dataset (<5). Training on all available data without holdout.")
        model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
        model.fit(X, y)
        joblib.dump(model, FORECAST_MODEL_FILE)
        # compute in-sample MAE for info
        preds = model.predict(X)
        mae = mean_absolute_error(y, preds) if len(y)>0 else None
        return {"model":"gb_trained_small", "mae":mae, "trained_on":n_samples}
    else:
        # normal training with split
        try:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42)
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            mae = mean_absolute_error(y_test, preds)
            joblib.dump(model, FORECAST_MODEL_FILE)
            return {"model":"gb_trained", "mae":mae, "trained_on":n_samples}
        except Exception as e:
            print("Training failed with exception:", e)
            print("Falling back to DummyRegressor (predicts 0).")
            dummy = DummyRegressor(strategy="constant", constant=0.0)
            dummy.fit([[0]],[0])
            joblib.dump(dummy, FORECAST_MODEL_FILE)
            return {"model":"dummy_on_error", "error":str(e), "trained_on":n_samples}



def train_anomaly(tx):
    if tx.empty:
        print("No transaction data available for anomaly detection. Saving fallback (no anomalies).")
        joblib.dump(AnomalyFallback(), ANOMALY_MODEL_FILE)
        return {"model":"fallback", "trained_on":0}

    df = tx.copy()
    df['amount_log'] = np.log1p(df['amount'].abs().fillna(0))
    df['dow'] = pd.to_datetime(df['date']).dt.dayofweek.fillna(0).astype(int)
    df['hour'] = pd.to_datetime(df['date']).dt.hour.fillna(0).astype(int)
    features = ['amount_log','dow','hour']
    X = df[features].values
    n_samples = X.shape[0]
    print(f"Anomaly training samples: {n_samples}")
    # IsolationForest needs several samples; choose threshold 10
    if n_samples < 10:
        print("Too few samples for IsolationForest (<10). Saving fallback model (no anomalies).")
        joblib.dump(AnomalyFallback(), ANOMALY_MODEL_FILE)
        return {"model":"fallback", "trained_on":n_samples}
    try:
        iso = IsolationForest(contamination=0.02, random_state=42)
        iso.fit(X)
        joblib.dump(iso, ANOMALY_MODEL_FILE)
        return {"model":"isolation_forest", "trained_on":n_samples}
    except Exception as e:
        print("Anomaly training failed:", e)
        joblib.dump(AnomalyFallback(), ANOMALY_MODEL_FILE)
        return {"model":"fallback_on_error", "error":str(e), "trained_on":n_samples}

if __name__ == '__main__':
    print("Loading data...")
    tx = load_data()
    monthly = prepare_monthly(tx)
    print("Starting forecast training...")
    f_res = train_forecaster(monthly)
    print("Forecast result:", f_res)
    print("Starting anomaly training...")
    a_res = train_anomaly(tx)
    print("Anomaly result:", a_res)
    print("TRAINING COMPLETE. Models saved in:", MODEL_DIR)
