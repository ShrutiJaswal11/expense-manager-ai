# ai_routes.py
import os, joblib, sqlite3, pandas as pd, numpy as np
from flask import Blueprint, jsonify, request
from models import db, Transaction, Category, User # Models from models.py
from sqlalchemy import func, extract # func and extract from SQLAlchemy itself
from flask import session
from flask import Blueprint, jsonify, request, session # Ensure session is imported
from datetime import date
from dateutil.relativedelta import relativedelta

bp = Blueprint('ai', __name__, url_prefix='/api/ai')

class AnomalyFallback:
    """Simple fallback anomaly model with predict method returning all normal (1)."""
    def predict(self, X):
        import numpy as _np
        n = len(X) if hasattr(X, '__len__') else 0
        return _np.ones(n, dtype=int)

BASE_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, 'models')
FORECAST_MODEL_PATH = os.path.join(MODEL_DIR, 'gb_forecast.joblib')
ANOMALY_MODEL_PATH = os.path.join(MODEL_DIR, 'iso_anomaly.joblib')

_forecast_model = None
_iso_model = None
def load_models():
    global _forecast_model, _iso_model
    if _forecast_model is None:
        _forecast_model = joblib.load(FORECAST_MODEL_PATH)
    if _iso_model is None:
        _iso_model = joblib.load(ANOMALY_MODEL_PATH)
    return _forecast_model, _iso_model

def get_db_df(query):
    conn = sqlite3.connect(os.path.join(BASE_DIR, 'expense_manager.db'))
    df = pd.read_sql(query, conn, parse_dates=['date'])
    conn.close()
    return df

@bp.route('/predict_next_month', methods=['GET'])
def predict_next_month():
    forecast_model, _ = load_models()
    user_id = request.args.get('user_id', type=int)
    if not user_id:
        return jsonify({"error": "user_id required"}), 400
    tx = get_db_df('SELECT * FROM "transaction"')
    tx = tx[tx['type'].str.lower()=='expense']
    tx['date'] = pd.to_datetime(tx['date'])
    tx['year'] = tx['date'].dt.year
    tx['month'] = tx['date'].dt.month
    agg = tx.groupby(['user_id','category_id','year','month'], as_index=False).agg(total_amount=('amount','sum'))
    last = agg[agg['user_id']==user_id].sort_values(['category_id','year','month']).groupby('category_id').tail(1)
    preds = []
    for _, row in last.iterrows():
        prev_amount_1 = row['total_amount']
        prev_amount_2 = 0
        prev_amount_3 = 0
        rolling_mean_3 = row['total_amount']
        month = int(row['month'])
        year = int(row['year'])
        month_sin = np.sin(2*np.pi*month/12)
        month_cos = np.cos(2*np.pi*month/12)
        X = [[year, month, month_sin, month_cos, prev_amount_1, prev_amount_2, prev_amount_3, rolling_mean_3]]
        pred = float(forecast_model.predict(X)[0])
        preds.append({
            "category_id": int(row['category_id']),
            "predicted_next_month": round(pred,2),
            "last_month_actual": round(float(prev_amount_1),2)
        })
    return jsonify({"user_id": user_id, "predictions": preds})

@bp.route('/anomalies', methods=['GET'])
def anomalies():
    _, iso_model = load_models()
    user_id = request.args.get('user_id', type=int)
    tx = get_db_df('SELECT * FROM "transaction"')
    if user_id:
        tx = tx[tx['user_id']==user_id]
    df = tx.copy()
    df['amount_log'] = np.log1p(df['amount'].abs())
    df['dow'] = pd.to_datetime(df['date']).dt.dayofweek
    df['hour'] = pd.to_datetime(df['date']).dt.hour
    X = df[['amount_log','dow','hour']]
    labels = iso_model.predict(X)
    df['anomaly'] = (labels==-1)
    res = df[df['anomaly']].sort_values('date', ascending=False).head(50)
    out = res[['id','description','amount','date','user_id','category_id']].to_dict(orient='records')
    return jsonify({"anomalies": out})

@bp.route('/recommendations', methods=['GET'])
def recommendations():
    # call the predict endpoint internally
    resp = predict_next_month()
    if resp.status_code != 200:
        return resp
    pred_resp = resp.get_json()
    preds = pred_resp.get('predictions', [])
    total_pred = sum([p['predicted_next_month'] for p in preds])
    conn = sqlite3.connect(os.path.join(BASE_DIR, 'expense_manager.db'))
    user_df = pd.read_sql(f"SELECT * FROM user WHERE id={pred_resp['user_id']}", conn)
    conn.close()
    monthly_income = float(user_df['monthly_income'].iloc[0]) if not user_df.empty else 0
    recs = []
    if monthly_income>0:
        if total_pred > monthly_income:
            diff = total_pred - monthly_income
            recs.append({
                "type":"overspend_alert",
                "message": f"Predicted spending next month ({total_pred:.2f}) exceeds your income ({monthly_income:.2f}) by {diff:.2f}. Consider reducing discretionary categories by at least 10-20%."
            })
        else:
            recs.append({
                "type":"on_track",
                "message": f"Good news — predicted spending ({total_pred:.2f}) is within your income ({monthly_income:.2f})."
            })
    else:
        recs.append({"type":"no_income_info","message":"Monthly income not set in profile."})
    for p in preds:
        if monthly_income>0 and p['predicted_next_month'] > 0.3*monthly_income:
            recs.append({
                "type":"category_high",
                "category_id": p['category_id'],
                "message": f"Category {p['category_id']} predicted to use {p['predicted_next_month']:.2f} (~{p['predicted_next_month']/monthly_income*100:.0f}% of income). Consider setting a budget."
            })
    return jsonify({"recommendations": recs, "predicted_total": total_pred})

@bp.route('/chat', methods=['POST'])
def api_ai_chat():
    user_id = session.get('user_id') 
    payload = request.json or {}
    msg = payload.get('message', '').lower()
    
    # ----------------------------------------------------
    # A. PRE-LOGIN GUIDANCE (for Home, Login, Register pages)
    # ----------------------------------------------------
    if not user_id:
        if 'login' in msg:
            reply = "**🔒 Logging In:**\n\n"
            reply += "1. Click the **Login** link in the top navigation.\n"
            reply += "2. Enter your **Username** and **Password**.\n"
            reply += "3. Click the **Login** button. If you see an error, double-check your credentials."
            return jsonify({'reply': reply})
        
        elif 'account' in msg or 'register' in msg:
            reply = "**✍️ Creating an Account:**\n\n"
            reply += "1. Click the **Register** link in the top right corner.\n"
            reply += "2. Choose a **Username** and secure **Password**.\n"
            reply += "3. Enter your starting **Monthly Income** (optional, but recommended for budgeting).\n"
            reply += "4. Click **Register** to begin tracking your expenses!"
            return jsonify({'reply': reply})
        
        elif 'what' in msg or 'purpose' in msg:
            reply = "**Welcome!** Expenso AI is a personal finance manager that uses Machine Learning to:\n"
            reply += "* **Forecast** your spending for the next month.\n"
            reply += "* Provide **actionable recommendations** to help you save more.\n"
            reply += "Please **Register** or **Login** to get started."
            return jsonify({'reply': reply})
        
        else:
            return jsonify({'reply': "I can help with guidance! Are you trying to **login** or **create an account**?"})

    # ----------------------------------------------------
    # B. POST-LOGIN GUIDANCE (Existing Logic for Dashboard/AI)
    # ----------------------------------------------------
    
    today = date.today()
    user = db.session.query(User).filter_by(id=user_id).first()
    monthly_income = user.monthly_income if user else 0.0

    # 1. Fetch current month's expenses and previous month's expenses
    current_month_expense = db.session.query(func.sum(Transaction.amount)).filter(
        Transaction.user_id==user_id, Transaction.type=='Expense',
        extract('year', Transaction.date)==today.year, extract('month', Transaction.date)==today.month
    ).scalar() or 0.0
    
    prev_month = today - relativedelta(months=1)
    prev_month_expense = db.session.query(func.sum(Transaction.amount)).filter(
        Transaction.user_id==user_id, Transaction.type=='Expense',
        extract('year', Transaction.date)==prev_month.year, extract('month', Transaction.date)==prev_month.month
    ).scalar() or 0.0


    # 2. Logic for Trends/Analysis
    if 'spend' in msg or 'increasing' in msg or 'trend' in msg:
        
        # Calculate increase/decrease vs. last month
        if prev_month_expense > 0:
            change_percent = ((current_month_expense - prev_month_expense) / prev_month_expense) * 100
        else:
            change_percent = 0 

        reply = "**📈 Spending Trend Analysis**\n\n"
        reply += f"Your expenses for **{today.strftime('%b %Y')}** currently stand at **₹{current_month_expense:,.2f}**.\n\n"
        
        if change_percent > 10:
            reply += f"**🚨 ALERT:** Your spending is **up {change_percent:.1f}%** compared to last month (₹{prev_month_expense:,.2f}). You should urgently review your recent **discretionary** expenses to avoid overspending.\n"
        elif change_percent < -10 and prev_month_expense > 0:
            reply += f"**✅ Great Job!** Your spending is **down {-change_percent:.1f}%** compared to last month. You are on track for higher savings!\n"
        elif change_percent >= -10 and change_percent <= 10:
            reply += f"**👍 Stable Trend:** Your spending is tracking closely with last month's totals. Keep logging transactions for an accurate picture.\n"
        else:
            reply += "Your spending is **stable** and tracking closely with last month's totals. Keep logging transactions for an accurate picture.\n"
        
        if monthly_income > 0:
            savings = monthly_income - current_month_expense
            if savings < 0:
                 reply += f"\n**Net Position:** You are currently over budget by ₹{-savings:,.2f} this month."
            else:
                 reply += f"\n**Net Position:** You have a potential savings/surplus of ₹{savings:,.2f}."
                 if savings > monthly_income * 0.15: 
                     reply += "\n**🌟 Great Job! Your predicted surplus is excellent. Keep it up!**"

        return jsonify({'reply': reply})
            
    # 3. Logic for Saving/Budgeting
    elif 'save' in msg or 'budget' in msg or 'how to' in msg:
        
        top_cats = db.session.query(Category.name, func.sum(Transaction.amount).label('total_spent'))\
            .join(Transaction).filter(
                Transaction.user_id==user_id, Transaction.type=='Expense',
                extract('year', Transaction.date)==today.year, extract('month', Transaction.date)==today.month
            ).group_by(Category.name).order_by(func.sum(Transaction.amount).desc()).limit(3).all()

        current_month_total_expense = sum(c[1] for c in top_cats) if top_cats else 0
        
        # PROACTIVE POSITIVE MESSAGE: Low spending
        if monthly_income > 0 and current_month_total_expense < monthly_income * 0.4:
            reply = "**✨ You're Doing Great!**\n\n"
            reply += "Your current spending is low relative to your monthly income. Focus on maximizing your **Savings** category!\n"
            reply += "To explore a budget, ask me about your **spending trend** or check the **AI Budget** page for future forecasts."
            return jsonify({'reply': reply})
            

        if top_cats:
            reply = "**💰 Personalized Saving Recommendations**\n\n"
            reply += "Based on your spending this month, here are the top areas to focus on for savings:\n"
            reply += "\n| Category | Current Spend |\n|:---|---:|\n"
            
            for name, spent in top_cats:
                reply += f"| **{name}** | ₹{spent:,.2f} |\n"
            
            top_category_name = top_cats[0].name
            suggested_cut = top_cats[0].total_spent * 0.10
            
            reply += f"\n**Action Plan:** Focus on reducing spending in **{top_category_name}** by at least **₹{suggested_cut:,.2f}** to achieve immediate savings this month. Use the 'AI Budget' page for a machine learning forecast!"
            
            return jsonify({'reply': reply})
        else:
            return jsonify({'reply': "I can't provide tailored advice yet. Please record a few expense transactions first!"})

    # 4. Default/Fallback response (Post-Login)
    return jsonify({'reply': "I am Expenso AI Assistant. I specialize in analyzing your spending data.\n\n"
                            "Try asking me one of these questions:\n"
                            "* 'Is my **spending increasing**?'\n"
                            "* 'How can I **save money**?'\n"
                            "* 'Tell me my **expense trend**.'"})