import os
from flask import Flask 
from flask import render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from models import db, User, Category, Transaction
from sqlalchemy import func, extract # ADD THIS LINE to fix NameErrors
from datetime import datetime, date
from dateutil.relativedelta import relativedelta
from functools import wraps # ADD or ensure this line is present
import pandas as pd
from ai_routes import bp as ai_bp
from datetime import date
from dateutil.relativedelta import relativedelta
from sklearn.dummy import DummyRegressor # required for checking dummy model
import joblib 
import numpy as np # required for GBR prediction logic
from models import db, Transaction, Category, User, func, extract
from sqlalchemy.orm import selectinload

# --- APP SETUP ---
basedir = os.path.abspath(os.path.dirname(__file__))
app = Flask(__name__) # Create the app object here
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(basedir, 'expense_manager.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-secret-key')
app.app_context().push()
# Bind the db object to the app object
db.init_app(app)



# --- DB init & default categories ---
with app.app_context():
    db.create_all()
    if not Category.query.first():
        defaults = ['Food & Dining', 'Travel', 'Rent', 'Miscellaneous', 'Savings', 'Utilities']
        for c in defaults:
            db.session.add(Category(name=c))
        db.session.commit()

app.register_blueprint(ai_bp)
# --- HELPERS ---
LOGINS_XLSX = os.path.join(basedir, 'logins.xlsx')
MODEL_DIR = os.path.join(basedir, 'models')
FORECAST_MODEL_FILE = os.path.join(MODEL_DIR, 'gb_forecast.joblib')

def save_login_to_excel(username):
    try:
        login_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        row = {"Username": username, "Login Time": login_time}
        if os.path.exists(LOGINS_XLSX):
            df = pd.read_excel(LOGINS_XLSX)
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        else:
            df = pd.DataFrame([row])
        df.to_excel(LOGINS_XLSX, index=False)
    except Exception as e:
        app.logger.warning("Could not save login to excel: %s", e)



# --- Security Decorator ---

def login_required(f):
    """Decorator to check if user is logged in."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function
# --- Machine Learning Logic (Prediction Function) ---
def load_gb_model_and_predict(user_id, db):
    """
    Load the Gradient Boosting model and generate predictions 
    for the next month based on the user's latest data.
    """
    if not os.path.exists(FORECAST_MODEL_FILE):
        return None, "Model file not found. Run train_forecast_and_anomaly.py first."

    try:
        forecast_model = joblib.load(FORECAST_MODEL_FILE)
    except Exception as e:
        return None, f"Could not load model: {e}"

    if isinstance(forecast_model, DummyRegressor):
        return None, "Model is a DummyRegressor (Insufficient training data). Need more data."

    # 1. Fetch the necessary data for the model's features
    tx_query = db.session.query(Transaction).filter(Transaction.user_id == user_id, Transaction.type == 'Expense').all()
    tx_data = [{
        'date': t.date, 'amount': t.amount, 'category_id': t.category_id, 'user_id': t.user_id
    } for t in tx_query]
    tx = pd.DataFrame(tx_data)
    
    if 'date' not in tx.columns or tx['date'].empty:
        return None, 'No transaction data available.'
    tx['date'] = pd.to_datetime(tx['date'], errors='coerce')
    tx = tx[tx['date'].notnull()]
    
    if tx.empty or len(tx['date'].dt.strftime('%Y-%m').unique()) < 3:
         return None, 'Insufficient data. Need at least 3 months of expenses for AI analysis.'

    # Prepare data for prediction (similar to prepare_monthly in train_forecast_and_anomaly.py)
    expenses = tx.copy()
    expenses['year'] = expenses['date'].dt.year
    expenses['month'] = expenses['date'].dt.month
    monthly = expenses.groupby(['user_id','category_id','year','month'], as_index=False).agg(total_amount=('amount','sum'))
    
    def add_lags_for_pred(g):
        g = g.copy().sort_values(['year','month'])
        g['prev_amount_1'] = g['total_amount'].shift(1).fillna(0)
        g['prev_amount_2'] = g['total_amount'].shift(2).fillna(0)
        g['prev_amount_3'] = g['total_amount'].shift(3).fillna(0)
        g['rolling_mean_3'] = g['total_amount'].rolling(3, min_periods=1).mean().shift(1).fillna(0)
        return g
    
    monthly = monthly.groupby(['user_id','category_id']).apply(add_lags_for_pred).reset_index(drop=True)
    
    # 2. Get the last record for each category for the user
    last_records = monthly[monthly['user_id']==user_id].sort_values(['category_id','year','month']).groupby('category_id').tail(1)

    # 3. Create prediction input for the NEXT month
    preds = []
    
    for _, row in last_records.iterrows():
        # Feature engineering for the next month
        next_month = row['month'] % 12 + 1
        next_year = row['year'] + (1 if next_month == 1 else 0)
        
        # Shift the current 'prev' features (the current month's actual becomes prev_amount_1 for the next month)
        features = [
            next_year,
            next_month,
            np.sin(2*np.pi*next_month/12),
            np.cos(2*np.pi*next_month/12),
            row['total_amount'], 
            row['prev_amount_1'],
            row['prev_amount_2'],
            (row['total_amount'] + row['prev_amount_1'] + row['prev_amount_2']) / 3
        ]
        
        X = [features]
        pred = float(forecast_model.predict(X)[0])
        
        preds.append({
            "category_id": int(row['category_id']),
            "predicted_next_month": round(max(0, pred), 2),
            "last_month_actual": round(float(row['total_amount']), 2)
        })

    return preds, "Success"

# --- ROUTES ---

@app.route('/')
def home():
    # show landing page (public)
    return render_template('home.html')

@app.route('/know_more')
def know_more():
    # Define a simple FAQs dictionary that the know_more.html template expects
    faqs = {
        'Account & Security': [
            {'question': 'Is my data secure?', 'answer': 'Yes, your data is stored securely in a local SQLite database, and passwords are hashed using werkzeug. We do not use external cloud storage for core data.'},
            {'question': 'What if I forget my password?', 'answer': 'Currently, there is no automatic password reset. Please contact support via the Contact/Query page.'}
        ],
        'Features & AI': [
            {'question': 'What does the AI Budget feature do?', 'answer': 'It uses a Gradient Boosting Regression model to forecast your next month\'s total expenses based on your historical spending and provides actionable recommendations to help you reach your savings goals.'},
            {'question': 'How many transactions do I need for AI prediction?', 'answer': 'The predictive model requires expense data from at least three distinct months to generate a reliable forecast.'}
        ]
    }
    # separate page (anchor previously caused BuildError)
    return render_template('know_more.html', faqs=faqs)

@app.route('/contact', methods=['GET', 'POST'])
def contact():
    # Define the administrator's email for the success message (even though no email is sent)
    ADMIN_EMAIL = 'jaswalmuskan24@gmail.com' 
    
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        message_body = request.form.get('message')
        
        try:
            # 1. Prepare data row
            rows = [{
                'Name': name, 
                'Email': email, 
                'Message': message_body, 
                'Time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }]
            
            contact_file = os.path.join(basedir, 'contacts.csv')
            df = pd.DataFrame(rows)
            
            # 2. Append to CSV file
            if os.path.exists(contact_file):
                # Append data without writing the header again
                df.to_csv(contact_file, mode='a', header=False, index=False)
            else:
                # Create file and write header
                df.to_csv(contact_file, index=False)
                
            flash(f'Thanks — your message has been received. The query has been saved locally for the administrator to review.', 'success')
            
        except Exception as e:
            app.logger.error("Contact save failed: %s", e)
            flash('Could not save the message due to a server error.', 'danger')
            
        return redirect(url_for('home'))
        
    return render_template('contact.html')
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username').strip()
        password = request.form.get('password').strip()
        income = request.form.get('income', '0').strip()
        try:
            income = float(income)
        except:
            income = 0.0
        if User.query.filter_by(username=username).first():
            flash('Username already taken', 'danger')
            return render_template('register.html')
        hashed = generate_password_hash(password)
        u = User(username=username, password=hashed, monthly_income=income)
        db.session.add(u); db.session.commit()
        flash('Registered — please log in', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username').strip()
        password = request.form.get('password').strip()
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            session['user_id'] = user.id
            session['username'] = user.username
            save_login_to_excel(username)   # save login
            flash(f'Welcome back, {user.username}', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'danger')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out', 'info')
    return redirect(url_for('home'))

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        flash('Please login first', 'warning')
        return redirect(url_for('login'))

    user_id = session['user_id']

    # totals
    income_total = db.session.query(func.sum(Transaction.amount)).filter_by(user_id=user_id, type='Income').scalar() or 0
    expense_total = db.session.query(func.sum(Transaction.amount)).filter_by(user_id=user_id, type='Expense').scalar() or 0
    net_balance = float(income_total) - float(expense_total)

    # category spending (pie)
    cat_data = db.session.query(Category.name, func.sum(Transaction.amount).label('total_spent'))\
        .join(Transaction).filter(Transaction.user_id==user_id, Transaction.type=='Expense')\
        .group_by(Category.name).order_by(func.sum(Transaction.amount).desc()).all()
    chart_labels = [c[0] for c in cat_data]
    chart_data = [float(c[1] or 0) for c in cat_data]

    # trend for last 6 months (monthly expense)
    trend_labels = []
    trend_values = []
    today = date.today()
    for i in range(5, -1, -1):
        m = today - relativedelta(months=i)
        trend_labels.append(m.strftime("%b %Y"))
        s = db.session.query(func.sum(Transaction.amount)).filter(
            Transaction.user_id==user_id, Transaction.type=='Expense',
            extract('year', Transaction.date)==m.year, extract('month', Transaction.date)==m.month
        ).scalar() or 0
        trend_values.append(float(s))

    # recent transactions
    recent_transactions = Transaction.query.filter_by(user_id=user_id).order_by(Transaction.date.desc()).limit(10).all()

    return render_template('dashboard.html',
                           income_total=income_total,
                           expense_total=expense_total,
                           net_balance=net_balance,
                           chart_labels=chart_labels,
                           chart_data=chart_data,
                           trend_labels=trend_labels,
                           trend_values=trend_values,
                           transactions=recent_transactions)

from datetime import datetime

@app.route('/add_transaction', methods=['GET', 'POST'])
def add_transaction():
    if 'user_id' not in session:
        flash('Please log in to add transactions.', 'warning')
        return redirect(url_for('login'))
    
    # Fetch categories for the form dropdown (SQLAlchemy)
    categories = Category.query.order_by(Category.name).all()

    if request.method == 'POST':
        user_id = session['user_id']
        description = request.form.get('description', '').strip() or 'No description'
        transaction_type = request.form.get('type', 'Expense')
        category_id_str = request.form.get('category')

        # parse amount
        try:
            amount = float(request.form.get('amount') or 0)
        except ValueError:
            flash('Invalid amount entered.', 'danger')
            return render_template('add_transaction.html', categories=categories)

        # parse date (if provided), otherwise use now()
        date_str = request.form.get('date', '')
        if date_str:
            try:
                # assume format YYYY-MM-DD from <input type="date">
                tx_date = datetime.strptime(date_str, '%Y-%m-%d')
            except ValueError:
                flash('Invalid date format.', 'danger')
                return render_template('add_transaction.html', categories=categories)
        else:
            tx_date = datetime.utcnow()

        # handle custom category (if you implemented custom field)
        custom_cat = request.form.get('custom_category', '').strip()
        if custom_cat:
            # check exists
            existing = Category.query.filter_by(name=custom_cat).first()
            if existing:
                category_id = existing.id
            else:
                new_cat = Category(name=custom_cat)
                db.session.add(new_cat)
                db.session.commit()
                category_id = new_cat.id
        else:
            try:
                category_id = int(category_id_str)
            except (TypeError, ValueError):
                flash('Please select a valid category or add a new one.', 'danger')
                return render_template('add_transaction.html', categories=categories)

        # create the transaction
        new_transaction = Transaction(
            user_id=user_id,
            description=description,
            amount=amount,
            type=transaction_type,
            category_id=category_id,
            date=tx_date
        )
        
        db.session.add(new_transaction)
        db.session.commit()
        
        flash('Transaction recorded successfully in ₹!', 'success')
        return redirect(url_for('dashboard'))

    # Provide current_date for HTML default (optional)
    current_date = datetime.utcnow().strftime('%Y-%m-%d')
    return render_template('add_transaction.html', categories=categories, current_date=current_date)



@app.route('/delete_transaction/<int:tx_id>', methods=['POST'])
def delete_transaction(tx_id):
    if 'user_id' not in session:
        return jsonify({'error':'auth'}), 403
    tx = Transaction.query.get_or_404(tx_id)
    if tx.user_id != session['user_id']:
        return jsonify({'error':'not_owner'}), 403
    db.session.delete(tx); db.session.commit()
    return jsonify({'ok':True})

@app.route('/manage_categories', methods=['GET','POST'])
def manage_categories():
    if 'user_id' not in session:
        flash('Login required', 'warning'); return redirect(url_for('login'))
    if request.method == 'POST':
        new_name = request.form.get('new_category_name','').strip()
        if not new_name:
            flash('Category name cannot be empty', 'danger')
        elif Category.query.filter(func.lower(Category.name) == new_name.lower()).first():
            flash('Category already exists', 'danger')
        else:
            c = Category(name=new_name)
            db.session.add(c); db.session.commit()
            flash(f'Category "{new_name}" added', 'success')
        return redirect(url_for('manage_categories'))
    cats = Category.query.order_by(Category.name).all()
    return render_template('manage_categories.html', categories=cats)

@app.route('/ai_budget')
@login_required
def ai_budget():
    user_id = session['user_id']
    user = db.session.get(User, user_id)
    monthly_income = user.monthly_income

    # 1. Generate GBR Predictions (the core AI part)
    predictions, status_message = load_gb_model_and_predict(user_id, db)
    
    ml_results = {
        'prediction_status': status_message,
        'forecast_amount': 0.0,
        'monthly_income': monthly_income,
        'recommendation_details': []
    }

    if status_message == 'Success':
        # Map category IDs to names
        category_map = {c.id: c.name for c in Category.query.all()}
        
        # Calculate Total Forecasted Expense
        total_forecast = sum(p['predicted_next_month'] for p in predictions)
        ml_results['forecast_amount'] = round(total_forecast, 2)
        
        # 2. Generate Recommendations (simple rule-based budget advice)
        savings_goal = monthly_income * 0.20
        predicted_saving = monthly_income - total_forecast
        
        if monthly_income > 0 and predicted_saving < savings_goal:
            required_cut = savings_goal - predicted_saving
            
            # Find categories with highest prediction
            predictions.sort(key=lambda x: x['predicted_next_month'], reverse=True)
            
            for p in predictions:
                category_name = category_map.get(p['category_id'], 'Unknown')
                # Exclude non-discretionary categories from cuts
                if category_name not in ['Rent', 'Utilities', 'Salary', 'Savings']:
                    target_category = category_name
                    # Recommend cutting up to 50% of the predicted amount, or the required cut amount
                    recommended_cut = round(min(p['predicted_next_month'] * 0.3, required_cut), 2)
                    
                    if recommended_cut > 0:
                        ml_results['recommendation_details'].append({
                            'category': target_category,
                            'current_average': round(p['last_month_actual'], 2), # Using last month's actual as a proxy for average
                            'reduction_amount': recommended_cut
                        })
                        break # Only show one main recommendation for simplicity

    # 3. Fetch recent transactions for context
    recent_transactions = db.session.execute(
        db.select(Transaction)
        .filter_by(user_id=user_id)
        .order_by(Transaction.date.desc())
        .limit(5)
        .options(selectinload(Transaction.category))
    ).scalars().all()

    return render_template('ai_budget.html', 
                           ml_results=ml_results,
                           recent_transactions=recent_transactions)
# --- RUN ---
if __name__ == '__main__':
    app.run(debug=True)
