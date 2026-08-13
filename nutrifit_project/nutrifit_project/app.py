from difflib import get_close_matches
import string
from flask import Flask, render_template, request, jsonify, redirect, url_for, session
import pandas as pd
import numpy as np
import os
import csv
import re
from datetime import datetime

# ML / NLP imports
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords as nltk_stopwords
import string
from difflib import get_close_matches


app = Flask(__name__)
app.secret_key = 'nutrifit_secret_key_2024'

nltk.download('punkt')
nltk.download('stopwords')

data = pd.read_excel(r"C:\Users\HP\Desktop\Harmandeep AI-NUTRITION RECOMMENDATION SYSTEM\nutrifit_project\nutrifit_project\chatbot.xlsx")
data = data.dropna(subset=['question', 'answer'])
stop_words = set(nltk_stopwords.words('english'))

# ─── File paths ────────────────────────────────────────────────────────────────
USERS_CSV      = 'data/users.csv'
FEEDBACK_CSV   = 'data/feedback.csv'
DIET_PLANS_CSV = 'data/diet_plans.csv'
CHATBOT_XlSX= 'chatbot.xlsx'

# ─── Ensure data directory and CSV files exist ─────────────────────────────────
os.makedirs('data', exist_ok=True)

def ensure_csv(path, headers):   
    
     if not os.path.exists(path):
        with open(path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)

ensure_csv(USERS_CSV,      ['name', 'email', 'password', 'created_at'])
ensure_csv(FEEDBACK_CSV,   ['name', 'email', 'rating', 'message', 'created_at'])
ensure_csv(DIET_PLANS_CSV, ['name', 'age', 'weight', 'height', 'preference', 'disease', 'bmi', 'plan_type', 'created_at'])

# ─── Load chatbot Q&A ──────────────────────────────────────────────────────────
def load_chatbot_data():
    try:
        df = pd.read_excel(CHATBOT_XlSX)
        return df
    except:
        return pd.DataFrame(columns=['question', 'answer'])


def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    tokens = word_tokenize(text.lower())
    tokens = [t for t in tokens if t not in stop_words and t not in string.punctuation] # type: ignore
    return " ".join(tokens)

questions = data['question'].apply(preprocess_text).tolist()
answers = data['answer'].tolist()

def train_bmi_model():
    """
    Train a Logistic Regression that predicts BMI category.
    We generate synthetic training data so the model works without a real dataset.
    """
    np.random.seed(42)
    n = 500

    # Simulate (height_cm, weight_kg, age) → bmi → category
    heights = np.random.uniform(150, 195, n)
    weights = np.random.uniform(40, 120, n)
    ages    = np.random.uniform(15, 70, n)
    bmis    = weights / (heights / 100) ** 2

    categories = []
    for b in bmis:
        if   b < 18.5: categories.append(0)   # Underweight
        elif b < 25:   categories.append(1)   # Normal
        elif b < 30:   categories.append(2)   # Overweight
        else:          categories.append(3)   # Obese

    X = np.column_stack([heights, weights, ages, bmis])
    y = np.array(categories)

    model = LogisticRegression(max_iter=10000, random_state=42)
    model.fit(X, y)
    return model

bmi_model = train_bmi_model()
bmi_labels = {0: 'Underweight', 1: 'Normal Weight', 2: 'Overweight', 3: 'Obese'}

# ─── Diet & workout plan generator ────────────────────────────────────────────
def generate_diet_plan(age, weight, height, preference, disease, bmi):
    age    = int(age)
    weight = float(weight)
    bmi    = float(bmi)
    disease = disease.lower() if disease else ''

    # --- Calorie estimation (Mifflin-St Jeor for average) ---
    if bmi < 18.5:
        daily_calories = int(weight * 35)
        goal = "Weight Gain"
    elif bmi < 25:
        daily_calories = int(weight * 30)
        goal = "Weight Maintenance"
    elif bmi < 30:
        daily_calories = int(weight * 25)
        goal = "Weight Loss"
    else:
        daily_calories = int(weight * 22)
        goal = "Significant Weight Loss"

    # Disease adjustments
    disease_note = ''
    if 'diabetes' in disease or 'diabetic' in disease:
        disease_note = '⚠️ Diabetic Plan: Low glycemic index foods, avoid sugar and refined carbs, monitor carb intake.'
        daily_calories = min(daily_calories, 1800)
    elif 'hypertension' in disease or 'bp' in disease or 'blood pressure' in disease:
        disease_note = '⚠️ Hypertension Plan: Low sodium diet, DASH principles, avoid processed and salty foods.'
    elif 'thyroid' in disease:
        disease_note = '⚠️ Thyroid Plan: Include iodine-rich foods, avoid raw cruciferous vegetables in excess.'
    elif 'cholesterol' in disease:
        disease_note = '⚠️ High Cholesterol Plan: Limit saturated fats, include omega-3 foods and soluble fibre.'

    # Meal plans
    is_veg = preference.lower() in ('vegetarian', 'veg')

    if is_veg:
        meals = {
            'Breakfast': f'Oats porridge (1 bowl) + 1 banana + 1 glass milk — ~{int(daily_calories*0.25)} kcal',
            'Mid-Morning Snack': 'Mixed nuts (handful) + 1 fruit — ~150 kcal',
            'Lunch': f'Brown rice (1 cup) + Dal (1 cup) + Mixed vegetables + Salad — ~{int(daily_calories*0.35)} kcal',
            'Evening Snack': 'Roasted chickpeas + Green tea — ~150 kcal',
            'Dinner': f'2 Whole wheat rotis + Paneer curry (100g) + Vegetable soup — ~{int(daily_calories*0.30)} kcal',
            'Post-Dinner': '1 cup low-fat curd or buttermilk — ~80 kcal',
        }
        protein_sources = 'Paneer, Lentils, Chickpeas, Soya chunks, Greek Yogurt, Quinoa'
    else:
        meals = {
            'Breakfast': f'3 scrambled eggs + 2 whole wheat toast + 1 glass milk — ~{int(daily_calories*0.25)} kcal',
            'Mid-Morning Snack': '1 protein shake + 1 banana — ~200 kcal',
            'Lunch': f'Grilled chicken (150g) + Brown rice (1 cup) + Salad — ~{int(daily_calories*0.35)} kcal',
            'Evening Snack': 'Boiled eggs (2) + Green tea — ~160 kcal',
            'Dinner': f'Fish (150g) / Chicken curry + 2 rotis + Vegetables — ~{int(daily_calories*0.30)} kcal',
            'Post-Dinner': '1 cup low-fat curd — ~80 kcal',
        }
        protein_sources = 'Chicken, Fish, Eggs, Turkey, Low-fat Dairy, Whey Protein'

    # Age-based notes
    age_note = ''
    if age < 18:
        age_note = '📌 Teen Plan: Include extra calcium (milk, dairy) and iron-rich foods for growth.'
    elif age > 50:
        age_note = '📌 Senior Plan: Focus on calcium, Vitamin D, and B12. Smaller, more frequent meals.'

    return {
        'goal': goal,
        'daily_calories': daily_calories,
        'meals': meals,
        'protein_sources': protein_sources,
        'disease_note': disease_note,
        'age_note': age_note,
        'water_intake': '8–10 glasses (2–2.5 L) per day',
    }

def generate_workout_plan(age, bmi, disease):
    age    = int(age)
    bmi    = float(bmi)
    disease = (disease or '').lower()

    if 'heart' in disease or 'cardiac' in disease:
        intensity = 'Low'
        cardio = 'Brisk walking 30 min'
        strength = 'Light bodyweight exercises only'
        note = '⚠️ Consult your cardiologist before starting any exercise program.'
    elif bmi >= 30 or 'knee' in disease or 'joint' in disease:
        intensity = 'Low-Medium'
        cardio = 'Swimming, cycling, or walking 30–45 min'
        strength = 'Chair squats, resistance bands, seated exercises'
        note = '⚠️ Low-impact exercises recommended. Avoid high-impact activities.'
    elif bmi < 18.5:
        intensity = 'Medium'
        cardio = 'Light jogging or cycling 20 min'
        strength = 'Compound lifts: squats, deadlifts, bench press — focus on muscle gain'
        note = '📌 Focus on strength training to build muscle mass.'
    else:
        intensity = 'Medium-High'
        cardio = 'Running / HIIT / Cycling 30–45 min'
        strength = 'Full body strength training: squats, lunges, push-ups, rows'
        note = '💪 Great baseline! Mix cardio and strength for best results.'

    if age > 50:
        intensity = 'Low-Medium'
        note += ' Focus on flexibility, balance, and joint-friendly movements.'

    weekly_plan = {
        'Monday':    f'Cardio — {cardio}',
        'Tuesday':   f'Strength — {strength} (Upper body focus)',
        'Wednesday': 'Active Rest — Yoga / Stretching / Light Walk 20 min',
        'Thursday':  f'Cardio — {cardio}',
        'Friday':    f'Strength — {strength} (Lower body focus)',
        'Saturday':  'Full Body Circuit or Sports Activity 45 min',
        'Sunday':    'Complete Rest — Sleep 8 hrs, light stretching',
    }

    return {
        'intensity': intensity,
        'weekly_plan': weekly_plan,
        'note': note,
        'warm_up': '5–10 min: jumping jacks, arm circles, leg swings, hip rotations',
        'cool_down': '5 min: static stretches, deep breathing',
    }

# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    user = session.get('user_name', None)
    return render_template('index.html', user=user)
@app.route('/diet-plan', methods=['GET', 'POST'])
def diet_plan():
    if request.method == 'POST':
        name       = request.form.get('name', '')
        age        = request.form.get('age', 25)
        weight     = request.form.get('weight', 70)
        height     = request.form.get('height', 170)
        preference = request.form.get('preference', 'Vegetarian')
        disease    = request.form.get('disease', 'None')

        # Calculate BMI
        h_m = float(height) / 100
        bmi = round(float(weight) / (h_m ** 2), 1)

        # ML BMI category prediction
        X_pred = np.array([[float(height), float(weight), float(age), bmi]])
        bmi_cat_idx = bmi_model.predict(X_pred)[0]
        bmi_category = bmi_labels[bmi_cat_idx]

        diet    = generate_diet_plan(age, weight, height, preference, disease, bmi)
        workout = generate_workout_plan(age, bmi, disease)

        # Save to CSV
        with open(DIET_PLANS_CSV, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([name, age, weight, height, preference, disease, bmi, diet['goal'], datetime.now()])

        return render_template('index.html',
                               show_diet_result=True,
                               diet=diet,
                               workout=workout,
                               bmi=bmi,
                               bmi_category=bmi_category,
                               user_name=name,
                               user=session.get('user_name'))

    return render_template('index.html', show_diet_form=True, user=session.get('user_name'))

@app.route('/bmi', methods=['GET', 'POST'])
def bmi_page():
    result = None
    if request.method == 'POST':
        age    = float(request.form.get('age', 25))
        weight = float(request.form.get('weight', 70))
        height = float(request.form.get('height', 170))
        h_m    = height / 100
        bmi    = round(weight / (h_m ** 2), 1)

        X_pred   = np.array([[height, weight, age, bmi]])
        cat_idx  = bmi_model.predict(X_pred)[0]
        category = bmi_labels[cat_idx]
        proba    = bmi_model.predict_proba(X_pred)[0]
        confidence = round(max(proba) * 100, 1)

        if   bmi < 18.5: color = '#3b82f6'
        elif bmi < 25:   color = '#22c55e'
        elif bmi < 30:   color = '#f59e0b'
        else:            color = '#ef4444'

        result = {
            'bmi': bmi,
            'category': category,
            'color': color,
            'confidence': confidence,
            'age': age,
            'weight': weight,
            'height': height,
            'probabilities': {
                'Underweight': round(proba[0]*100, 1),
                'Normal':      round(proba[1]*100, 1),
                'Overweight':  round(proba[2]*100, 1),
                'Obese':       round(proba[3]*100, 1),
            }
        }
    return render_template('index.html', show_bmi=True, bmi_result=result, user=session.get('user_name'))

@app.route('/chatbot')
def chatbot():
    return render_template('index.html', show_chatbot=True, user=session.get('user_name'))

@app.route('/api/chat', methods=['POST'])
def get_response():
    user_msg = request.json['message']
    processed = preprocess_text(user_msg)
    match = get_close_matches(processed, questions, n=1, cutoff=0.4)
    if match:
        idx = questions.index(match[0])
        return jsonify({'response': answers[idx]})
    else:
        return jsonify({'response': "Sorry, I couldn't find an answer for that."})

@app.route('/trainer')
def trainer():
    trainers = [
        {'name': 'Rajesh Kumar',    
         'specialty': 'Weight Loss & Cardio',     
         'experience': '8 years',  
         'price': '₹499/session', 
         'phone': '+91-XXXXXXXXXX', 
         'upi': 'rajesh.trainer@upi'},
        {'name': 'Priya Sharma',    
         'specialty': 'Yoga & Flexibility',        
         'experience': '6 years',  
         'price': '₹399/session', 
         'phone': '+91-XXXXXXXXXX', 
         'upi': 'priya.yoga@upi'},
        {'name': 'Amit Singh',      
         'specialty': 'Bodybuilding & Strength',   
         'experience': '10 years', 
         'price': '₹599/session', 
         'phone': '+91-XXXXXXXXXX', 
         'upi': 'amit.fit@upi'},
        {'name': 'Neha Verma',      
         'specialty': 'Nutrition & Diet Coaching', 
         'experience': '5 years',  
         'price': '₹349/session', 
         'phone': '+91-XXXXXXXXXX', 
         'upi': 'neha.diet@upi'},
        {'name': 'Suresh Patel',    
         'specialty': 'HIIT & Functional Fitness', 
         'experience': '7 years',  
         'price': '₹449/session', 
         'phone': '+91-XXXXXXXXXX', 
         'upi': 'suresh.hiit@upi'},
        {'name': 'Kavita Reddy',    
         'specialty': 'Prenatal & Women Fitness',  
         'experience': '9 years',  
         'price': '₹499/session', 
         'phone': '+91-XXXXXXXXXX', 
         'upi': 'kavita.fit@upi'},
    ]
    return render_template('index.html', trainers=trainers,show_trainer=True,  user=session.get('user_name'))


@app.route('/api/unlock-trainer', methods=['POST'])
def unlock_trainer():
    try:
        data = request.get_json()
        trainer_name = data.get('name')

        trainers = {
            "Rajesh Kumar": "+91-9765432890",
            "Priya Sharma": "+91-923451600",
            "Amit Singh": "+91-9876543450",
            "Neha Verma": "+91-92345727880",
            "Suresh Patel": "+91-982647477",
            "Kavita Reddy": "+91-84983683638"
        }

        phone = trainers.get(trainer_name)

        if phone:
            return jsonify({"success": True, "phone": phone})
        else:
            return jsonify({"success": False})

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


@app.route('/feedback', methods=['GET', 'POST'])
def feedback():
    success = False
    if request.method == 'POST':
        name    = request.form.get('name', '')
        email   = request.form.get('email', '')
        rating  = request.form.get('rating', '5')
        message = request.form.get('message', '')
        with open(FEEDBACK_CSV, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([name, email, rating, message, datetime.now()])
        success = True
    return render_template('index.html', show_feedback=True, feedback_success=success, user=session.get('user_name'))

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    error = None
    if request.method == 'POST':
        name     = request.form.get('name', '').strip()
        email    = request.form.get('email', '').strip()
        password = request.form.get('password', '').strip()

        # Check if email already exists
        try:
            df = pd.read_csv(USERS_CSV)
            if email in df['email'].values:
                error = 'Email already registered. Please login.'
            else:
                with open(USERS_CSV, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([name, email, password, datetime.now()])
                session['user_name']  = name
                session['user_email'] = email
                return redirect(url_for('index'))
        except Exception:
            with open(USERS_CSV, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([name, email, password, datetime.now()])
            session['user_name']  = name
            session['user_email'] = email
            return redirect(url_for('index'))

    return render_template('index.html', show_signup=True, signup_error=error, user=session.get('user_name'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        email    = request.form.get('email', '').strip()
        password = request.form.get('password', '').strip()
        try:
            df = pd.read_csv(USERS_CSV)
            user_row = df[(df['email'] == email) & (df['password'] == password)]
            if not user_row.empty:
                session['user_name']  = user_row.iloc[0]['name']
                session['user_email'] = email
                return redirect(url_for('index'))
            else:
                error = 'Invalid email or password. Please try again or sign up.'
        except Exception:
            error = 'No users found. Please sign up first.'

    return render_template('index.html', show_login=True, login_error=error, user=session.get('user_name'))

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True, port=5000)























 # df = load_chatbot_data()
    # if df.empty:
    #     return "I'm sorry, I don't have enough training data yet. Please ask about diet, nutrition, or fitness!"

    # user_tokens = preprocess(user_input)
    # best_score  = 0
    # best_answer = None

    # for _, row in df.iterrows():
    #     q_tokens = preprocess(str(row['question']))
    #     if not q_tokens:
    #         continue
    #     intersection = user_tokens & q_tokens
    #     union        = user_tokens | q_tokens
    #     score = len(intersection) / len(union) if union else 0
    #     if score > best_score:
    #         best_score  = score
    #         best_answer = str(row['answer'])

    # if best_score > 0.05:
    #     return best_answer

    # # keyword fallback
    # text_lower = user_input.lower()
    # fallbacks = {
    #     ('bmi', 'body mass'):
    #         "BMI (Body Mass Index) is calculated as weight(kg) / height(m)². "
    #         "Below 18.5 = Underweight, 18.5-24.9 = Normal, 25-29.9 = Overweight, 30+ = Obese.",
    #     ('protein', 'muscle'):
    #         "Good protein sources include chicken, fish, eggs, lentils, paneer, tofu, and Greek yogurt. "
    #         "Aim for 1.6–2.2 g per kg of body weight.",
    #     ('weight loss', 'lose weight', 'fat'):
    #         "For weight loss: maintain a calorie deficit, eat whole foods, limit sugar, and exercise regularly. "
    #         "Cardio + strength training is the best combo.",
    #     ('diet', 'eat', 'food', 'nutrition'):
    #         "A balanced diet includes carbohydrates, proteins, healthy fats, vitamins, and minerals. "
    #         "Eat plenty of vegetables, fruits, whole grains, and lean protein.",
    #     ('workout', 'exercise', 'gym', 'training'):
    #         "A good workout plan combines cardio (3×/week) and strength training (3×/week) with rest days. "
    #         "Always warm up and cool down.",
    #     ('water', 'hydration'):
    #         "Drink 8–10 glasses (2–2.5 litres) of water daily. More during exercise or hot weather.",
    #     ('hello', 'hi', 'hey', 'namaste'):
    #         "Hello! I'm your NutriFit AI Assistant 🥗 Ask me anything about diet, nutrition, BMI, or workouts!",
    # }
    # for keys, answer in fallbacks.items():
    #     if any(k in text_lower for k in keys):
    #         return answer

    # return ("I'm not sure about that. Try asking about diet plans, workout routines, BMI, "
    #         "protein intake, weight loss, or healthy eating!")

# ─── BMI + Logistic Regression model ──────────────────────────────────────────