# AI-Nutrition-recommendation-system

The **AI Nutrition Recommendation System** is a web-based application developed to provide personalized diet and workout recommendations based on user health details such as age, weight, height, BMI, and diseases. The system uses Machine Learning algorithms and Natural Language Processing (NLP) techniques to recommend healthy meal plans, workouts, and nutrition guidance.

The application also includes an AI chatbot that answers user queries related to nutrition, fitness, and diet plans.

---

# Features

* User Registration and Login System
* BMI Calculation
* Personalized Diet Recommendations
* Workout Recommendations
* Disease-Based Diet Suggestions
* AI Chatbot Support
* Trainer Appointment Module
* Feedback System
* Responsive User Interface
* Secure Data Handling

---

# Technologies Used

## Frontend

* HTML
* CSS
* JavaScript
* Bootstrap

## Backend

* Python
* Flask Framework

## Database / Data Storage

* CSV Files
* Pandas DataFrames

## Machine Learning Libraries

* Scikit-learn
* NumPy
* Pandas

## NLP Libraries

* NLTK
* Difflib

---

# Modules of the Project

## 1. User Authentication Module

This module handles:

* User Signup
* User Login
* Password Validation
* Session Management

## 2. BMI Prediction Module

Calculates Body Mass Index using user height and weight.

Formula Used:

BMI =Weight/Height

## 3. Diet Recommendation Module

Provides:

* Calorie-based meal plans
* Protein recommendations
* Weight loss diet
* Weight gain diet
* Balanced nutrition plans

## 4. Workout Recommendation Module

Suggests exercises based on:

* BMI
* Fitness goals
* User health condition

## 5. Disease Recommendation Module

Provides diet suggestions for:

* Diabetes
* Obesity
* High Blood Pressure
* Underweight conditions

## 6. AI Chatbot Module

The chatbot answers nutrition-related questions using:

* NLTK
* Tokenization
* Pattern Matching
* Dataset-based responses

## 7. Feedback Module

Stores user feedback for improving the system.

---

# Machine Learning Techniques Used

* Logistic Regression
* Decision Tree Algorithm
* Recommendation Logic
* Data Preprocessing
* Classification Techniques

---

# Dataset Files Used

| File Name    | Purpose                         |
| ------------ | ------------------------------- |
| chatbot.csv  | Chatbot question-answer dataset |
| user.csv     | Stores user details             |
| signup.csv   | Stores registration data        |
| feedback.csv | Stores feedback information     |

---

# Software Requirements

* Python 3.x
* VS Code
* Flask
* Web Browser

Install required packages using:

```bash
pip install flask pandas numpy scikit-learn nltk
```

---

# How to Run the Project

## Step 1: Clone the Repository

```bash
git clone <repository-link>
```

## Step 2: Open Project Folder

```bash
cd AI-Nutrition-Recommendation-System
```

## Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 4: Run Flask Application

```bash
python app.py
```

## Step 5: Open Browser

Open the following URL in browser:

```bash
http://127.0.0.1:5000/
```

---

# Project Structure

```bash
AI-Nutrition-Recommendation-System/
│
├── static/
├── datasets/
│   ├── user.csv
│   ├── feedback.csv
│   └── signup.csv
├── templates/
│   ├── index.html
├── app.py
├── chatbot.csv
├── requirements.txt
└── README.md
```

---

# Advantages of the System

* Personalized nutrition guidance
* User-friendly interface
* Time-saving recommendations
* Health improvement support
* AI-powered assistance
* Easy to use and maintain

---

# Future Enhancements

* Integration with real-time databases
* Mobile application development
* Voice assistant support
* Advanced Deep Learning models
* Real-time calorie tracking
* Online Trainer consultation feature

---

# Conclusion

The AI Nutrition Recommendation System is an intelligent healthcare and fitness support application that helps users maintain healthy eating habits and fitness routines. By combining Machine Learning, Flask, and NLP techniques, the system provides personalized recommendations and improves user experience through AI-based interaction.

---

# Author

**Project Developed By:**
Harmandeep

---

# License

This project is developed for educational and academic purposes.
