#  AI Email Classifier using Ml

An intelligent command-line based email classification system that uses Machine Learning to automatically categorize emails and detect their urgency.

---

##  Features

-   Classifies emails into categories:
  - 📚 Academic  
  - 🚫 Spam / Promotional  
  - 💰 Scholarship  
  - 🎉 Campus Events / Clubs  
  - 💼 Career / Internship  
  - 👤 Personal  

    Detects urgency levels:
  - 🔴 High  
  - 🟡 Medium  
  - 🟢 Low  

   ### Displays:
  - Confidence score  
  - Top 3 predicted categories  

-  Uses multiple ML models and selects the best one automatically  
-  Fully executable via command line (CLI-based)  

---

##  Technologies Used

- Python  
- Scikit-learn  
- NumPy  
- Regex (`re`)  
- Pickle (for model saving/loading)  

---

##  How It Works

1. Data Preprocessing  
   - Converts text to lowercase  
   - Removes URLs, emails, numbers, and special characters  

2. Feature Extraction  
   - Uses TF-IDF Vectorizer to convert text into numerical features  

3. Model Training  
   - Trains two models:
     - Multinomial Naive Bayes  
     - Logistic Regression  
   - Selects the best model based on accuracy  

4. Prediction  
   - Classifies email category  
   - Calculates confidence score  
   - Shows top 3 predictions  

5. Urgency Detection  
   - Rule-based keyword detection  

---

##  Installation

pip install numpy scikit-learn

---

##  How to Run

python main.py

---

##  Demo Output

Subject   : Assignment deadline this Friday  
Category  : 📚 Academic  
Urgency   : 🔴 High  
Confidence: 95.2%  

Top guesses:  
   📚 Academic                 95.2%  
   💼 Career / Internship       3.1%  
   🎉 Campus Events / Clubs     1.7%  

---

##  Interactive Mode

After demo, the program enters interactive mode:

Enter email subject :  
Enter email body :  

Type 'quit' to exit.

---

##  Model Saving & Loading

Save model:
classifier.save("model.pkl")

Load model:
classifier.load("model.pkl")

---

##  Project Structure

AI-Email-Classifier/
│── main.py  
│── model.pkl  
│── README.md  

---

##  Future Improvements

- Use larger real-world datasets  
- Add Deep Learning models (LSTM, BERT)  
- Build a web or GUI interface  
- Integrate with real email APIs  

---

##  Project Objective

To build a smart system that helps users automatically organize and prioritize emails using Machine Learning techniques.

