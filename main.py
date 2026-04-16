import re
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

TRAINING_DATA = [
    # Academic data
    ("Assignment 3 due Friday submit before midnight late penalty applies", "academic"),
    ("Midterm exam next Tuesday chapters 1 through 6 bring calculator", "academic"),
    ("Your grade has been updated check the portal homework score posted", "academic"),
    ("Class cancelled today Professor sick reschedule announced later", "academic"),
    ("Final exam schedule released December 15th hall room 204", "academic"),
    ("Lecture slides uploaded course portal download before class tomorrow", "academic"),
    ("Office hours changed to Thursday 3 PM email for appointment", "academic"),
    ("Project submission portal closes 11:59 PM no extensions granted", "academic"),
    ("Quiz on Monday covers arrays linked lists binary trees", "academic"),
    ("Research paper outline due next week citation format APA", "academic"),
    ("Lab report template attached submit via turnitin plagiarism check", "academic"),
    ("Attendance mandatory guest lecture industry professional visiting campus", "academic"),

    # Spam / Promotional data
    ("Congratulations you won free iPhone click link claim prize now", "spam"),
    ("Limited time offer 80 percent off buy now flash sale", "spam"),
    ("Hot singles in your area meet them tonight click here", "spam"),
    ("Make money fast work from home earn thousands daily easy", "spam"),
    ("Your account suspended verify immediately click this link urgent", "spam"),
    ("Cheap pills discount medication no prescription needed order online", "spam"),
    ("You are selected exclusive deal only 24 hours hurry", "spam"),
    ("FREE gift card survey complete win reward points redeem", "spam"),
    ("Nigerian prince money transfer need your bank account help", "spam"),
    ("Unbelievable deals electronics fashion shoes sale up to 90 off", "spam"),
    ("Weight loss secret doctors hate this one weird trick", "spam"),
    ("Casino bonus free spins win big jackpot play now", "spam"),

    # Scholarship data
    ("Merit scholarship application deadline December apply portal documents", "scholarship"),
    ("Financial aid package updated FAFSA review award letter attached", "scholarship"),
    ("Need-based grant available low income students apply before March", "scholarship"),
    ("Scholarship opportunity 5000 dollars STEM women engineering apply", "scholarship"),
    ("Tuition waiver program eligible students contact financial aid office", "scholarship"),
    ("Federal loan disbursement schedule spring semester account credited", "scholarship"),
    ("Work study position available campus library 10 hours per week", "scholarship"),
    ("Scholarship essay competition 1000 dollar prize 500 words topic leadership", "scholarship"),
    ("Graduate fellowship application research funding PhD students apply", "scholarship"),
    ("Emergency financial assistance fund available contact dean office", "scholarship"),

    # Campus Events data
    ("Coding club meeting Thursday 6 PM bring laptop beginners welcome", "events"),
    ("Cultural fest next Saturday food music performances all welcome", "events"),
    ("Student council election vote for your representative tomorrow", "events"),
    ("Sports tryouts basketball team Wednesday gym 4 PM", "events"),
    ("Hackathon registration open 24 hour event prizes cash", "events"),
    ("Photography club outing Sunday campus garden meet entrance", "events"),
    ("Free pizza debate club join us Tuesday room 101", "events"),
    ("Music auditions college band electric guitar drums vocalist needed", "events"),
    ("Volunteering drive blood donation camp Friday health center", "events"),
    ("TEDx event tickets free for students register link campus", "events"),
    ("Yoga meditation wellness session stress relief exam season", "events"),
    ("Annual tech symposium speakers from Google Microsoft Amazon attend", "events"),

    # Career / Internship data
    ("Software engineering internship summer 2024 apply before January Google", "career"),
    ("Campus placement drive TCS Infosys register resume portal", "career"),
    ("Career fair next week 50 companies attending formal attire", "career"),
    ("Resume workshop tomorrow career center free for all students", "career"),
    ("Job opening frontend developer part time remote flexible hours", "career"),
    ("Mock interview practice session with industry mentors register now", "career"),
    ("LinkedIn profile workshop build professional network career tips", "career"),
    ("Internship opportunity research lab professor looking undergraduate assistant", "career"),
    ("Graduate school application GRE prep session info session Wednesday", "career"),
    ("Coding interview preparation LeetCode contest winners prizes", "career"),

    # Social data
    ("Hey are you coming to the party Saturday night fun", "personal"),
    ("Happy birthday hope you have a wonderful day friend", "personal"),
    ("Can we meet for lunch tomorrow discuss project together", "personal"),
    ("Netflix recommendation just watched amazing series you should see", "personal"),
    ("Group study session library floor 3 tonight before exam", "personal"),
    ("Mom called check in she is worried about you", "personal"),
    ("Roommate rent payment due please transfer this month share", "personal"),
    ("Weekend trip planning mountains interested reply back quickly", "personal"),
    ("Thanks for helping me yesterday really appreciate your support", "personal"),
    ("Lost my keys campus did you find them please", "personal"),
]

CATEGORIES = {
    "academic":    "📚 Academic",
    "spam":        "🚫 Spam / Promotional",
    "scholarship": "💰 Scholarship ",
    "events":      "🎉 Campus Events / Clubs",
    "career":      "💼 Career / Internship",
    "personal":    "👤 Social",
}

URGENCY_KEYWORDS = {
    "high":   ["due", "deadline", "urgent", "immediately", "today", "tonight",
               "overdue", "final", "last chance", "expires", "submit now"],
    "medium": ["this week", "soon", "upcoming", "reminder", "register",
               "apply", "schedule", "tomorrow", "wednesday", "thursday", "friday"],
}

def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)          
    text = re.sub(r"\S+@\S+", " email ", text)                
    text = re.sub(r"\d+", " num ", text)                     
    text = re.sub(r"[^a-z\s]", " ", text)                     
    text = re.sub(r"\s+", " ", text).strip()
    return text


def detect_urgency(text: str) -> str:
    text_lower = text.lower()
    for kw in URGENCY_KEYWORDS["high"]:
        if kw in text_lower:
            return "🔴 High"
    for kw in URGENCY_KEYWORDS["medium"]:
        if kw in text_lower:
            return "🟡 Medium"
    return "🟢 Low"

def build_and_train():
    texts, labels = zip(*TRAINING_DATA)
    texts = [preprocess(t) for t in texts]

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    models = {
        "Naive Bayes (fast)": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("clf",   MultinomialNB(alpha=0.5)),
        ]),
        "Logistic Regression (accurate)": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("clf",   LogisticRegression(max_iter=1000, C=1.0)),
        ]),
    }

    best_model, best_acc = None, 0
    print("\n" + "═" * 55)
    print("  MODEL TRAINING & EVALUATION")
    print("═" * 55)

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        acc   = accuracy_score(y_test, preds)
        print(f"\n▸ {name}")
        print(f"  Accuracy : {acc*100:.1f}%")
        print(classification_report(y_test, preds, zero_division=0))
        if acc > best_acc:
            best_acc   = acc
            best_model = pipeline

    print(f"\n✔ Best model accuracy: {best_acc*100:.1f}%")
    print("═" * 55)
    return best_model

class EmailClassifier:
    def __init__(self):
        self.model = build_and_train()

    def classify(self, subject: str, body: str = "") -> dict:
        full_text   = f"{subject} {body}"
        processed   = preprocess(full_text)
        label       = self.model.predict([processed])[0]
        proba       = self.model.predict_proba([processed])[0]
        classes     = self.model.classes_
        confidence  = float(np.max(proba)) * 100

        top3 = sorted(zip(classes, proba), key=lambda x: -x[1])[:3]

        return {
            "category":   CATEGORIES.get(label, label),
            "raw_label":  label,
            "confidence": round(confidence, 1),
            "urgency":    detect_urgency(full_text),
            "top3":       [(CATEGORIES.get(c, c), round(p * 100, 1)) for c, p in top3],
        }

    def save(self, path="model.pkl"):
        with open(path, "wb") as f:
            pickle.dump(self.model, f)
        print(f"Model saved → {path}")

    def load(self, path="model.pkl"):
        with open(path, "rb") as f:
            self.model = pickle.load(f)
        print(f"Model loaded ← {path}")


def print_result(result: dict, subject: str):
    print(f"""
┌─────────────────────────────────────────────┐
│ Subject   : {subject[:43]:<43}
│ Category  : {result['category']:<43}
│ Urgency   : {result['urgency']:<43}│
│ Confidence: {result['confidence']:>5.1f}%
│ Top guesses:                                """)
    for cat, prob in result["top3"]:
        print(f"│   {cat:<30} {prob:>5.1f}%   ")
    print("└─────────────────────────────────────────────┘")

def main():
    classifier = EmailClassifier()

    test_emails = [
        {
            "subject": "Assignment 2 submission deadline is this Friday",
            "body":    "Please submit your code before 11:59 PM on Friday. Late submissions lose 10% per day.",
        },
        {
            "subject": "You WON a FREE iPhone 15! Click now",
            "body":    "Congratulations! You have been selected. Click the link to claim your prize today only!",
        },
        {
            "subject": "Merit Scholarship Application Open – Apply by Dec 15",
            "body":    "Students with GPA above 3.5 may apply for the $5,000 merit scholarship. Documents required.",
        },
        {
            "subject": "Hackathon this weekend – Register now!",
            "body":    "Join us for a 24-hour hackathon. Prizes worth $1000. All skill levels welcome. Free food!",
        },
        {
            "subject": "Summer Internship at Google – Applications open",
            "body":    "Software engineering intern positions available. Apply via the career portal before January 31.",
        },
        {
            "subject": "Study session tonight? Library floor 3",
            "body":    "Hey! Want to study together for the exam tomorrow? I'll be there from 7 PM.",
        },
    ]

    print("\n" + "═" * 55)
    print("  EMAIL CLASSIFICATION DEMO")
    print("═" * 55)
    for email in test_emails:
        result = classifier.classify(email["subject"], email["body"])
        print_result(result, email["subject"])

    print("\n" + "═" * 55)
    print("  INTERACTIVE MODE  (type 'quit' to exit)")
    print("═" * 55)
    while True:
        print()
        subject = input("Enter email subject : ").strip()
        if subject.lower() in ("quit", "exit", "q"):
            print("Program Ended")
            break
        body = input("Enter email body    : ").strip()
        result = classifier.classify(subject, body)
        print_result(result, subject)


if __name__ == "__main__":
    main()
