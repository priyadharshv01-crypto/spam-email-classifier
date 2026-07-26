import joblib

model = joblib.load("spam_model.pkl")

while True:
    text = input("\nEnter message (or type 'exit'): ")
    if text.lower() == "exit":
        break

    pred = model.predict([text])[0]
    print("Spam" if pred == 1 else "Ham")