import pickle

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

print("Enter symptoms (1 = Yes, 0 = No)")

fever = int(input("Fever: "))
cough = int(input("Cough: "))
headache = int(input("Headache: "))
fatigue = int(input("Fatigue: "))
body_pain = int(input("Body Pain: "))

data = [[fever, cough, headache, fatigue, body_pain]]

prediction = model.predict(data)

print("Predicted Disease:", prediction[0])
