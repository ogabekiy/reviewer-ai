from flask import Flask, render_template, request, jsonify
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

app = Flask(__name__)

# Model va Tokenizer-ni yuklaymiz
MODEL_PATH = "./my_sentiment_model"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

LABELS = {0: "SALBIY (Tavsiya etmaydi) ❌", 1: "IJOBIY (Tavsiya etadi) ✅"}

@app.route("/")
def home():
    # Asosiy HTML sahifani ko'rsatish
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Frontend-dan kelgan matnni olish
    data = request.get_json()
    text = data.get("review", "")
    
    if not text:
        return jsonify({"error": "Matn kiritilmadi"}), 400
        
    # Model bashorati
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    
    prediction = torch.argmax(outputs.logits, dim=1).item()
    result = LABELS[prediction]
    
    # Natijani JSON formatida qaytarish
    return jsonify({"sentiment": result})

if __name__ == "__main__":
    app.run(debug=True, port=5000)