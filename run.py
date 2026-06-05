import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

print("O'qitilgan model yuklanmoqda...")
# Biz saqlagan papkadan model va tokenizer-ni chaqiramiz
model_path = "./my_sentiment_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

# Klassifikatsiya logikasini raqamdan matnga o'giramiz
labels = {0: "SALBIY (Tavsiya etmaydi) ❌", 1: "IJOBIY (Tavsiya etadi) ✅"}

def predict_sentiment(text):
    # Matnni neyron tarmoq tushunadigan tokenlarga o'giramiz
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    
    # Model bashorat qiladi
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Eng yuqori ehtimollikka ega klasni aniqlaymiz
    prediction = torch.argmax(outputs.logits, dim=1).item()
    return labels[prediction]

# --- USTOHGA JONLI KO'RSATISH QISMI ---
print("-" * 50)
print("Model tayyor! Pastdagi maydonga ixtiyoriy inglizcha sharh yozing:")
print("-" * 50)

# Ustozingiz darsda sharh kiritishi uchun jonli Input maydoni
user_text = input("Sharh matnini kiriting: ")
result = predict_sentiment(user_text)

print(f"\nModel tahlili natijasi: {result}")