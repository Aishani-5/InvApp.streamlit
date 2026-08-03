import os
import json
from PIL import Image
import pytesseract
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline
import os

def get_text_from_file(filepath):
    # If it's JSON
    if filepath.endswith('.json'):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data.get("full_text", "")
        except:
            return ""
    
    # If it's an image
    elif filepath.lower().endswith(('.png', '.jpg', '.jpeg')):
        try:
            img = Image.open(filepath).convert('L') # L = grayscale
            text = pytesseract.image_to_string(img, lang='eng')
            return text
        except Exception as e:
            print(f"[OCR ERROR] {filepath}: {e}")
            return ""
    return ""

def load_data(base_dir):
    texts = []
    labels = []
    
    for class_name in os.listdir(base_dir):
        class_path = os.path.join(base_dir, class_name)
        if not os.path.isdir(class_path):
            continue
        
        print(f"[INFO] Scanning class: {class_name}")
        count = 0
        for root, dirs, files in os.walk(class_path):
            for file in files:
                filepath = os.path.join(root, file)
                text = get_text_from_file(filepath)
                if text.strip():
                    texts.append(text)
                    labels.append(class_name)
                    count += 1
        
        print(f"  -> Loaded {count} files for '{class_name}'")

    print(f"\n[INFO] TOTAL SAMPLES LOADED: {len(texts)}")
    return texts, labels

def main():
    base_dir = r"C:\Users\User1\Desktop\dataset" # <-- CHANGE THIS TO YOUR FOLDER
    
    texts, labels = load_data(base_dir)
    
    if len(texts) < 10:
        print("Not enough data found. Check your path.")
        return

    df = pd.DataFrame({"text": texts, "label": labels})
    print("\n[INFO] Class Distribution:")
    print(df['label'].value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        df['text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
    )

    model = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1,2))),
        ('clf', SVC(kernel='linear'))
    ])

    print("\n[INFO] Training model...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\n[INFO] Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

if __name__ == "__main__":
    main()