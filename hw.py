import tkinter as tk 
from tkinter import messagebox, filedialog 
import pandas as pd 
from sklearn.feature_extraction.text import CountVectorizer 
from sklearn.naive_bayes import MultinomialNB 

print("Symptom-Disease Collector") 
print("Your job is to educate the AI Doctor by listing a disease with it's symptom(s).") 

symptoms_list, disease_list = [], [] 
for i in range(1, 11): 
    row = input(f"Row {i} (symptoms, disease):") 
    if "," not in row: 
        print("Please include a comma; try again.") 
        continue 
    s, d = row.split(",", 1) 
    symptoms_list.append(s.strip()) 
    disease_list.append(d.strip()) 

print("\nNo. |Symptom(s) | Disease") 
print("-" * 44) 
for i, (s, d) in enumerate(zip(symptoms_list, disease_list), 1): 
    print(f"{i:>2} | {s[:22]:<22} | {d}") 

uniques = [] 
for d in disease_list: 
    if d not in uniques: 
        uniques.append(d) 

print(f"\nTotal rows: {len(symptoms_list)} | Unique Diseases: {len(uniques)}") 
print("Summary: Collected dataset in memory (lists only).") 

def train_model(): 
    global model, vectorizer, trained 
    file_path = filedialog.askopenfilename( 
        title="Select Training CSV", 
        filetypes=[("CSV Files", "*.csv")] 
    ) 
    if not file_path: 
        return 
    try: 
        data = pd.read_csv(file_path) 
        vectorizer = CountVectorizer() 
        x = vectorizer.fit_transform(data['symptoms']) 
        y = data['disease'] 
        model = MultinomialNB() 
        model.fit(x, y) 
        trained = True 
        messagebox.showinfo("Model Trained", "The AI Doctor has been trained successfully!") 
    except Exception as e: 
        messagebox.showerror("Error", f"Training failed: {str(e)}")
