import json
import pandas as pd

meta = json.load(open("model/metadata.json"))
print("FITUR YANG DIPAKAI:", meta["feature_cols"])

df = pd.read_csv("data/Final_Dataset_without_duplicate.csv")
dibuang = [c for c in df.columns if c not in meta["feature_cols"]]
print("KOLOM YANG TIDAK DIPAKAI:", dibuang)