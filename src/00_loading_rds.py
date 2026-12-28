import pyreadr
import pandas as pd

# ------------- LOADING DATA ---------------

result = pyreadr.read_r("../Data/paradf-v3.rds")
df = result[None] 

df.to_csv("../Data/speeches.csv", index=False, encoding="utf-8-sig")
