import pandas as pd
import numpy as np

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

hours = train["hours_spent"]
ids = test["project_id"]

lhours = np.log1p(hours)
mean = lhours.mean()
p = np.expm1(mean)

predictions = [p] * len(ids)

df = pd.DataFrame({"project_id": ids, "hours_spent": predictions})

df.to_csv("predictions.csv", index=False)
