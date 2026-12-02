import pandas as pd
import numpy as np
from xgboost import XGBRegressor

cat_cols = [
    "commit_cadence",
    "primary_language",
    "framework",
    "hosting_type",
    "project_category",
]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    new_df = df.copy()

    bool_cols = [
        "has_custom_art",
        "is_mobile_responsive",
        "is_multiplayer",
        "mentions_ai_api",
        "is_clone_or_tutorial",
    ]
    new_df[bool_cols] = new_df[bool_cols].astype(float)

    new_df["author_account_age_years"] = new_df["author_account_age_years"].map(
        {"1-2": 1, "3-5": 2, "<1": 0, "6+": 3}
    )
    new_df["author_prior_projects"] = new_df["author_prior_projects"].map(
        {"0": 0, "1-2": 1, "6+": 3, "3-5": 2}
    )

    new_df[cat_cols] = new_df[cat_cols].astype("category")

    return new_df


train = clean(pd.read_csv("train.csv"))

y = train["hours_spent"].apply(np.log1p)

X = train.drop(["hours_spent", "log_hours", "hours_bucket", "project_id"], axis=1)

test = clean(pd.read_csv("test.csv"))

for col in cat_cols:
    dtype = pd.CategoricalDtype(train[col].cat.categories)
    test[col] = test[col].astype(dtype)


model = XGBRegressor(
    n_estimators=350,
    learning_rate=0.05,
    max_depth=4,
    min_child_weight=150,
    subsample=0.9,
    colsample_bytree=0.8,
    enable_categorical=True,
    tree_method="hist",
    random_state=0,
)
model.fit(X, y)
preds = model.predict(test[X.columns])

predictions = pd.DataFrame(
    {"project_id": test["project_id"], "hours_spent": np.expm1(preds)}
)
predictions.to_csv("predictions.csv", index=False)
