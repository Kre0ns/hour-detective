from dataclasses import dataclass
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd

train = pd.read_csv("train.csv")
labels = np.log1p(train["hours_spent"])
features = (
    train.select_dtypes(include=["number", "bool"])
    .drop(["hours_spent", "log_hours"], axis=1)
    .astype(float)
)

test = pd.read_csv("test.csv")
test_features = test[features.columns].astype(float)


@dataclass
class Leaf:
    value: float


@dataclass
class Split:
    feature: str
    cutoff: float
    left: "Split | Leaf"
    right: "Split | Leaf"


def sse(y: np.ndarray):
    if y.size == 0:
        return 0
    return np.sum((y - y.mean()) ** 2)


def score_cut(feature: np.ndarray, labels: np.ndarray, cut):
    mask = feature <= cut
    left = labels[mask]
    right = labels[~mask]

    return sse(left) + sse(right)


def score_feature(feature: pd.Series, labels: pd.Series, cut_count=256):
    f = feature.to_numpy()
    l = labels.to_numpy()

    cuts = np.unique(np.nanquantile(f, np.linspace(0, 1, cut_count + 2)[1:-1]))

    best_cut = np.nan
    best_score = np.inf

    for cut in cuts:
        score = score_cut(f, l, cut)

        if score < best_score:
            best_cut = cut
            best_score = score

    return best_cut, best_score


def find_cut(features: pd.DataFrame, labels: pd.Series):
    best_feature = ""
    best_cut = np.nan
    best_score = np.inf

    for feature in features:
        cut, score = score_feature(features[feature], labels)

        if score < best_score:
            best_feature, best_cut, best_score = feature, cut, score

    return best_feature, best_cut, best_score


def build_tree(
    features: pd.DataFrame, labels: pd.Series, max_depth: int, min_leaf: int
):
    if max_depth <= 0 or len(labels) < min_leaf * 2:
        return Leaf(labels.mean())

    feature, cut, score = find_cut(features, labels)

    if score == np.inf:
        return Leaf(labels.mean())

    mask = features[feature] <= cut

    if mask.sum() < min_leaf or (~mask).sum() < min_leaf:
        return Leaf(labels.mean())

    left = build_tree(features[mask], labels[mask], max_depth - 1, min_leaf)
    right = build_tree(features[~mask], labels[~mask], max_depth - 1, min_leaf)

    return Split(feature, cut, left, right)


def predict_one(node: Split | Leaf, project: pd.Series) -> float:
    while isinstance(node, Split):
        feature = node.feature
        cut = node.cutoff

        if project[feature] <= cut:
            node = node.left
        else:
            node = node.right

    return node.value


def predict_many(node: Split | Leaf, features: pd.DataFrame):
    predictions = []

    for idx, row in features.iterrows():
        predictions.append(predict_one(node, row))

    return np.array(predictions)


tree = build_tree(features, labels, 5, 20)
predictions = predict_many(tree, test_features)
predictionsdf = pd.DataFrame(
    {"project_id": test["project_id"], "hours_spent": np.expm1(predictions)}
)

predictionsdf.to_csv("predictions.csv", index=False)
