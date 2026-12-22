"""KKBox 구독료와 해지의 관계를 로지스틱 회귀로 분석하는 코드

준비: 캐글 KKBox 대회에서 transactions_v2.csv, train_v2.csv 를 받아 raw 폴더에 넣는다.
실행: python analysis.py
결과: data/summary.csv (개인 정보가 없는 인원수 표), data/results.json (분석 결과)
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

RAW = sys.argv[1] if len(sys.argv) > 1 else "raw"
PRICES = [99, 100, 129, 149, 180]
SEED = 42


def fit(X, y):
    """로지스틱 회귀 학습. C를 아주 크게 해서 계수를 줄이는 규제를 거의 없앤다."""
    return LogisticRegression(C=1e6, max_iter=1000).fit(X, y)


# 1. 데이터 불러오기
trans = pd.read_csv(f"{RAW}/transactions_v2.csv")
label = pd.read_csv(f"{RAW}/train_v2.csv")
info = {"거래 수": len(trans), "정답이 있는 고객 수": len(label),
        "결측치 수": int(trans.isna().sum().sum() + label.isna().sum().sum())}

# 2. 전처리: 고객마다 마지막 거래만 남기고 해지 여부를 붙인다
last = (trans.sort_values(["transaction_date", "membership_expire_date"], kind="stable")
        .drop_duplicates("msno", keep="last"))
df = last.merge(label, on="msno")
info["합친 고객 수"] = len(df)
long_plan = df[df.payment_plan_days > 30]
info["30일 초과 요금제 해지율"] = float(long_plan.is_churn.mean())
info["30일 초과 요금제 고객 수"] = len(long_plan)

# 30일 요금제 중 고객이 많은 다섯 가지 구독료만 쓴다
df = df[(df.payment_plan_days == 30) & df.plan_list_price.isin(PRICES)].copy()
df = df.rename(columns={"plan_list_price": "price", "is_auto_renew": "auto",
                        "payment_method_id": "method", "is_churn": "churn"})
df["price10"] = df.price / 10          # 계수를 "10대만달러마다"로 읽기 위해
df = df[["price", "price10", "auto", "method", "churn"]].reset_index(drop=True)
info["분석한 고객 수"] = len(df)
info["평균 해지율"] = float(df.churn.mean())

# 3. 데이터 분할: 학습용 80%, 평가용 20% (해지 비율을 똑같이 맞춘다)
train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df.churn)
info["학습용"], info["평가용"] = len(train), len(test)

# 4. 학습
cols = ["price10", "auto"]
model = fit(train[cols], train.churn)
res = {"전체 모델": {"구독료 계수": float(model.coef_[0][0]), "자동 갱신 계수": float(model.coef_[0][1]),
                 "절편": float(model.intercept_[0])}}
for name, a in [("자동 갱신", 1), ("직접 갱신", 0)]:
    g = train[train.auto == a]
    m = fit(g[["price10"]], g.churn)
    # 결제 수단까지 같다고 보고 비교해도 결과가 유지되는지 확인
    D = pd.get_dummies(g.method, prefix="m", drop_first=True).astype(float)
    m2 = fit(pd.concat([g[["price10"]], D], axis=1), g.churn)
    res[name] = {"구독료 계수": float(m.coef_[0][0]), "절편": float(m.intercept_[0]),
                 "승산비": float(np.exp(m.coef_[0][0])),
                 "결제 수단을 맞춘 승산비": float(np.exp(m2.coef_[0][0])), "학습 인원": len(g)}
g = train[(train.auto == 0) & (train.price != 100)]
res["직접 갱신"]["100 제외 승산비"] = float(np.exp(fit(g[["price10"]], g.churn).coef_[0][0]))

# 5. 평가: 해지 확률이 평균 해지율보다 높으면 '해지 위험'으로 본다
prob = model.predict_proba(test[cols])[:, 1]
cut = train.churn.mean()
tn, fp, fn, tp = confusion_matrix(test.churn, prob > cut).ravel()
res["평가"] = {"기준 확률": float(cut), "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
             "정확도": float((tp + tn) / len(test)), "재현율": float(tp / (tp + fn)),
             "정밀도": float(tp / (tp + fp)), "AUC": float(roc_auc_score(test.churn, prob)),
             "모두 유지로 예측한 정확도": float(1 - test.churn.mean())}

# 6. 다중대치 실험: 원본에 결측치가 없으므로 학습용 구독료의 20%를 일부러 지우고 되살려 본다
rng = np.random.default_rng(SEED)
miss = rng.random(len(train)) < 0.2
truth = train.price10.to_numpy()


def coef_with(values):
    t = train.assign(price10=values)
    return float(fit(t[cols], t.churn).coef_[0][0])


mean_fill = np.where(miss, truth[~miss].mean(), truth)
key = train.groupby(["method", "auto", "churn"]).ngroup().to_numpy()
runs, hit = [], []
for _ in range(5):                      # 5번 반복해서 서로 다른 완성본 5개를 만든다
    filled = truth.copy()
    for k in np.unique(key):            # 결제 수단, 갱신 방식, 해지 여부가 같은 고객끼리 묶는다
        here = key == k
        donors, holes = truth[here & ~miss], here & miss
        if holes.sum():
            pool = donors if len(donors) else truth[~miss]
            pool = rng.choice(pool, len(pool))          # 뽑을 후보도 매번 다시 섞어 불확실성을 반영
            filled[holes] = rng.choice(pool, holes.sum())
    runs.append(coef_with(filled))
    hit.append(float((filled[miss] == truth[miss]).mean()))
res["다중대치"] = {"지운 비율": float(miss.mean()), "지운 개수": int(miss.sum()), "원본 계수": coef_with(truth),
               "평균대치 계수": coef_with(mean_fill), "다중대치 계수들": runs,
               "다중대치 평균 계수": float(np.mean(runs)), "맞힌 비율": float(np.mean(hit))}

# 7. 저장: 고객 아이디 없이 인원수만 남긴 표
df["split"] = np.where(df.index.isin(train.index), "train", "test")
summary = df.groupby(["split", "auto", "price"]).churn.agg(customers="size", churned="sum").reset_index()
summary.to_csv("data/summary.csv", index=False)
json.dump({"정보": info, "결과": res}, open("data/results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps({"정보": info, "결과": res}, ensure_ascii=False, indent=2))
