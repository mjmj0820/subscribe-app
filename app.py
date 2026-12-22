from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import streamlit as st
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

X = ["Charge Amount", "Contract", "Subscription Length", "Complains", "Minutes"]
KOR = ["요금 등급", "약정형", "가입 기간(개월)", "불만 제기", "통화 시간(분)"]
HELP = ["Frequency of use", "Frequency of SMS", "Distinct Called Numbers", "Customer Value", "Age", "Call Failure"]
PRICE, Y = "Charge Amount", "Churn"


@st.cache_data
def load():
    raw = pd.read_csv(Path(__file__).parent / "churn.csv")
    raw.columns = [" ".join(c.split()) for c in raw.columns]
    df = raw.drop_duplicates().reset_index(drop=True)  # 중복 행 제거
    df["Contract"] = (df["Tariff Plan"] == 2).astype(int)  # 약정형 1, 종량제 0
    df["Minutes"] = df["Seconds of Use"] / 60
    train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df[Y])
    return len(raw), df, train.reset_index(drop=True), test.reset_index(drop=True)


def fit(data):  # 로지스틱 회귀 학습
    return sm.Logit(data[Y], sm.add_constant(data[X].astype(float))).fit(disp=0)


def predict(model, data):
    return model.predict(sm.add_constant(data[X].astype(float), has_constant="add")).to_numpy()


@st.cache_data(show_spinner="빈칸을 만들고 채우는 중입니다")
def experiment(rate, repeat):
    train = load()[2]
    rows = []
    for r in range(repeat):
        mask = np.random.default_rng(1000 + r).random(len(train)) < rate
        miss = train.copy()
        miss.loc[mask, PRICE] = np.nan
        rows.append(["삭제", fit(miss.dropna()).params[PRICE]])
        rows.append(["평균 대치", fit(miss.fillna({PRICE: miss[PRICE].mean()})).params[PRICE]])
        coefs = []
        for k in range(5):  # 다중대치: 5번 채워 5번 분석하고 평균을 낸다
            imputer = IterativeImputer(sample_posterior=True, max_iter=20, random_state=100 * r + k)
            full, cols = miss.copy(), X + HELP + [Y]
            full[cols] = imputer.fit_transform(miss[cols])
            full[PRICE] = full[PRICE].clip(0, 10).round()
            coefs.append(fit(full).params[PRICE])
        rows.append(["다중대치", np.mean(coefs)])
    return pd.DataFrame(rows, columns=["방법", "요금 계수"])


st.set_page_config(page_title="구독 고객은 왜 떠나는가")
st.title("구독 고객은 왜 떠나는가")
st.caption("다중대치와 로지스틱 회귀로 본 통신 고객의 해지 요인 | 데이터: Iranian Churn (UCI, CC BY 4.0)")
n_raw, df, train, test = load()
model = fit(train)
tab1, tab2, tab3, tab4 = st.tabs(["데이터", "해지 확률", "모델 평가", "결측 처리 실험"])

with tab1:
    a, b, c = st.columns(3)
    a.metric("원본 고객 수", f"{n_raw:,}명")
    b.metric("중복 제거 후", f"{len(df):,}명")
    c.metric("해지율", f"{df[Y].mean() * 100:.1f}%")
    names = {"요금 등급": df[PRICE], "요금제": df["Contract"].map({0: "종량제", 1: "약정형"}),
             "불만 제기": df["Complains"].map({0: "없음", 1: "있음"})}
    choice = st.selectbox("변수를 골라 보세요", list(names))
    table = df.groupby(names[choice])[Y].agg(["mean", "count"])
    table["mean"] = (table["mean"] * 100).round(1)
    table.columns = ["해지율(%)", "고객 수"]
    table.index.name = choice
    st.bar_chart(table["해지율(%)"], x_label=choice, y_label="해지율(%)")
    st.dataframe(table)

with tab2:
    st.write("고객의 조건을 바꾸면 예측 해지 확률이 달라집니다.")
    price = st.slider("요금 등급", 0, 10, 1)
    minutes = st.slider("통화 시간(분)", 0, 285, 50)
    months = st.slider("가입 기간(개월)", 3, 47, 35)
    contract = st.radio("요금제", ["종량제", "약정형"], horizontal=True)
    complain = st.radio("불만 제기", ["없음", "있음"], horizontal=True)
    person = pd.DataFrame([[price, int(contract == "약정형"), months, int(complain == "있음"), minutes]], columns=X)
    st.metric("예측 해지 확률", f"{predict(model, person)[0] * 100:.1f}%")
    line = pd.concat([person] * 11, ignore_index=True)
    line[PRICE] = range(11)
    st.line_chart(pd.DataFrame({"해지 확률(%)": predict(model, line) * 100}), x_label="요금 등급", y_label="해지 확률(%)")
    st.caption("요금을 올리면 해지가 줄어든다는 뜻이 아닙니다. 많이 쓰는 고객이 요금도 많이 내고 남아 있는 관계로 보입니다.")
    coef = pd.DataFrame({"계수": model.params[X].values, "오즈비": np.exp(model.params[X].values),
                         "p값": model.pvalues[X].values}, index=KOR)
    st.dataframe(coef.style.format("{:.3f}"))

with tab3:
    cut = st.slider("해지로 예측하는 기준 확률", 0.1, 0.9, 0.5, 0.05)
    pred = (predict(model, test) >= cut).astype(int)
    tn, fp, fn, tp = confusion_matrix(test[Y], pred).ravel()
    a, b, c = st.columns(3)
    a.metric("정확도", f"{(tp + tn) / len(test) * 100:.1f}%")
    b.metric("재현율", f"{tp / (tp + fn) * 100:.1f}%")
    c.metric("정밀도", f"{tp / (tp + fp) * 100:.1f}%" if tp + fp else "없음")
    st.table(pd.DataFrame([[tn, fp], [fn, tp]], index=["실제 유지", "실제 해지"], columns=["유지로 예측", "해지로 예측"]))
    st.caption(f"모두 유지한다고만 예측해도 정확도는 {(1 - test[Y].mean()) * 100:.1f}%입니다.")

with tab4:
    st.write("학습용 데이터의 요금 등급을 일부러 지우고, 세 가지 방법으로 처리해 원본 계수와 비교합니다.")
    rate = st.slider("지울 비율(%)", 5, 50, 15, 5)
    repeat = st.slider("반복 횟수 (많을수록 오래 걸림)", 1, 20, 3)
    if st.button("실험 시작"):
        st.session_state["result"] = (rate, repeat, experiment(rate / 100, repeat))
    if "result" in st.session_state:
        done_rate, done_repeat, res = st.session_state["result"]
        base = model.params[PRICE]
        res = res.assign(차이=(res["요금 계수"] - base).abs())
        out = res.groupby("방법")[["요금 계수", "차이"]].mean().loc[["삭제", "평균 대치", "다중대치"]]
        out.columns = ["요금 계수", "원본과의 차이"]
        st.write(f"{done_rate}%를 지우고 {done_repeat}번 반복한 결과 (원본 계수 {base:.3f})")
        st.bar_chart(out["원본과의 차이"], y_label="원본과의 차이 (작을수록 좋음)")
        st.dataframe(out.style.format("{:.3f}"))
