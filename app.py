"""KKBox 구독료 분석 앱. 실행: streamlit run app.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LogisticRegression

from pricing import churn_prob, elasticity, lifetime_revenue, month_revenue

HERE = Path(__file__).parent
BLUE, ORANGE, GRAY = "#2563A8", "#D9622B", "#8A93A0"
GROUPS = {"자동 갱신 고객": 1, "직접 갱신 고객": 0}

st.set_page_config(page_title="구독료가 오르면 고객은 떠날까?", layout="wide")


@st.cache_data
def load():
    table = pd.read_csv(HERE / "data" / "summary.csv")
    saved = json.loads((HERE / "data" / "results.json").read_text(encoding="utf-8"))
    return table, saved


@st.cache_data
def train_group(auto):
    """인원수 표로 로지스틱 회귀를 학습한다. 인원수를 가중치로 주면 고객 한 명씩 학습한 것과 같다."""
    t, _ = load()
    t = t[(t.split == "train") & (t.auto == auto)]
    X = np.concatenate([t.price, t.price]).reshape(-1, 1) / 10
    y = np.repeat([1, 0], len(t))
    w = np.concatenate([t.churned, t.customers - t.churned])
    m = LogisticRegression(C=1e6, max_iter=1000).fit(X, y, sample_weight=w)
    return float(m.coef_[0][0]), float(m.intercept_[0])


def draw(fig, y_title, percent=False):
    fig.update_layout(height=380, margin=dict(l=75, r=20, t=40, b=55), plot_bgcolor="white",
                      paper_bgcolor="white", font=dict(color="#222"), legend=dict(orientation="h", y=1.12))
    fig.update_xaxes(title="30일 구독료 (대만달러)", gridcolor="#eee", title_font_color="#222", tickfont_color="#222")
    fig.update_yaxes(title=y_title, gridcolor="#eee", rangemode="tozero", title_font_color="#222",
                     tickfont_color="#222", tickformat=".0%" if percent else None)
    st.plotly_chart(fig, theme=None)


table, saved = load()
info, res = saved["정보"], saved["결과"]
by_price = table.groupby(["auto", "price"])[["customers", "churned"]].sum().reset_index()
by_price["rate"] = by_price.churned / by_price.customers

st.title("구독료가 오르면 고객은 떠날까?")
st.write("음악 스트리밍 서비스 KKBox의 실제 결제 기록을 로지스틱 회귀로 분석했습니다.")

t1, t2, t3, t4, t5 = st.tabs(["1. 데이터", "2. 로지스틱 회귀", "3. 요금 시뮬레이터", "4. 모델 평가", "5. 다중대치 실험"])

with t1:
    a, b, c = st.columns(3)
    a.metric("분석한 고객", f"{info['분석한 고객 수']:,}명")
    b.metric("평균 해지율", f"{info['평균 해지율']:.1%}")
    c.metric("구독료 종류", "5가지")
    fig = go.Figure()
    for (name, auto), color in zip(GROUPS.items(), [BLUE, ORANGE]):
        d = by_price[by_price.auto == auto]
        fig.add_bar(x=d.price.astype(str), y=d.rate, name=name, marker_color=color,
                    text=[f"{v:.1%}" for v in d.rate], textposition="outside")
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=["99", "100", "129", "149", "180"])
    st.subheader("구독료별 실제 해지율")
    draw(fig, "해지율", percent=True)
    st.caption("직접 갱신 고객의 100대만달러 막대는 343명뿐이라 믿기 어렵습니다.")
    st.dataframe(by_price.assign(auto=by_price.auto.map({1: "자동 갱신", 0: "직접 갱신"}),
                                 rate=(by_price.rate * 100).round(2))
                 .rename(columns={"auto": "갱신 방식", "price": "구독료", "customers": "고객 수",
                                  "churned": "해지한 고객 수", "rate": "해지율(%)"}), hide_index=True)

with t2:
    who = st.radio("고객 유형", list(GROUPS), horizontal=True, key="who_reg")
    coef, intercept = train_group(GROUPS[who])
    a, b = st.columns(2)
    a.metric("구독료 계수", f"{coef:.4f}", help="0보다 크면 구독료가 높을수록 해지 확률이 높습니다.")
    b.metric("승산비 (10대만달러마다)", f"{np.exp(coef):.2f}배", help="승산은 해지 확률 / 유지 확률입니다.")
    x = np.linspace(90, 190, 101)
    d = by_price[by_price.auto == GROUPS[who]]
    fig = go.Figure()
    fig.add_scatter(x=x, y=churn_prob(x, coef, intercept), name="회귀 곡선", line=dict(color=BLUE, width=3))
    fig.add_scatter(x=d.price, y=d.rate, name="실제 해지율", mode="markers", marker=dict(color=ORANGE, size=11))
    draw(fig, "해지 확률", percent=True)
    if GROUPS[who]:
        st.info("구독료가 높은 고객일수록 해지 확률이 높습니다. 다만 129대만달러는 곡선보다 높고 100대만달러는 낮아, 구독료만으로 다 설명되지는 않습니다.")
    else:
        st.info("구독료와 해지의 관계가 뚜렷하지 않습니다. 이 고객들은 구독료와 상관없이 해지율이 11% 안팎으로 높습니다.")

with t3:
    who = st.radio("고객 유형", list(GROUPS), horizontal=True, key="who_sim")
    coef, intercept = train_group(GROUPS[who])
    p = st.slider("30일 구독료 (대만달러)", 99, 180, 149)
    a, b, c, d = st.columns(4)
    a.metric("해지 확률", f"{churn_prob(p, coef, intercept):.1%}")
    b.metric("유지 확률의 가격탄력성", f"{elasticity(p, coef, intercept):.3f}", help="구독료가 1% 오를 때 유지 확률이 변하는 정도(%)")
    c.metric("다음 달 기대 매출", f"{month_revenue(p, coef, intercept):.0f}")
    d.metric("떠날 때까지 기대 매출", f"{lifetime_revenue(p, coef, intercept):,.0f}")
    x = np.arange(99, 181)
    left, right = st.columns(2)
    for col, title, f, color in [(left, "다음 달 매출 = 구독료 * 유지 확률", month_revenue, BLUE),
                                 (right, "떠날 때까지 매출 = 구독료 / 해지 확률", lifetime_revenue, ORANGE)]:
        with col:
            st.subheader(title)
            fig = go.Figure()
            fig.add_scatter(x=x, y=f(x, coef, intercept), line=dict(color=color, width=3), showlegend=False)
            fig.add_scatter(x=[p], y=[float(f(p, coef, intercept))], mode="markers",
                            marker=dict(color="#222", size=12), showlegend=False)
            draw(fig, "고객 1명당 매출 (대만달러)")
    st.warning("떠날 때까지의 매출은 해지 확률이 매달 똑같다고 가정한 값입니다. 또 이 분석은 관계를 보여줄 뿐, 구독료 때문에 떠났다고 증명하지는 않습니다.")

with t4:
    e = res["평가"]
    cols = st.columns(4)
    for col, k in zip(cols, ["정확도", "재현율", "정밀도"]):
        col.metric(k, f"{e[k]:.1%}")
    cols[3].metric("AUC", f"{e['AUC']:.3f}")
    st.write(f"해지 확률이 평균 해지율({e['기준 확률']:.1%})보다 높으면 해지 위험 고객으로 분류했습니다.")
    st.dataframe(pd.DataFrame({"유지로 예측": [e["TN"], e["FN"]], "해지로 예측": [e["FP"], e["TP"]]},
                              index=["실제 유지", "실제 해지"]).map("{:,}명".format))
    st.info(f"모두 유지한다고만 답해도 정확도는 {e['모두 유지로 예측한 정확도']:.1%}입니다. 해지 고객이 적어서 정확도만 보면 안 됩니다. "
            "AUC는 0.5면 찍기, 1이면 완벽한 예측이므로 이 모델의 예측력은 낮은 편입니다.")

with t5:
    m = res["다중대치"]
    st.write(f"원본에는 결측치가 없습니다. 그래서 학습용 구독료의 {m['지운 비율']:.0%}({m['지운 개수']:,}개)를 일부러 지우고, 채우는 방법에 따라 회귀 계수가 얼마나 달라지는지 비교했습니다.")
    o = m["원본 계수"]
    st.dataframe(pd.DataFrame({
        "방법": ["원본", "평균대치", "다중대치 (5번 평균)"],
        "구독료 계수": [round(v, 4) for v in (o, m["평균대치 계수"], m["다중대치 평균 계수"])],
        "원본과의 차이": [f"{v / o - 1:+.1%}" for v in (o, m["평균대치 계수"], m["다중대치 평균 계수"])]}), hide_index=True)
    st.write("다중대치 5번의 계수: " + ", ".join(f"{v:.4f}" for v in m["다중대치 계수들"]))
    st.info("다중대치는 결제 수단, 갱신 방식, 해지 여부가 같은 고객끼리 묶고, 그 안에서 구독료를 무작위로 뽑아 채우는 일을 5번 반복한 뒤 결과를 평균 낸 방법입니다.")

st.caption("데이터: Kaggle, WSDM - KKBox's Churn Prediction Challenge. 원본 데이터는 이 저장소에 없으며 인원수 표만 사용합니다.")
