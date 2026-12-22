"""KKBox 구독 해지 예측 및 가격 전략 앱. 실행: streamlit run app.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LogisticRegression

BLUE, ORANGE, GRAY = "#4C8FD6", "#E07B39", "#8A93A0"
GROUPS = {"자동 갱신": 1, "직접 갱신": 0}

st.set_page_config(page_title="KKBox 구독 해지 예측 (로지스틱 회귀)", layout="wide")


# ---------- 데이터 불러오기와 학습 ----------
def find(name):
    """파일이 app.py 옆에 있어도, data 폴더 안에 있어도 찾는다."""
    here = Path(__file__).parent
    for path in (here / name, here / "data" / name):
        if path.exists():
            return path
    st.error(f"{name} 파일이 없습니다. GitHub에서 app.py와 같은 위치에 올려 주세요.")
    st.stop()


@st.cache_data
def load():
    return pd.read_csv(find("summary.csv")), json.loads(find("results.json").read_text(encoding="utf-8"))


@st.cache_data
def train(columns, auto=None):
    """인원수 표로 로지스틱 회귀를 학습한다. 인원수를 가중치로 주면 고객 한 명씩 학습한 것과 같다."""
    t = load()[0]
    t = t[t.split == "train"].assign(price10=lambda d: d.price / 10)
    if auto is not None:
        t = t[t.auto == auto]
    X = np.vstack([t[list(columns)], t[list(columns)]])
    y = np.repeat([1, 0], len(t))
    w = np.concatenate([t.churned, t.customers - t.churned])
    m = LogisticRegression(C=1e6, max_iter=1000).fit(X, y, sample_weight=w)
    mean = np.average(X, axis=0, weights=w)
    std = np.sqrt(np.average((X - mean) ** 2, axis=0, weights=w))
    return m.coef_[0], float(m.intercept_[0]), std


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def churn(price, auto):
    """고객 유형별 회귀식으로 구한 해지 확률"""
    coef, intercept, _ = train(("price10",), auto)
    return sigmoid(intercept + coef[0] * np.asarray(price, dtype=float) / 10)


def show(fig, x_title, y_title, height=410, **kw):
    fig.update_layout(height=height, margin=dict(l=70, r=20, t=50, b=100), legend=dict(orientation="h", yref="container", y=0.02, yanchor="bottom"), **kw)
    fig.update_xaxes(title=x_title)
    fig.update_yaxes(title=y_title)
    st.plotly_chart(fig)


table, saved = load()
info, res = saved["정보"], saved["결과"]
ev = res["평가"]

# ---------- 제목과 성능 ----------
st.title("KKBox 구독 해지 예측 및 가격 전략 웹 앱")
st.write(f"음악 스트리밍 서비스 KKBox의 실제 고객 **{info['분석한 고객 수']:,}명** 자료를 **로지스틱 회귀**로 학습해, "
         "구독료에 따른 해지 확률과 매출을 예측합니다.")
m1, m2, m3, m4 = st.columns(4)
m1.metric("테스트 AUC (구분 능력)", f"{ev['AUC']:.3f}", help="0.5면 찍기, 1이면 완벽한 구분입니다.")
m2.metric("테스트 재현율", f"{ev['재현율']:.1%}", help="실제로 해지한 고객 중 찾아낸 비율입니다.")
m3.metric("테스트 정확도", f"{ev['정확도']:.1%}", help="전체 고객 중 맞게 예측한 비율입니다.")
m4.metric("평균 해지율", f"{info['평균 해지율']:.1%}")
st.divider()

tab1, tab2, tab3, tab4 = st.tabs([":material/online_prediction: 실시간 해지 예측", ":material/bar_chart: 회귀 계수(영향력) 분석",
                                  ":material/stethoscope: 모델 진단 리포트", ":material/science: 다중대치 실험"])

# ---------- 1. 실시간 예측 ----------
with tab1:
    st.subheader("요금제 조건을 입력하세요")
    a, b = st.columns(2)
    now = a.slider("현재 구독료 (30일, 대만달러)", 99, 180, 149)
    new = b.slider("바꿀 구독료 (30일, 대만달러)", 99, 180, 180)
    who = a.selectbox("갱신 방식", list(GROUPS))
    people = b.number_input("고객 수 (명)", 100, 1_000_000, 1000, step=100)
    auto = GROUPS[who]
    c0, c1 = float(churn(now, auto)), float(churn(new, auto))
    st.success(f"### 예상 해지 확률: {c1:.1%}")
    st.caption(f"현재 구독료 {now}대만달러의 해지 확률 {c0:.1%}과 비교해 {(c1 - c0) * 100:+.1f}%p 차이입니다.")

    r1, r2, r3 = st.columns(3)
    r1.metric("다음 달 해지 예상 고객", f"{people * c1:,.0f}명", f"{people * (c1 - c0):+,.0f}명", delta_color="inverse")
    v0, v1 = people * now * (1 - c0), people * new * (1 - c1)
    r2.metric("다음 달 매출 (대만달러)", f"{v1:,.0f}", f"{v1 / v0 - 1:+.1%}")
    l0, l1 = people * now / c0, people * new / c1
    r3.metric("떠날 때까지의 매출 (대만달러)", f"{l1:,.0f}", f"{l1 / l0 - 1:+.1%}",
              help="구독료 / 해지 확률 * 고객 수. 해지 확률이 매달 같다고 가정한 값입니다.")
    if auto:
        st.info(f"유지 확률의 가격탄력성은 {new}대만달러에서 {-train(('price10',), 1)[0][0] / 10 * new * c1:.2f}입니다. "
                "구독료가 1% 오를 때 유지 확률이 몇 % 변하는지를 뜻합니다.")
    else:
        st.warning("직접 갱신 고객은 구독료와 해지의 관계가 뚜렷하지 않아, 구독료를 바꾼 결과를 믿기 어렵습니다.")

    x = np.arange(99, 181)
    left, right = st.columns(2)
    for col, title, f, color in [(left, "고객 1명의 다음 달 매출", lambda p: p * (1 - churn(p, auto)), BLUE),
                                 (right, "고객 1명이 떠날 때까지의 매출", lambda p: p / churn(p, auto), ORANGE)]:
        with col:
            fig = go.Figure()
            fig.add_scatter(x=x, y=f(x), line=dict(color=color, width=3), name="예상 매출")
            fig.add_scatter(x=[now, new], y=[float(f(now)), float(f(new))], mode="markers+text", text=["현재", "변경"],
                            textposition="bottom center", marker=dict(size=12, color=GRAY), name="선택한 구독료")
            fig.update_yaxes(rangemode="tozero")
            show(fig, "30일 구독료 (대만달러)", "매출 (대만달러)", title=title, showlegend=False)
    st.caption("구독료가 높은 고객과 낮은 고객을 비교한 결과입니다. 구독료를 올리면 반드시 이만큼 해지한다는 뜻은 아닙니다.")

# ---------- 2. 회귀 계수 ----------
with tab2:
    st.subheader("회귀 계수로 본 해지와의 관계")
    st.markdown("- **기준:** 직접 갱신 고객\n- 0보다 크면 해지 쪽으로, 0보다 작으면 유지 쪽으로 기웁니다.")
    coef, _, std = train(("price10", "auto"))
    names = ["구독료 (10대만달러마다)", "자동 갱신"]
    fig = go.Figure(go.Bar(x=coef * std, y=names, orientation="h", text=[f"{v:+.3f}" for v in coef * std],
                           textposition="auto", marker_color=[ORANGE if v > 0 else BLUE for v in coef]))
    fig.add_vline(x=0, line_color=GRAY)
    show(fig, "표준화 계수 (단위를 맞춰 크기를 비교한 값)", None, height=280)
    st.dataframe(pd.DataFrame({"입력값": names, "표준화 계수": (coef * std).round(4), "원래 계수": coef.round(4),
                               "승산비": np.exp(coef).round(3), "해지 승산 변화": [f"{np.exp(v) - 1:+.1%}" for v in coef]}),
                 hide_index=True)
    st.caption("승산은 해지 확률 / 유지 확률입니다. 승산비가 1.14면 승산이 14% 높다는 뜻입니다.")

    st.subheader("고객 유형별로 나누어 학습한 결과")
    x = np.linspace(95, 185, 91)
    for col, (name, au) in zip(st.columns(2), GROUPS.items()):
        d = table[table.auto == au].groupby("price")[["customers", "churned"]].sum().reset_index()
        cf = train(("price10",), au)[0][0]
        with col:
            fig = go.Figure()
            fig.add_scatter(x=x, y=churn(x, au), line=dict(color=BLUE, width=3), name="회귀 곡선")
            fig.add_scatter(x=d.price, y=d.churned / d.customers, mode="markers", marker=dict(size=11, color=ORANGE),
                            name="실제 해지율", customdata=d.customers, hovertemplate="%{x}대만달러<br>해지율 %{y:.1%}<br>%{customdata:,}명")
            fig.update_yaxes(tickformat=".0%", rangemode="tozero")
            show(fig, "30일 구독료 (대만달러)", "해지 확률", title=f"{name} (승산비 {np.exp(cf):.2f}배)")
    st.caption("직접 갱신 고객의 100대만달러 점은 343명뿐이라 믿기 어렵습니다.")

# ---------- 3. 모델 진단 ----------
with tab3:
    st.subheader(f"테스트 데이터({info['평가용']:,}명) 진단")
    t = table[table.split == "test"].copy()
    coef, intercept, _ = train(("price10", "auto"))
    t["pred"] = sigmoid(intercept + coef[0] * t.price / 10 + coef[1] * t.auto)
    t["real"] = t.churned / t.customers
    g1, g2, g3 = st.columns(3)
    with g1:
        fig = go.Figure()
        d = t[t.customers >= 1000]
        top = max(d.pred.max(), d.real.max()) * 1.15
        fig.add_scatter(x=[0, top], y=[0, top], mode="lines", line=dict(dash="dash", color=GRAY), name="완벽한 예측")
        for (name, au), color in zip(GROUPS.items(), [BLUE, ORANGE]):
            e = d[d.auto == au]
            fig.add_scatter(x=e.real, y=e.pred, mode="markers+text", text=e.price.astype(str), textposition="top center",
                            marker=dict(size=11, color=color), name=name)
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(tickformat=".0%")
        show(fig, "실제 해지율", "예측한 해지 확률", title="실제와 예측 비교")
    with g2:
        r = t.sort_values("pred", ascending=False)
        stay = r.customers - r.churned
        fig = go.Figure()
        fig.add_scatter(x=np.r_[0, stay.cumsum() / stay.sum()], y=np.r_[0, r.churned.cumsum() / r.churned.sum()],
                        line=dict(color=BLUE, width=3), name="이 모델")
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=GRAY), name="찍기")
        show(fig, "잘못 의심한 유지 고객 비율", "찾아낸 해지 고객 비율", title=f"ROC 곡선 (AUC {ev['AUC']:.3f})")
    with g3:
        z = [[ev["FN"], ev["TP"]], [ev["TN"], ev["FP"]]]
        share = [[v / sum(row) for v in row] for row in z]
        fig = go.Figure(go.Heatmap(z=share, x=["유지로 예측", "해지로 예측"], y=["실제 해지", "실제 유지"], zmin=0, zmax=1,
                                   text=[[f"{v:,}명<br>{s:.1%}" for v, s in zip(a, b)] for a, b in zip(z, share)],
                                   texttemplate="%{text}", colorscale=[[0, "#DCE8F5"], [1, "#4C8FD6"]], showscale=False,
                                   textfont=dict(color="#111", size=14)))
        show(fig, None, None, title="혼동행렬")
    st.info(f"모두 유지한다고만 답해도 정확도는 {ev['모두 유지로 예측한 정확도']:.1%}입니다. 해지 고객이 적으면 정확도만 봐서는 안 됩니다. "
            "이 모델의 AUC는 높지 않으므로, 고객 한 명을 맞히기보다 구독료와 해지의 전체적인 관계를 보는 데 알맞습니다.")
    st.caption(f"해지 확률이 평균({ev['기준 확률']:.1%})보다 높으면 해지로 예측했습니다. 첫 그래프의 숫자는 구독료이며, 1,000명보다 적은 묶음은 뺐습니다.")

# ---------- 4. 다중대치 ----------
with tab4:
    mi = res["다중대치"]
    st.subheader("결측치를 채우는 방법 비교")
    st.write(f"원본에는 결측치가 없습니다. 그래서 학습용 구독료의 {mi['지운 비율']:.0%}({mi['지운 개수']:,}개)를 일부러 지우고, "
             "채우는 방법에 따라 구독료 계수가 얼마나 달라지는지 비교했습니다.")
    o = mi["원본 계수"]
    vals = [o, mi["평균대치 계수"], mi["다중대치 평균 계수"]]
    k1, k2, k3 = st.columns(3)
    k1.metric("원본 계수", f"{o:.4f}")
    k2.metric("평균대치", f"{vals[1]:.4f}", f"{vals[1] / o - 1:+.1%}", delta_color="off")
    k3.metric("다중대치 (5번 평균)", f"{vals[2]:.4f}", f"{vals[2] / o - 1:+.1%}", delta_color="off")
    fig = go.Figure()
    fig.add_scatter(x=[f"{i}번째" for i in range(1, 6)], y=mi["다중대치 계수들"], mode="markers", marker=dict(size=13, color=BLUE), name="다중대치")
    fig.add_hline(y=o, line_color=GRAY, annotation_text="원본", annotation_position="top left")
    fig.add_hline(y=vals[1], line_color=ORANGE, line_dash="dash", annotation_text="평균대치", annotation_position="bottom left")
    fig.update_yaxes(range=[0.118, 0.134])
    show(fig, "다중대치 반복", "구독료 계수")
    st.info("다중대치는 결제 수단, 갱신 방식, 해지 여부가 같은 고객끼리 묶고, 그 안에서 구독료를 무작위로 뽑아 채우는 일을 5번 반복한 뒤 평균 낸 방법입니다.")

st.caption("데이터: Kaggle, WSDM - KKBox's Churn Prediction Challenge. 고객 정보가 없는 인원수 표만 사용합니다.")
