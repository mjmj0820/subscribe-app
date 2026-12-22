"""해지 확률에서 가격탄력성과 매출을 계산하는 함수 모음"""
import numpy as np


def churn_prob(price, b, a):
    """로지스틱 회귀식으로 구한 해지 확률. b는 구독료 10대만달러마다의 계수, a는 절편"""
    return 1 / (1 + np.exp(-(a + b * np.asarray(price, dtype=float) / 10)))


def elasticity(price, b, a):
    """구독료가 1% 오를 때 유지 확률이 몇 % 변하는지"""
    return -(b / 10) * np.asarray(price, dtype=float) * churn_prob(price, b, a)


def month_revenue(price, b, a):
    """고객 1명에게 다음 달 기대하는 매출 = 구독료 * 유지 확률"""
    return np.asarray(price, dtype=float) * (1 - churn_prob(price, b, a))


def lifetime_revenue(price, b, a):
    """고객 1명이 떠날 때까지 기대하는 매출 = 구독료 / 해지 확률 (해지 확률이 매달 같다고 가정)"""
    return np.asarray(price, dtype=float) / churn_prob(price, b, a)
