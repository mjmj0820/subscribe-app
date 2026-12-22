# 구독료가 오르면 고객은 떠날까?

음악 스트리밍 서비스 KKBox의 실제 결제 기록으로 구독료와 해지의 관계를 분석한 고등학교 데이터 과학 프로젝트입니다.

## 결과 요약
- 자동 갱신 고객은 구독료가 10대만달러 높을수록 해지 승산이 약 1.15배였습니다.
- 직접 갱신 고객은 구독료와 해지의 관계가 뚜렷하지 않았습니다.
- 자동 갱신 고객의 다음 달 매출은 구독료가 높을수록 컸지만, 떠날 때까지의 매출은 낮을수록 컸습니다.
- 관계를 본 분석이며, 구독료 때문에 해지했다고 증명한 것은 아닙니다.

## 폴더 구성
| 파일 | 하는 일 |
|---|---|
| app.py | 스트림릿 앱 |
| pricing.py | 가격탄력성과 매출 계산 |
| analysis.py | 원본 데이터 전처리, 학습, 평가, 다중대치 실험 |
| data/summary.csv | 구독료와 갱신 방식별 고객 수, 해지한 고객 수 |
| data/results.json | 분석 결과 |

## 앱 실행
```
pip install -r requirements.txt
streamlit run app.py
```

## 원본 데이터로 다시 분석하기
[캐글 대회 페이지](https://www.kaggle.com/c/kkbox-churn-prediction-challenge/data)에서 transactions_v2.csv와 train_v2.csv를 받아 raw 폴더에 넣고 `python analysis.py`를 실행합니다. 원본 데이터는 저장소에 올리지 않습니다.
