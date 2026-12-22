# KKBox 구독 해지 예측 및 가격 전략 웹 앱

음악 스트리밍 서비스 KKBox의 실제 결제 기록을 로지스틱 회귀로 분석한 고등학교 데이터 과학 프로젝트입니다.

| 파일 | 하는 일 |
|---|---|
| app.py | 스트림릿 앱 |
| summary.csv | 구독료와 갱신 방식별 고객 수, 해지한 고객 수 |
| results.json | 평가와 다중대치 실험 결과 |
| requirements.txt | 필요한 파이썬 패키지 |
| analysis.py | 원본 데이터 전처리, 학습, 평가, 다중대치 실험 |

실행: `pip install -r requirements.txt` 다음 `streamlit run app.py`

원본 데이터는 올리지 않았습니다. 다시 분석하려면 [캐글 대회 페이지](https://www.kaggle.com/c/kkbox-churn-prediction-challenge/data)에서 transactions_v2.csv와 train_v2.csv를 받아 raw 폴더에 넣고 `python analysis.py`를 실행합니다.
