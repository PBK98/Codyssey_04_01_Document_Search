# 4-1 TF-IDF 문서 검색과 분류

영문 영화 리뷰에 NumPy TF-IDF를 직접 적용해 검색하고, 로지스틱 회귀 모델로 평점을 분류합니다.

## 설치 및 실행

Python 3.10 이상을 사용합니다. 프로젝트 루트에서 실행합니다.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

```sh
mkdir -p local_data
curl -fL https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/movie_reviews.zip -o local_data/reviews.zip
unzip -q local_data/reviews.zip -d local_data
python -m src.main local_data/movie_reviews --query "great movie and strong acting"
```

입력으로 `text,label` 컬럼의 CSV도 사용할 수 있습니다. 검색 결과에는 문서 ID, 코사인 점수, 스니펫이 표시됩니다.

## 실험 결과와 한계

2,000개 문서를 대상으로 Train/Test 8:2 층화 분할(시드 42)을 사용했습니다. 분류용 TF-IDF 어휘를 Train에서 학습하고 검색 인덱스는 검색 대상 전체 문서로 만들었습니다. sklearn 대조 설정은 raw TF, smooth IDF, L2 정규화, 동일 토큰화입니다. 두 구현이 각각 구축한 어휘 집합도 비교했습니다. Train과 Test 최대 절대 오차는 **6.11e-16**, Test 정확도 **84.25%**, macro-F1 **0.8423**입니다. [혼동 행렬](outputs/confusion.png)

| 문서 ID | 실제 → 예측 | 문서를 읽고 확인한 오류 단서 |
|---|---|---|
| 466 | neg → pos | 초반 연출을 칭찬하는 표현과 본평의 결론이 한 벡터에 섞임 |
| 106 | neg → pos | 호평받은 기존 시리즈를 소개하는 어휘가 개별 작품 평가와 섞임 |
| 1525 | pos → neg | 풍자와 분노를 논하는 비평 맥락이 개별 단어로 분해됨 |
| 230 | neg → pos | 비평 대상이 아닌 비교용 고전 작품의 긍정 표현을 함께 집계 |
| 1028 | pos → neg | 원작과 후속편의 평가 대상이 서로 다른데 단어를 합산 |

단어 순서와 평가 대상이 중요하면 n-gram이나 문맥 임베딩을 비교할 수 있습니다. 원본 리뷰와 오분류 원문은 다운로드한 로컬 입력에서 확인할 수 있습니다.

[학습 노트](doc/학습_가이드.md) · [교차 검증 기록](PROJECT_REVIEW.md)
