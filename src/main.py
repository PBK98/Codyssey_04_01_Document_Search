"""NumPy TF-IDF 문서 검색 및 분류."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_files
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import train_test_split


def tokenize(text):
    """영문 소문자로 변환하고 기본 기능어를 제거한다."""
    stop = {'a', 'an', 'the', 'and', 'or', 'of', 'to', 'in', 'for', 'is', 'it', 'on', 'that'}
    return [word for word in re.findall(r'[a-z]{2,}', text.lower()) if word not in stop]


class Tfidf:
    """원시 빈도, 평활 IDF, L2 정규화를 직접 구현한다."""

    def fit(self, documents):
        """문서 빈도와 어휘 인덱스를 학습한다."""
        counts = Counter(word for doc in documents for word in set(tokenize(doc)))
        words = sorted(counts)
        if not words:
            raise ValueError('학습할 어휘가 없습니다.')
        self.index = {word: i for i, word in enumerate(words)}
        self.idf = np.array([np.log((1+len(documents))/(1+counts[word]))+1 for word in words])
        return self

    def transform(self, documents):
        """알 수 없는 토큰은 건너뛰고 TF-IDF 행렬을 반환한다."""
        values = np.zeros((len(documents), len(self.index)))
        for row, doc in zip(values, documents):
            for word, count in Counter(tokenize(doc)).items():
                if word in self.index:
                    row[self.index[word]] = count
        values *= self.idf
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        return np.divide(values, norms, out=values, where=norms > 0)

    def search(self, query, matrix, documents):
        """코사인 유사도 순으로 최대 다섯 문서를 반환한다."""
        query_vector = self.transform([query])[0]
        if not np.any(query_vector):
            return []
        scores = matrix @ query_vector
        return [dict(id=int(i), score=float(scores[i]), snippet=' '.join(documents[i].split())[:180])
                for i in np.argsort(-scores, kind='stable')[:5]]


def read(path):
    """라벨별 폴더 또는 text,label CSV를 읽는다."""
    if path.is_dir():
        data = load_files(path, encoding='utf-8', decode_error='replace', shuffle=False)
        return data.data, np.array(data.target_names)[data.target]
    with path.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    return [r['text'] for r in rows], np.array([r['label'] for r in rows])


def main():
    """직접 구현 대조, 분류 및 사용자 쿼리를 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('documents', type=Path)
    parser.add_argument('--query', default='wonderful movie and great acting')
    args = parser.parse_args()
    docs, y = read(args.documents)
    if len(y) < 500:
        parser.error('문서가 최소 500개 필요합니다.')
    train, test = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=42)
    train_docs, test_docs = [docs[i] for i in train], [docs[i] for i in test]
    tfidf = Tfidf().fit(train_docs)
    x_train, x_test = tfidf.transform(train_docs), tfidf.transform(test_docs)
    reference = TfidfVectorizer(analyzer=tokenize,
                                smooth_idf=True, sublinear_tf=False, norm='l2')
    reference.fit(train_docs)
    if tfidf.index.keys() != reference.vocabulary_.keys():
        raise AssertionError('직접 구현과 sklearn의 어휘가 다릅니다.')
    columns = [reference.vocabulary_[word] for word in tfidf.index]
    error = max(float(np.abs(x_train-reference.transform(train_docs)[:, columns].toarray()).max()),
                float(np.abs(x_test-reference.transform(test_docs)[:, columns].toarray()).max()))
    if error > 1e-6:
        raise AssertionError(f'TF-IDF 검증 실패: {error}')
    pred = LogisticRegression(max_iter=500).fit(x_train, y[train]).predict(x_test)
    search = Tfidf().fit(docs)
    results = dict(n=len(y), tfidf_max_error=error, accuracy=accuracy_score(y[test], pred),
                   macro_f1=f1_score(y[test], pred, average='macro'),
                   search=search.search(args.query, search.transform(docs), docs))
    out = Path('outputs')
    out.mkdir(exist_ok=True)
    summary = dict(results, search=[{key: row[key] for key in ('id', 'score')} for row in results['search']])
    (out/'results.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    ConfusionMatrixDisplay.from_predictions(y[test], pred)
    plt.savefig(out/'confusion.png')
    with (out/'errors.json').open('w', encoding='utf-8') as file:
        json.dump([dict(id=int(i), actual=str(y[i]), predicted=str(p), text=docs[i])
                   for i, p in zip(test, pred) if y[i] != p], file, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
