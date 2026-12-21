"""ArgMax: 축 K 를 따라 최댓값의 위치(정수)

- 부르는 법: method `x.argmax(K)`
- shape: (B, K) → (B,), dtype 은 i64
- 미분: 결과 dtype 이 i64 라 엔진이 자동으로 상수 취급 (위치는 연속이 아니에요)
- 단계: 1단계 (MNIST)

아직 구현 전이에요. forward / backward 는 같이 써요.
"""
