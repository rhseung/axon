"""Gt: 원소별 큼 비교. 결과는 bool 마스크 (ReLU 의 x > 0)

- 부르는 법: operator `a > b`
- shape: eq 와 같아요
- 미분: 결과 dtype 이 bool 이라 엔진이 자동으로 상수 취급 (노드 없음)
- 단계: 1단계 (MNIST)

아직 구현 전이에요. forward / backward 는 같이 써요.
"""
