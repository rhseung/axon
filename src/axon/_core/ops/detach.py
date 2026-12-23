"""Detach: 값은 그대로 통과시키고 기울기만 끊어요.

- 부르는 법: method `x.detach()`
- shape: 그대로
- 미분: 기울기를 돌려주지 않아요. 엔진은 결과를 상수로 봐요
  (EMA 목표값, stop-gradient 같은 곳에 써요)
- 단계: 1단계

규칙: 출력 dtype 이 bool 이나 정수인 연산은 엔진이 자동으로 상수 취급해요.
실수 값에서 기울기를 끊고 싶을 때만 detach 를 써요.

아직 구현 전이에요. forward / backward 는 같이 써요.
"""
