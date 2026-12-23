"""check_grad: 직접 쓴 backward 를 수치 미분과 비교해요.

- 부르는 법: `check_grad(Affine(), shapes=[(B, I), (I, O), (O,)])` (무작위 입력으로 인자마다)
- 수치 미분: (f(x+ε) - f(x-ε)) / 2ε. 어긋나면 어느 인자의 어느 원소인지 알려줘요.
- 상수 인자(bool·정수 dtype) 자리는 backward 가 None 을 돌려줘야 해요.
- 프리미티브와 backward 를 직접 쓴 Fn 마다 테스트에서 모든 백엔드로 돌려요.

아직 구현 전이에요. 같이 써요.
"""
