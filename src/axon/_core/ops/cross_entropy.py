"""CrossEntropy: 로짓과 정답 번호로 평균 교차 엔트로피.

loss = mean_b(logsumexp(z_b) - z_b[y_b]). logsumexp 로 넘침 없이 계산해요.

- 부르는 법: internal (net.CrossEntropy 만 불러요)
- shape: z: (B, K) 로짓, y: (B,) i64 → 스칼라 ()
- 미분: gz = (softmax(z) - onehot(y)) · g / B (softmax 를 저장). y 쪽은 미분 안 함.
  수치 안정성 때문에 합성이 아니라 backward 를 직접 써요
- 단계: 1단계 (MNIST)

아직 구현 전이에요. forward / backward 는 같이 써요.
"""
