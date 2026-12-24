"""Fn: 모델·레이어의 바탕 (속성이 곧 파라미터 트리, train 컨텍스트).

- 축은 타입 매개변수, 설정은 생성자 인자: `GPT2[768, 12](layers=12)`, `net.Linear[C, F]()`.
- forward 는 꼭 써요. `forward[B, T](self, x: Tensor[f32, B, T, C]) -> Tensor[f32, B, T, C]`.
- 호출하면 입력·출력의 dtype 과 shape 를 타입 힌트와 맞춰 보고, 틀리면 ShapeError.
- backward 는 선택이에요. 오버라이드하면 노드 하나로 기록되고, 안 하면 안쪽 연산으로 미분해요.
- 모드는 컨텍스트 매니저(`with model.train():`), 파라미터 갱신은 `model.update(...)`.
  update 는 끝에서 새 파라미터로 `backend.compute` 를 불러요
  (MLX 가 미룬 계산이 스텝마다 쌓이지 않게).

아직 구현 전이에요. 같이 써요.
"""
