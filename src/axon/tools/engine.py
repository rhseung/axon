"""정적 shape 추론 엔진. check 와 server 가 같이 써요.

- 코드를 실행하지 않고 AST 를 따라가요. 값은 Shape(dtype, 축 이름들) 이나 "모름".
- 축 이름 연산(sum, mean, max, argmax, softmax, transpose, reshape), `@`, 이름 broadcasting,
  Fn 호출(클래스 축을 부른 쪽 이름으로 바꾸기)을 따라가요.
- 모르는 곳(`sum(axes[i])`, 규칙을 안 쓴 연산)은 경고하지 않고 실행 중 검사에 맡겨요.
- 축 계산 식(잎이 전부 축 이름과 숫자인 `4 * C`, `C // N`)의 자리도 알려줘요. ty 오류를 거를 때
  써요.
- 시제품: 프로젝트 파일 core-poc/shape_lsp/infer.py

아직 구현 전이에요. 같이 써요.
"""
