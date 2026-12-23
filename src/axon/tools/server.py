"""ax server: `ty server` 를 자식으로 띄우고 그 앞에 서는 LSP 프록시.

- 메시지는 ty 로 그대로 넘기고 세 군데만 고쳐요.
- inlay hint, hover: 우리가 shape 를 아는 자리만 ty 답을 실제 shape 로 바꿔요. 나머지는 ty 답
    그대로.
  - 진단: 축 계산 자리의 `unsupported-operator` 만 빼고 shape 진단을 더해요.
- 자동완성, 정의로 이동, 이름 바꾸기는 손대지 않고 통과해요.
- VS Code 는 ty 확장의 `ty.path` 에 `ax-ty` 를 넣어요. 확장은 `ax-ty --version`(ty 답을 넘겨요) 과
  `ax-ty server`(이 프록시) 만 불러요. ty 버전은 고정해요.
- 시제품: 프로젝트 파일 core-poc/shape_lsp/proxy.py, ax_ty.py

아직 구현 전이에요. 같이 써요.
"""
