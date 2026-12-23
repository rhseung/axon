"""ax check: `ty check` 를 돌리고 같은 규칙으로 거른 뒤 shape 진단을 더해요 (CI 필수).

- 축 계산 자리의 `unsupported-operator` 만 빼요. 다른 ty 오류(`4 * D` 의 없는 이름 등)는 그대로.
- 출력은 ruff 형식 `file:line:col: SHP003 메시지`, 줄 단위로 `# ax: ignore[SHP003]`.
- 시제품: 프로젝트 파일 core-poc/shape_lsp/ax_check.py

아직 구현 전이에요. 같이 써요.
"""
