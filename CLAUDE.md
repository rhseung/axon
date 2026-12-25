# axon

밑바닥부터 만드는 Python 딥러닝 프레임워크. 목표는 프레임워크 내부를 깊이 이해하는 것이고, 그 위에서 여러 아키텍처를 직접 구현해요.

## 대화

- 한국어, 존댓말("~해요"), 짧고 직접적으로.
- 결정은 사용자가 해요. 큰 방향은 추천과 함께 물어보고, 정해진 걸 다시 뒤집지 않아요.
- 다른 프레임워크를 모범으로 인용하지 않아요. 처음부터 만든다면 어떻게 할지로 판단해요.
- 날짜가 붙은 일정은 만들지 않아요. 순서만.
- 구현은 사용자와 같이 해요. 혼자 큰 덩어리를 써 내려가지 말고, 한 단계씩 무엇을 왜 쓰는지 설명하고, 사용자가 직접 쓰거나 고를 여지를 남겨요. 사용자가 이해하는 게 목표예요.

## 설계 문서

스펙은 [`docs/design.md`](docs/design.md) 예요. 공개 API 모양, 구현 순서, 코드만 봐서는 이유를 알 수 없는 큰 결정만 적어요.
- 코드와 문서가 다르면 문서를 확인하고, 사용자에게 어느 쪽이 맞는지 물어요.
- 이 셋이 바뀔 때만 그 코드와 같은 커밋으로 고쳐요. 구현 세부(오류 종류, 내부 함수의 동작)는 적지 않아요. 코드, 타입, 테스트가 보여줘요.
- claude.ai 의 설계 문서(https://claude.ai/artifact/SocvT5whdK27Z8iUaQMcgd)는 옮기기 전 사본이에요.

## 커밋과 PR

- main 에 바로 푸시하지 않아요. 문서 한 줄도 브랜치를 만들어 PR 로 올려요. 머지는 사용자가 해요.
- 브랜치 이름은 `rhseung/feature-name` 형식이에요: `rhseung/backend-cast`. Claude 가 만들어도 같아요.
- 머지는 스쿼시만 해요. main 의 커밋 하나가 PR 하나예요.
- PR 제목과 커밋 메시지는 Conventional Commits 형식이고 영어로 써요: `type(scope): summary`.
  - type: `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `style`, `perf`, `ci`, `build`. 호환을 깨면 `feat!:`.
  - scope 는 선택이고 고친 곳의 이름이에요: `dtype`, `tensor`, `ops`, `autodiff`, `net`, `optim`, `data`, `tools`, `design`.
  - summary 는 소문자로 시작하는 명령형이고 마침표를 찍지 않아요: `feat(dtype): add promotion table`.
- 스쿼시 커밋의 제목은 PR 제목 그대로이고, 본문은 비워요. 설명은 PR 에 한국어로 써도 돼요.
- Claude 를 공동 작업자로 넣지 않아요. 커밋에 `Co-Authored-By: Claude` 줄을 달지 않고, 커밋 작성자도 Claude 가 아니라 사용자로 해요.

## 툴체인

- Python 3.14, uv 만 써요. 명령은 전부 `uv run ...`.
- `uv run ruff format` / `uv run ruff check` / `uv run ax check` / `uv run pytest`
- 타입 검사는 ty (mypy, pyright 아님). `invalid-type-form` 만 꺼요.
- `ax check` 는 `ty check` 를 돌리고 축 계산 자리(`4 * C`, `C // N`)의 ty 오류만 걸러낸 뒤 shape 검사를 더해요 (CI 필수). `ty check` 를 따로 돌리지 않아요.
- 에디터는 ty 확장을 그대로 쓰고 `ty.path` 를 `ax-ty` 로 맞춰요. `ax server` 가 ty server 앞에 서서 Tensor 의 inlay hint·hover 를 실제 shape 로 바꾸고, 나머지는 ty 답 그대로예요. axon 과 항상 같이 설치돼요.

## 코드 규칙

- 함수 본문은 빈 줄로 블록을 나눠요. 한 블록은 한 가지 일이에요. 가드(검사 후 `raise`·`return`)는 되도록 맨 위에 붙여서 모으고, 그 뒤에 빈 줄을 둬요. 두세 줄짜리 본문은 그대로 둬도 돼요.
- 대칭과 일관성을 지켜요. 같은 일은 어디서나 같은 모양으로 써요. 짝이 되는 것은 이름과 형태를 맞추고(`require_floating`, `require_integer`, `require_bool`), 한쪽만 함수로 빼지 않아요.
- 파일 하나에 클래스나 공개 함수 하나. 처음부터 나눠요. 파일 이름은 그 이름의 snake_case.
- 공개 API: 맨 이름(`axon`)은 Tensor, Fn, dtype, 변환(grad, value_and_grad), save/load 정도. 모듈은 `net`, `optim`(+`optim.sched`), `data`. 텐서 하나에 하는 수학은 Tensor 메서드.
- 레이어·활성화·손실은 대문자 클래스(`net.ReLU()`). 소문자 함수나 미리 만든 인스턴스는 없어요.
- 모드나 상태를 메서드로 켜고 끄지 않아요. 환경이 다른 구간은 컨텍스트 매니저(`with model.train():`, `with ax.seed(0):`).
- 설정 옵션은 `*` 뒤 키워드 전용, 타입 명시. `**kwargs` 금지.
- `Any` 는 쓰지 않아요 (`Tensor[Any, ...]` 처럼 타입 인자 안에도). 타입 매개변수, Protocol, `object` 로 적어요. ruff 가 `typing.Any` import 를 막아요.
- 공개 API 는 shape 타입(`Tensor[f32, B, T]`)을 달아요. 맨 `Tensor` 는 쓰지 않아요.
- 축은 타입 매개변수예요. `[]` 는 shape, `()` 는 설정: `class Attention[C, N, K = C // N](ax.Fn)`, `GPT2[768, 12](layers=12)`, 호출마다 바뀌는 축은 `forward[B, T]`. 축 계산(`C // N`, `4 * C`)에 `# ty: ignore` 를 달지 않아요 (`ax check` 가 걸러요).
- 레이어에 backward 를 직접 쓰려면 Fn 에서 `backward` 를 오버라이드해요. 안 하면 안쪽 연산으로 미분해요 (프리미티브와 같은 규칙).
- backward 는 forward 인자 순서대로 기울기 하나씩을 튜플로 돌려줘요. 상수 인자(bool·정수 dtype, `x.detach()`, 미분 대상과 이어지지 않은 값) 자리는 `None`. 파라미터가 있는 레이어는 직접 미분할 계산을 W, b 도 인자로 받는 파라미터 없는 Fn(예: `Affine`)으로 빼고, 레이어는 그걸 부르기만 해요.
- 텐서는 불변(`+=` 없음), 모델(Fn)은 바뀌는 그릇(`model.update(...)`).
- 프리미티브는 `_core/ops/` 의 Op 클래스만 손으로 쓰고, 칸·메서드·타입 힌트 테스트(`tests/typing_probes.py`)는 `scripts/gen_prims.py` 가 생성해요. 생성 영역은 손으로 고치지 않아요.
- 계산은 Array API 표준(`backend.xp`)으로. 백엔드 파일에는 표준 밖 차이만.
