# axon 설계 문서

> 이 파일이 설계의 기준이에요. 구현하면서 새로 정한 건 코드와 같은 커밋으로 여기에 적어요. (claude.ai 의 같은 문서는 2026-12-23 에 옮겨 온 사본이에요.)

axon 은 밑바닥부터 만드는 Python 딥러닝 프레임워크예요. 목표는 자동미분, Tensor, shape 검사, optimizer 를 직접 만들면서 프레임워크 속을 깊이 이해하고, 그 위에서 여러 아키텍처를 손으로 구현하는 거예요. 이 문서는 지금 확정된 설계만 담아요. 아직 안 정한 것은 맨 아래 "열린 항목"에만 있어요. 정리 전 문서는 프로젝트 파일 `design-doc-archive/설계문서-rev181-정리전.docx` 에 그대로 남겨 뒀어요.

## 목표와 원칙

**목표.** 프레임워크 코어를 먼저 만들고(MNIST 테스트 정확도 98% 가 통과 기준), 그 위에서 비전, 시퀀스·LLM, 생성 모델, 강화학습 섹션의 모델을 직접 구현해요. 시퀀스·LLM 섹션은 『밑바닥부터 만들면서 배우는 LLM』과 같이 가고, 최종 확인은 공개 GPT-2 124M 가중치를 불러와 공개 출력과 맞추는 거예요.

| 섹션 | 통과 기준 (제안값) | 같이 공부할 이론 |
| --- | --- | --- |
| 프레임워크 코어 | MNIST 테스트 98% | 행렬 미분, reverse-mode AD, 초기화, Adam 유도 |
| 비전 | CIFAR-10 ResNet 85%, ViT 학습 곡선 | 합성곱 backward, BatchNorm, 대조학습 |
| 시퀀스 · LLM | GPT-2 124M 공개 가중치로 출력 일치 | BPTT, 어텐션, BPE, RoPE, scaling law |
| 생성 모델 | DDPM 으로 MNIST 샘플 생성 | ELBO, score matching, Flow Matching |
| 강화학습 | CartPole PPO, 작은 LM GRPO | policy gradient, advantage, KL 패널티 |
| 시스템 트랙 | 직접 쓴 커널이 naive 보다 빠르고 값 일치 | roofline, 메모리 계층, online softmax |

**원칙**

- 처음부터 만든다면 어떻게 할지로 판단해요. 다른 프레임워크를 모범으로 삼지 않아요.
- 자동미분, Tensor, backward, shape 시스템, optimizer 는 직접 만들어요. 배열 커널(행렬곱, exp, 리덕션)만 NumPy, MLX, CuPy 를 가져다 써요.
- 숨은 마법보다 드러난 규칙이에요. 규칙(dtype 승격, broadcasting, 모드)은 우리가 정하고 백엔드는 계산만 해요.
- 모드나 상태를 메서드로 켜고 끄지 않아요. 환경이 다른 구간은 컨텍스트 매니저예요 (`with model.train():`, `with ax.seed(0):`).
- 설정 옵션은 `*` 뒤 키워드 전용이고 타입을 달아요. `**kwargs` 는 없어요.
- 문자열 미니 언어를 쓰지 않아요. 축, 패턴, 옵션은 모두 진짜 Python 문법이에요.
- 파일 하나에 클래스나 공개 함수 하나예요. 처음부터 나눠요.
- 날짜 일정 없이 순서만 정해요. 구현은 같이 해요. 본문은 한 단계씩 이유를 짚으며 함께 써요.

## 전체 예제 1: MNIST MLP

확정된 문법으로 쓴 MNIST 학습 전체예요. 데이터 가져오기와 증강은 밖의 도구(HF datasets, albumentations 2.0.8)가 맡고, axon 은 배치부터 받아요.

```python
import albumentations as A
import numpy as np
import trackio
from datasets import load_dataset
from tqdm import tqdm

import axon as ax
from axon import Tensor, data, f32, i64, net, optim
from axon.net import init


class MLP[D, H, K](ax.Fn):  # 축은 타입 매개변수, 크기는 MLP[784, 256, 10]
    def __init__(self, *, p: float = 0.1) -> None:  # () 에는 설정만
        self.fc1 = net.Linear[D, H]()  # 기본 init.He()
        self.act = net.ReLU()
        self.drop = net.Dropout(p)
        self.fc2 = net.Linear[H, K](init=init.Xavier())

    def forward[B](self, x: Tensor[f32, B, D]) -> Tensor[f32, B, K]:  # B 는 호출마다 정해져요
        return self.fc2(self.drop(self.act(self.fc1(x))))

    def predict[B](self, x: Tensor[f32, B, D]) -> Tensor[i64, B]:
        return self(x).argmax(K)


# 데이터
mnist = load_dataset("ylecun/mnist").with_format("numpy")
aug = A.Compose([A.Affine(translate_px=(-2, 2), rotate=(-10, 10), p=0.5)])


def to_input(img: np.ndarray) -> np.ndarray:
    return (img.reshape(784) / 255).astype(np.float32)


train = data.Loader(
    mnist["train"]["image"],
    mnist["train"]["label"],
    dtypes=(f32, i64),
    transform=lambda img, y: (to_input(aug(image=img)["image"]), y),
    batch=128,
    shuffle=True,
    drop_last=True,
    prefetch=2,
)
test = data.Loader(
    mnist["test"]["image"],
    mnist["test"]["label"],
    dtypes=(f32, i64),
    transform=lambda img, y: (to_input(img), y),
    batch=1000,
)

# 모델, 손실, 미분, optimizer
with ax.seed(42):  # 초기화와 셔플이 재현돼요
    model = MLP[784, 256, 10]()
loss_fn = net.CrossEntropy()
vg = ax.value_and_grad(
    lambda m, x, y: loss_fn(m(x), y), model
)  # 대상 = 모델 객체, 루프 밖에서 한 번
opt = optim.AdamW(lr=optim.sched.warmup_cosine(1e-3, warmup=500, total=4680), wd=0.01, clip=1.0)

# 학습
trackio.init(project="mnist-mlp")
for epoch in range(10):
    with model.train():  # 학습 구간만 학습 모드 (dropout 켜짐)
        for x, y in tqdm(train, desc=f"epoch {epoch}"):
            loss, grads = vg(model, x, y)  # grads 는 model 과 같은 모양의 트리
            model.update(opt(grads, model))  # opt 는 갱신량만, 적용은 모델이
            trackio.log({"loss": loss.item(), "lr": opt.lr_now, "grad_norm": opt.grad_norm})
    correct = sum((model.predict(x) == y).sum().item() for x, y in test)  # with 밖은 평가 모드
    print(f"epoch {epoch}: 정확도 {correct / 10_000:.4f}")

ax.save("mnist.safetensors", model=model, opt=opt)
```

시제품(`core-poc/type_axes_dtype/mnist_example.py`)에서 이 모델 정의가 그대로 돌아요. `MLP[784, 256, 10]` 은 이름이 `MLP[D=784, H=256, K=10]` 인 클래스가 되고, 784 가 아닌 입력을 넣으면 `D=784 자리에 100 이(가) 왔어요` 오류가 나요. ty 도 오류 없이 통과해요.

## 전체 예제 2: 작은 GPT

축 계산(`K = C // N`, `F = 4 * C`)은 클래스 머리의 기본값으로 써요. ty 는 축 계산을 못 읽지만 `ax server` 와 `ax check` 가 그 자리의 ty 오류만 걸러서 `# ty: ignore` 는 달지 않아요. 나누어떨어지는지는 클래스를 만들 때 검사해요.

```python
import axon as ax
from axon import Tensor, f32, i64, net


class Attention[C, N, K = C // N](ax.Fn):  # K: 머리 하나의 폭
    def __init__(self) -> None:
        self.q, self.k, self.v = net.Linear[C, C](), net.Linear[C, C](), net.Linear[C, C]()
        self.o = net.Linear[C, C]()

    def forward[B, T, S = T](  # S: 보는 쪽 위치. 크기는 T 와 같고 축은 달라요
        self, x: Tensor[f32, B, T, C]
    ) -> Tensor[f32, B, T, C]:
        q: Tensor[f32, B, N, T, K] = self.q(x).reshape(B, T, N, K).transpose(T, N)
        k: Tensor[f32, B, N, S, K] = self.k(x).reshape(B, S, N, K).transpose(S, N)
        v: Tensor[f32, B, N, S, K] = self.v(x).reshape(B, S, N, K).transpose(S, N)
        att = (q @ k.transpose(S, K) / K**0.5).softmax(S)  # (B, N, T, S)
        y: Tensor[f32, B, T, C] = (att @ v).transpose(N, T).reshape(B, T, C)
        return self.o(y)


class MLP[C, F = 4 * C](ax.Fn):
    def __init__(self) -> None:
        self.up, self.act, self.down = net.Linear[C, F](), net.GELU(), net.Linear[F, C]()

    def forward[B, T](self, x: Tensor[f32, B, T, C]) -> Tensor[f32, B, T, C]:
        return self.down(self.act(self.up(x)))


class Block[C, N](ax.Fn):
    def __init__(self) -> None:
        self.ln1, self.attn = net.LayerNorm[C](), Attention[C, N]()
        self.ln2, self.mlp = net.LayerNorm[C](), MLP[C]()

    def forward[B, T](self, x: Tensor[f32, B, T, C]) -> Tensor[f32, B, T, C]:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT[V, C, N](ax.Fn):  # V: 어휘 수
    def __init__(self, *, layers: int) -> None:
        self.tok = net.Embedding[V, C]()
        self.blocks = [Block[C, N]() for _ in range(layers)]
        self.ln = net.LayerNorm[C]()
        self.head = net.Linear[C, V](bias=False)

    def forward[B, T](self, idx: Tensor[i64, B, T]) -> Tensor[f32, B, T, V]:
        x = self.tok(idx)  # 위치 임베딩과 causal mask 는 열린 항목
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln(x))


model = GPT[50257, 768, 12](layers=12)  # [] 는 shape, () 는 설정
```

- 어텐션은 묻는 위치 `T` 와 보는 위치 `S` 를 다른 축으로 적어요. `att` 가 `(B, N, T, S)` 라서 어느 쪽으로 softmax 하는지 이름으로 드러나고, `att @ v` 는 `S` 가 만나 사라져 `(B, N, T, K)` 예요.
- `reshape` 처럼 결과 shape 를 타입으로 못 적는 연산은 받는 줄에 힌트를 달아요(`q: Tensor[...] = ...`). 그 줄부터 ty 가 다시 추적하고, 힌트가 실제 결과와 맞는지는 `ax check` 가 검사해요.
- `GPT[50257, 768, 10]` 처럼 `C // N` 이 나누어떨어지지 않으면 `Attention` 을 만들 때 `K 축을 계산할 수 없어요: 768 은(는) 10 (으)로 나누어떨어지지 않아요 (C=768, N=10)` 가 나요. 크기를 하나 빠뜨려도(`GPT[50257, 768]`) 바로 오류예요.
- 시제품 `core-poc/type_axes_dtype/gpt.py` 에서 같은 구조가 (`S` 를 나누기 전 모양으로) 768/12, 1024/16 두 크기로 돌아요. 축 검사로 호출당 약 10µs 가 더 들어요.

## 축과 shape 검사

축은 클래스의 타입 매개변수예요. `[]` 에는 shape 를, `()` 에는 설정을 넣어요.

```python
class Attention[C, N, K = C // N](ax.Fn): ...  # 축 선언 = 클래스 머리


Attention[768, 12]()  # 크기 묶기 → 클래스 Attention[C=768, N=12, K=64]
net.Linear[C, F](init=init.Xavier())  # 레이어도 같은 방식


def forward[B, T](
    self, x: Tensor[f32, B, T, C]
) -> Tensor[f32, B, T, C]: ...  # 호출마다 정해지는 축
```

- **크기 묶기.** `GPT[50257, 768, 12]` 는 크기가 묶인 하위 클래스를 만들어요. 같은 크기면 같은 클래스라 `isinstance` 와 캐시가 그대로 돼요. 파생 축(`K = C // N`, `F = 4 * C`)은 머리의 기본값으로 계산하고, 안 나누어떨어지거나 크기가 모자라면 `ShapeError` 예요. 크기를 안 주고 `Attention()` 으로 만들어도 오류예요. forward 본문의 `T // 2` 는 보통 정수처럼 내림이에요. `class Wide[C](Linear[C, C])` 처럼 상속해도 부모의 축까지 같이 묶여요.
- **호출 검사.** Fn 을 부르면 입력·출력의 dtype 과 shape 를 힌트에 맞춰 봐요. 처음 본 축(`B`, `T`)은 그 호출의 크기로 묶이고, 묶인 축이 다시 나오면 같아야 해요. shape 가 다르면 `ShapeError`, dtype 이 다르면 `TypeError` 예요.
- **힌트에는 축 이름만.** `Tensor[f32, 2 * T]` 는 오류예요. 호출 축은 부르기 전에 크기가 없어서 계산할 수 없고, 클래스 축만 되면 규칙이 둘로 갈려요. 계산은 기본값으로 옮겨요: `forward[B, T, U = 2 * T]`.
- **ty 가 잡는 것.** 축 자리 혼동(`Linear[F, C]` 자리에 `C` 축), dtype 혼동, 반환 주석 틀림, 생성자 인자 오타와 개수. 축 계산 자리의 ty 오류는 `ax server` 와 `ax check` 가 걸러요.
- **`ax check` 와 shape LSP 가 잡는 것.** 축 계산(`C // N`, `reshape`, `concat` 의 원소 수), 경계 힌트가 실제 결과와 맞는지, 같은 rank 에서 축 이름만 엇갈린 호출(`matmul(y, x)`, ty 1.5 가 못 잡아요), 공개 API 의 맨 `Tensor`. axon 과 항상 같이 설치되고 CI 필수예요.
- **broadcasting 은 축 이름으로.** 오른쪽 끝부터 이름을 맞추고, 빈 자리와 이름 없는 크기 1 축(`One`)만 늘어나요. 이름 있는 축은 `T=1` 이어도 안 늘어나요. 이름 없는 축이 크기가 같은 이름 있는 축을 만나면 이름을 물려받고, 크기가 다르면 오류예요 (`from_numpy` 로 만든 상수를 Fn 안에서 바로 더할 수 있어요): `Tensor[f32, B, K] + Tensor[f32, K]` 는 되고 `Tensor[f32, B, K] + Tensor[f32, B]` 는 ty 오류예요. 늘어난 축을 backward 에서 다시 합치는 일은 엔진이 한 곳에서 해요.
- **shape 가 끊기지 않게.** 모든 공개 연산과 Fn 은 shape 시그니처를 가져요. 타입으로 못 적는 연산(`reshape`, `concat`)은 받는 줄에 힌트를 달아 다시 붙잡아요.

**텐서가 축 이름을 들고 다녀요.** 실행 중 `x.sum(T)` 는 `x.shape` 에서 T 의 위치를 찾아요. 중간값에는 힌트가 없어서, 힌트에서 위치를 찾는 방식으로는 안 돼요.

```python
x.shape  # (B=32, T=32, C=768)  축마다 Axis, 이름 없는 원본 데이터는 그냥 int
x.sum(T)  # B=T=32 처럼 크기가 같아도 이름으로 구분해요
W  # Linear[C, C] 의 가중치는 (C, C): 같은 이름이 두 번 있어도 돼요
W.sum(C)  # 오류: C 축이 2번 있어요. S = T 처럼 이름을 나누거나 위치로 골라 주세요
W.sum(-1)  # 위치 지정은 허용
```

- **같은 이름이 두 번.** 텐서는 만들 수 있어요. `Linear[C, C]` 의 가중치와 그 기울기가 `[C, C]` 예요. 그 이름으로 축을 고를 때만 오류예요.
- **크기가 같은 다른 축은 `S = T`.** `forward[B, T, S = T]` 는 T 와 크기는 같고 이름은 다른 축 S 를 만들어요. `K = C // N` 과 같은 기본값 문법이에요. 입력에 S 가 없으면 부를 때마다 T 의 크기로 S 축을 새로 만들어요. ty 1.5.0 도 S 와 T 를 다른 축으로 봐요. LSP 가 이 기본값을 읽는 일은 아직 시제품이 없어요.

- **`Axis` 는 이름이 붙은 정수예요.** `int` 를 상속해서 `C // N`, `K**0.5` 에 그대로 쓰고, 계산 결과는 이름 없는 int 예요. 이름과 크기가 `x.shape` 하나에 다 있어서 `x.axes` 는 따로 없어요.
- **`==` 는 이름도 봐요.** Axis 끼리는 이름과 크기를, 그냥 숫자와는 크기만 비교해요. `B=32 == T=32` 는 `False`, `B == 32` 는 `True` 이고, `(B, D) == (32, 784)` 는 `True`, `(B, D) == (T, D)` 는 `False` 예요. 대신 `B == 32` 이고 `32 == T` 여도 `B == T` 는 아니라서, Fn 의 클래스 캐시 같은 키에는 (이름, 크기) 를 넣어요.
- **축 찾기는 `shape.position(T)`.** 이름으로 찾아요. 한 연산에서 이름은 같은데 크기가 다른 축(T=8 과 T=16)이 만나면 오류예요.
- **출력.** 축은 어디서나 `이름=크기` 예요. 텐서의 첫 줄은 타입 힌트와 같은 모양이라 코드와 바로 비교돼요.

```text
>>> x.shape
(B=32, D=784)
>>> x
Tensor[f32, B=32, D=784]
[[0.12, 0.53, ..., 0.08],
 ...
 [0.91, 0.07, ..., 0.44]]
>>> Tensor.from_numpy(a, f32).shape
(32, 784)
```

- **결과 축.** 원소별 연산은 이름 broadcasting 의 결과, `@` 는 앞쪽 축 + (M, N) 이고 안쪽 축 이름이 다르면 오류예요. `transpose` 는 두 이름을 맞바꾸고, `reshape(B, T, N, K)` 는 넘긴 축이 그대로 새 이름이 돼요. 줄이기는 그 축을 빼고, `keep=True` 면 그 자리가 `One` 이에요.
- **Fn 경계.** 클래스 축은 축 객체째 넘겨서 `MLP[C=8]` 안의 `Linear[C, F]` 는 `Linear[C=8, F=32]` 가 돼요 (부른 쪽의 C, F 를 그대로 가져요). 호출마다 정해지는 B, T 는 들어온 텐서의 축에 묶여서 부른 쪽 이름이 그대로 이어져요. 힌트에 이름이 있는 축에 크기는 같고 이름이 다른 축이 오면 오류예요 (`Linear[C, C]` 에 F=16 축). 크기만 보는 검사는 이런 실수를 못 잡아요.
- **이름 없는 입력.** `Tensor.from_numpy` 와 `data.Loader` 에서 온 텐서는 축이 이름 없는 int 이고, 이름 있는 힌트를 가진 첫 Fn(모델의 `forward[B]`)을 지나며 이름을 얻어요. 같은 B 자리에 이름 있는 축과 없는 축이 같이 오면 인자 순서와 상관없이 있는 이름을 써요. `forward[*S]` 처럼 일반화된 Fn 만 지나면 이름 없는 채로 남아요. Fn 밖에서는 `x.sum(-1)` 처럼 위치로 골라요.
- **ty 와의 관계 (결정).** ty 는 값 자리에 쓴 `T` 를 그냥 `TypeVar` 로 봐서 `h.sum(T)` 가 `Tensor[f32, *tuple[Any, ...]]` 이 되고, 축 계산(`4 * C`, `C // N`)에는 `unsupported-operator` 오류를 내요. 그래서 `ax server` 가 `ty server` 를 자식으로 띄우고 그 앞에 서요. 에디터는 ax 하고만 말하고, 메시지는 ty 로 그대로 넘기되 세 군데만 고쳐요.
  - inlay hint 와 hover: 우리가 shape 를 아는 자리만 ty 답을 우리 shape 로 바꿔요. 모르는 자리와 일반 변수(`n = len(xs)` 의 `int`)는 ty 답 그대로라, ty 힌트를 끌 필요가 없어요.
  - 진단: 잎이 전부 축 이름과 숫자인 식 자리의 `unsupported-operator` 만 빼고, shape 진단을 더해요. 그래서 축 계산에 `# ty: ignore` 를 달지 않아요. 없는 이름(`4 * D`)이나 다른 ty 오류는 그대로 남아요. `ax check` 도 `ty check` 결과를 같은 규칙으로 걸러서, CI 는 `ty check` 대신 `ax check` 하나만 돌려요.
  - 자동완성, 정의로 이동, 이름 바꾸기 같은 나머지는 손대지 않고 통과해요.
  - VS Code 는 ty 확장을 그대로 쓰고 `ty.path` 에 `ax-ty` 실행 파일을 넣어요. 확장은 `--version` 과 `server` 두 가지만 불러서, `ax-ty` 는 버전은 ty 답을 넘기고 server 는 프록시를 띄워요. 신뢰한 작업 공간에서만 돼요.
  - 시제품: `core-poc/shape_lsp/proxy.py`. 1343줄 파일에서 입력할 때 더해지는 시간은 3 ms 안팎이에요.
- **추론 못 하는 곳.** `sum(axes[i])` 처럼 실행해야 아는 축, 아직 규칙을 안 쓴 연산은 "모름"으로 두고 경고하지 않아요. 그 자리는 ty 답이 그대로 보이고, 그 뒤로는 실행 중 검사가 맡아요. `reshape` 는 축 이름을 넘길 때만 추론해요. 시제품: `core-poc/shape_lsp/`.
- 시제품: `core-poc/axis_names/` (`S` 를 나누기 전의 작은 GPT 가 B=T=8 로 끝까지 돌고 logits 가 `(B, T, V)`, ty 확인은 `ty_axis_value.py`).

**Shape 값.** `x.shape` 는 `class Shape(tuple)` 이에요. tuple 이라 `x.shape == (32, 784)` 가 되고, `shape[0]` 과 `shape[T]` 도 둘 다 되고, 원소 수는 `shape.size` 예요.

**shape 도구 기능** (전부 만들기로 정했어요)

| 기능 | 예 | 맡는 곳 |
| --- | --- | --- |
| hover | 변수에 마우스 → `(B, N, T, K)` | shape LSP |
| inlay hint | 줄 끝에 회색 `# (B, N, T, S)` | shape LSP |
| code action | 밑줄에서 고치는 코드 제안 | shape LSP |
| 축 이름 연산 | `x.sum(T)`, `x.transpose(T, N)` | Tensor API |
| 문자열 없는 rearrange | `rearrange(x, (B, T, (N, K)), (B, N, T, K))` | API + 엔진 |
| 범위 제약 | `assert require(T <= 1024)` | 엔진 |
| dtype 타입 | `Tensor[f32, B, T, C]` | ty + 엔진 |
| 레이어 shape | `net.Linear[C, F]` | ty + 엔진 |
| backward shape 검사 | bias 기울기가 `(C,)` 로 줄었는지 | 엔진 + 테스트 |
| 구체값 미리보기 | 데이터 없이 레이어별 shape, 메모리, FLOPs | 엔진 |

## dtype

dtype 은 `Tensor` 의 첫 타입 인자예요. 표와 규칙은 우리가 갖고, 백엔드는 정해진 dtype 으로 계산만 해요.

```python
x: Tensor[f32, B, K]
x + 1.0  # Tensor[f32, B, K]   Python 숫자는 약한 타입이라 텐서 dtype 을 따라요
x > 0  # Tensor[bool_, B, K] 비교는 원소별 bool 마스크
x * (x > 0)  # Tensor[f32, B, K]   bool 은 숫자와 섞이고 숫자 쪽 dtype (NumPy 와 같아요)
(x > 0).sum(K)  # Tensor[i64, B]      True 의 개수
x.argmax(K)  # Tensor[i64, B]
x.astype(bf16)  # Tensor[bf16, B, K]
```

- **dtype 목록.** `bool_`, `i32`, `i64`, `f16`, `bf16`, `f32`, `f64`. 기본은 `f32` 고, 만들 때 항상 dtype 을 명시해서 백엔드 기본값(NumPy f64, MLX f32)이 끼어들지 않아요.
- **dtype 은 클래스예요.** 객체는 타입 자리에 못 들어가서 `Tensor[f32, B]` 를 쓰려면 클래스여야 해요. `class f32(DType, kind="float", digits=24, exp=8)` 처럼 선언하는 줄에 값을 적고, 이름은 클래스 이름을 그대로 써요.
- **승격은 규칙 하나예요.** 결과는 두 dtype 을 모두 담을 수 있는 것 중 가장 작은 것이고, 없으면 오류예요. "담을 수 있다" 는 종류가 같고 유효 숫자 비트와 지수 비트가 모두 크거나 같다는 뜻이고, `bool_` 은 무엇에나 담겨요. 이 관계는 부분순서이고 결과는 두 원소의 최소 상계라서, 섞는 순서나 묶는 순서를 바꿔도 결과가 같아요.

```text
        ┌─ i32 ── i64
bool_ ──┤
        │   ┌─ f16 ──┐
        └───┤        ├─ f32 ── f64
            └─ bf16 ─┘
```

- **같은 종류.** `f16 + f32` 는 `f32`, `i32 + i64` 는 `i64`. `f16 + bf16` 은 서로를 담지 못해서(f16 은 정밀도, bf16 은 표현 범위) 둘 다 담는 `f32` 예요.
- **정수와 실수 텐서는 섞지 않아요.** 그림에서 만나는 곳이 없어서 `Tensor[i64, ...] + Tensor[f32, ...]` 는 오류이고 `i.astype(f32)` 로 맞춰요. ty 가 먼저 잡고, 타입 힌트가 없어서 ty 가 놓친 코드는 실행 중에 `astype` 을 안내하는 오류를 내요.
- **약한 Python 숫자.** 종류(`bool < int < float`)가 텐서 이하면 텐서 dtype 을 따라요 (`x + 1.0`, `i + 1`). 넘으면 숫자를 기본 dtype(`int` 는 `i64`, `float` 는 `f32`)으로 보고 승격해요. 그래서 `bool_` 텐서는 1 과 0 으로 계산돼서 `+ 1` 이 `i64`, `+ 1.0` 이 `f32` 이고, `i64` 텐서 `+ 1.5` 는 `i64 + f32` 와 같은 오류예요.
- **bool 은 NumPy 처럼.** 숫자 텐서와 섞이면 숫자 쪽 dtype, `bool + bool` 과 `bool * bool` 은 bool 이에요. ty 로 확인했어요 (`core-poc/dtype_type/bool_mix.py`).
- **연산이 정하는 것.** 정수 / 정수는 `f32`, `bool - bool` 은 오류예요. 승격이 아니라 연산의 성질이라 `Div`, `Sub` 에 둬요.
- **스칼라 결과는 0차원 Tensor.** `sum` 과 인덱싱 결과는 항상 0차원 Tensor 이고, Python 값은 `.item()` 으로만 꺼내요.
- **백엔드 차이는 드러내요.** `bf16` 은 ml-dtypes 로 세 백엔드에서 같은 이름이고, Metal 에서 `f64` 를 쓰면 몰래 CPU 로 돌리지 않고 오류예요.
- **dtype 을 일반화한 레이어.** `forward[D: DType, B](self, x: Tensor[D, B, I]) -> Tensor[D, B, O]` 처럼 쓰면 들어온 dtype 그대로 통과해요 (ty, 실행 모두 확인).

## Tensor 와 연산

연산자가 있는 수학은 연산자, 연산자가 없는 텐서 수학은 Tensor 메서드예요. 공개 `ops` 모듈은 없어요.

```python
y = x @ W + b  # + - * / ** @ 와 단항 -
mask = x > 0  # == != < <= > >= 는 원소별 bool 마스크
x.equal(y), x.allclose(y)  # 전체 비교는 이름 있는 메서드 → bool
x.exp().log(), x.sqrt(), x.tanh()
x.sum(K), x.mean(K), x.max(K, keep=True), x.var(K), x.argmax(K)
x.reshape(B, T, N, K), x.transpose(T, N), a.concat(b, T), x.split(C, (C1, C2))
emb.take(idx, V)  # Embedding 조회
x.where(cond, other)  # cond 가 참이면 x, 아니면 other
x.detach()  # 값은 그대로, 기울기만 끊기
x.astype(f16)

t = Tensor.from_numpy(a, f32)  # NumPy 와는 이름 있는 변환으로만 주고받아요
a = t.to_numpy()
```

**규칙**

- 텐서는 불변이에요. `+=` 같은 제자리 연산은 막혀 있어요.
- `bool(t)`, `if t:` 는 원소가 하나일 때만 돼요. Tensor 는 해시가 안 돼요.
- NumPy 배열과 바로 섞으면 오류예요 (`__array_ufunc__ = None`). 조용히 바꾸면 dtype 과 장치를 놓쳐서예요.
- Python 숫자는 들어오자마자 0차원 Tensor 가 돼요. 그래서 프리미티브는 Tensor 끼리 한 경우만 구현해요. 약한 숫자 규칙은 이때 바로 적용해서 dtype 을 정해요 (`f16` 텐서 `+ 1.0` 의 1.0 은 `f16`). Tensor 가 "약하다" 는 표시를 들고 다닐 필요가 없어요. 정수가 그 dtype 에 안 담기면 `OverflowError` 예요 (`i32` 텐서 `+ 2**31`).

Python 리스트도 짝이 맞는 이름으로 주고받아요: `Tensor.from_list([[1, 2], [3, 4]], i64)`, `t.to_list()`. 0차원 텐서는 리스트가 아니라 `.item()` 으로 꺼내요. 실수로 정수나 bool 텐서를 만들면 오류예요 (`from_list([1.7], i64)`). 말없이 소수점을 버리지 않고, 버리려면 `astype(i64)` 로 드러나게 써요. 정수로 실수 텐서를 만드는 건 돼요. `from_numpy` 와 `from_list` 는 지금 NumPy 백엔드에 만들어요 (백엔드 고르기는 열린 항목).

**프리미티브 32개** (`src/axon/_core/ops/`, 파일마다 docstring 만 있고 본문은 같이 써요)

| 종류 | 연산 | 미분 |
| --- | --- | --- |
| 산술 | add, sub, mul, div, neg, pow | 있음 |
| 행렬곱 | matmul | 있음 |
| 비교 | eq, ne, lt, le, gt, ge | 없음 (bool 출력은 자동으로 상수) |
| 원소별 | exp, log, sqrt, tanh | 있음 |
| 줄이기 | sum, max, mean, var | 있음 (mean, var 는 합성) |
| 정규화 | softmax | 있음 (합성) |
| 인덱스 | argmax | 없음 (정수 출력) |
| 모양 | reshape, transpose, concat, split, take | 있음 |
| 선택·기타 | where, astype, detach | where·astype 있음, detach 는 끊기 |
| 손실 | cross\_entropy | 손으로 쓴 backward (softmax − onehot) |

**프리미티브 쓰는 법.** 손으로 쓰는 건 `_core/ops/` 의 Op 클래스 하나예요. `Op[*In, Out]` 을 상속하면 ty 가 backward 의 기울기 개수와 shape 를 forward 와 맞춰 봐요.

```python
class Exp[*S](Op[Tensor[f32, *S], Tensor[f32, *S]]):
    y: Tensor[f32, *S]  # backward 에 쓸 값 (호출마다 새 인스턴스)

    def forward(self, x: Tensor[f32, *S], /) -> Tensor[f32, *S]: ...
    def backward(self, g: Tensor[f32, *S], /) -> tuple[Tensor[f32, *S]]: ...  # g · y
```

- Tensor 와 Op 는 서로를 써서 바로 import 하면 원이 돼요. tensor.py 에는 연산마다 빈 칸(`add = Primitive()`)만 두고, `ops/__init__.py` 가 `tensor.add.op = Add` 로 끼워요.
- `scripts/gen_prims.py` 가 Op 를 읽어 연산 칸, Tensor 메서드, 축 이름 broadcasting 오버로드, 타입 검사용 probe(`_core/_probes.py`), 칸에 끼우는 `ops/__init__.py` 를 생성해요. 생성 영역은 `# <gen_prims: 이름>` 사이이고, 손으로 고치지 않아요.
- backward 를 쓰지 않은 Op 는 합성 연산이에요. 엔진이 안쪽 연산을 따라 미분해요 (mean, var, softmax).
- 출력 dtype 이 bool 이나 정수인 연산은 엔진이 자동으로 상수로 다뤄요. 따로 표시하지 않아요.
- backward 도 Tensor 연산으로 써요. 그래야 2계 미분이 그대로 돼요.

## 자동미분

미분은 값이 아니라 함수에 해요. 계산이 끝난 값은 상수라서, 먼저 도함수를 얻고 거기에 점을 넣어요.

```python
vg = ax.value_and_grad(lambda m, x, y: loss_fn(m(x), y), model)  # 손실값과 기울기를 함께
loss, grads = vg(model, x, y)  # grads 는 model 과 같은 모양의 트리

# f(W, x), h(W, b, x) 처럼 미분 대상도 인자로 받아요
df = ax.grad(f, W)  # 기울기만 주는 도함수. 아직 계산 안 함
gW = df(W, x)  # 점을 넣으면 그때 계산
gW, gb = ax.grad(h, (W, b))(W, b, x)  # 대상이 여럿이면 같은 순서의 튜플
dW, db = ax.grad(h, (W, b))  # 풀어서 편도함수 함수로도 써요
gx, gy = ax.grad(g)(x, y)  # 대상을 생략하면 모든 입력
d2 = ax.grad(ax.grad(f, W), W)(W, x)  # 도함수도 함수라 2계 미분
```

- **대상.** 모델 객체, 텐서, 그 튜플이에요. 모델은 바뀌는 그릇이라 스텝이 지나도 같은 객체로 남아요. 결과는 대상과 같은 모양이고, 개수가 틀린 구조분해는 ty 가 잡아요.
- **손실 함수는 lambda 로.** 이름 붙인 함수를 따로 만들지 않고 `ax.value_and_grad(lambda m, x, y: loss_fn(m(x), y), model)` 처럼 그 자리에 써요. `vg` 는 루프 밖에서 한 번 만들고 루프에서는 부르기만 해요. 손실이 여러 줄일 때만 `def` 로 써요. 모델은 꼭 인자로 넣어요. 수학에서 인자에 없는 건 상수라서예요. lambda 인자에는 타입 힌트가 없어서, x 와 y 를 바꿔 넘긴 실수는 ty 가 못 잡고 실행 중 Fn 호출 검사에서 걸려요.
- **대상은 호출 인자에 있어야 해요.** 수학에서 인자에 없는 건 상수라서, 미분 대상(또는 그걸 담은 모델)이 호출 인자에 없으면 기울기 0 을 주지 않고 오류를 내요. 그래서 텐서 대상도 `ax.grad(f, W)(W, x)` 처럼 W 를 인자로 넘겨요.
- **기록은 미분할 때만.** `grad` / `value_and_grad` 가 대상 텐서를 추적 중으로 표시하고, 입력 중 하나라도 추적 중인 연산만 노드를 남겨요. 그래서 평가와 추론은 그래프를 안 만들고 `no_grad` 같은 장치가 필요 없어요.
- **흐름.** 연산을 부를 때마다 Op 인스턴스가 새로 생겨 노드가 되고(입력과 저장값을 가짐), loss 에서 위상 정렬로 거꾸로 돌며 `backward(g)` 를 불러요. 같은 텐서가 여러 번 쓰이면 기울기를 더해요. 끝나면 그래프와 저장값은 버려져요.
- **기울기는 반환값.** 텐서에 `.grad` 를 쌓지 않아요. 배치를 나눠 더할 땐 `g = g + ...` 처럼 직접 더해요.
- **고계 미분.** 구조는 처음부터 열어 둬요(backward 가 Tensor 연산, 추적 표시에 grad 층 번호). 테스트는 MNIST 다음이에요.
- **그래프 그리기.** `p = loss.plot(highlight=(W1, b1))` 가 연산 DAG 를 그려요. `p.show()`, `p.save("mlp.svg")`, `p.dot`, `p.mermaid`, Jupyter 에선 셀 결과로 그림이 나와요. 강조한 텐서까지 역전파가 지나가는 경로를 칠해요. 배치는 Graphviz 가 맡아요.

**그래디언트 검사.** `ax.testing.check_grad` 예요. 직접 쓴 backward 를 미분 정의 그대로 계산한 값 (f(x+ε) − f(x−ε)) / 2ε 과 비교해요. 어긋나면 어느 원소인지 알려줘요. 프리미티브와 backward 를 직접 쓴 Fn 마다 테스트에서 자동으로, 모든 백엔드에서 돌려요. backward shape 검사가 모양을, 이건 값을 확인하는 짝이에요. 테스트에서만 쓰는 도구라 맨 이름(`ax.`)에 두지 않고 `axon.testing` 에 둬요.

```python
from axon.testing import check_grad

check_grad(Affine(), shapes=[(B, I), (I, O), (O,)])  # 무작위 입력으로 인자마다 비교
```

## Fn: 모델과 레이어

모델, 레이어, 활성화, 손실은 전부 `ax.Fn` 하나를 바탕으로 해요. `forward` 는 꼭 쓰고, `backward` 는 필요할 때만 오버라이드해요.

```python
model = MLP[784, 256, 10]()
model.fc1.W  # 파라미터는 속성으로 (오타는 ty 가 잡아요)
model.update(opt(grads, model))  # 모델은 바뀌는 그릇, 갱신은 모델의 메서드로
ema = model.copy()  # 옛 값이 필요하면 복사
with model.train():  # 학습 모드는 이 구간만. 밖은 평가 모드
    ...
print(model)  # 파라미터 트리, shape, dtype, 메모리
y, acts = model.inspect(x)  # 모든 Fn 호출의 입출력 기록
acts[model.fc1].out  # Fn 객체가 키
```

**레이어에 backward 직접 쓰기.** 프리미티브와 같은 규칙이에요. `backward` 를 오버라이드하면 그 호출 전체가 노드 하나가 되고, 안 하면 안쪽 연산으로 미분해요.

```python
class Softplus(ax.Fn):
    def forward[*S](self, x: Tensor[f32, *S]) -> Tensor[f32, *S]:
        self.x = x  # 이 호출의 노드에 저장돼요
        return (1 + x.exp()).log()

    def backward[*S](self, g: Tensor[f32, *S]) -> tuple[Tensor[f32, *S]]:
        return (g / (1 + (-self.x).exp()),)  # 입력마다 기울기 하나
```

**backward 는 forward 인자 순서대로 기울기 하나씩.** 인자가 셋이면 튜플도 셋이에요. 상수인 인자 자리는 `None` 이에요.

**파라미터가 있는 레이어.** 직접 미분할 계산은 W, b 까지 인자로 받는 파라미터 없는 Fn 으로 빼고, 레이어는 그걸 부르기만 해요. 그러면 backward 는 늘 "인자마다 기울기 하나" 규칙 그대로고, 엔진이 인자 W, b 의 기울기를 레이어 속성 경로(`fc1.W`, `fc1.b`)에 붙여 줘요.

```python
class Affine(ax.Fn):  # 파라미터 없음. W, b 도 인자
    def forward[B, I, O](
        self, x: Tensor[f32, B, I], W: Tensor[f32, I, O], b: Tensor[f32, O]
    ) -> Tensor[f32, B, O]:
        self.x, self.W = x, W
        return x @ W + b

    def backward[B, I, O](
        self, g: Tensor[f32, B, O]
    ) -> tuple[Tensor[f32, B, I], Tensor[f32, I, O], Tensor[f32, O]]:
        return g @ self.W.transpose(I, O), self.x.transpose(B, I) @ g, g.sum(B)  # x, W, b 순서


class Linear[I, O](ax.Fn):
    def __init__(self, *, init: Init = He(), bias: bool = True) -> None:
        self.W = ...  # init 으로 만든 (I, O) 텐서
        self.b = ...  # (O,) 텐서
        self.affine = Affine()

    def forward[B](self, x: Tensor[f32, B, I]) -> Tensor[f32, B, O]:
        return self.affine(x, self.W, self.b)  # backward 는 Affine 이 맡아요


class CrossEntropy(ax.Fn):
    def forward[B, K](self, z: Tensor[f32, B, K], y: Tensor[i64, B]) -> Tensor[f32]:
        self.z, self.y = z, y
        return ...  # 평균 −log softmax(z)[y]

    def backward[B, K](self, g: Tensor[f32]) -> tuple[Tensor[f32, B, K], None]:
        dz = ...  # g · (softmax(z) − onehot(y)) / B
        return dz, None  # 라벨 y 는 i64 라 상수 → None
```

**상수가 되는 세 경우.** 이 셋은 기울기를 받지 않고, 직접 쓴 backward 에서는 그 자리에 `None` 을 돌려줘요.

- 출력 dtype 이 bool 이나 정수인 값: 비교 마스크, `argmax`, 라벨 (`Tensor[i64, B]`).
- `x.detach()` 의 결과: 값은 같고 기울기만 끊겨요.
- 미분 대상과 이어지지 않은 값: 데이터 `x`, 미분 대상이 아닌 모델의 파라미터처럼 추적 중이 아닌 텐서.

* **파라미터 트리.** 속성에 달린 텐서와 Fn(리스트 포함)이 자동으로 모여 트리가 돼요. 기울기, 갱신량, 체크포인트 키(`"blocks.0.attn.q.W"`)가 모두 같은 경로를 써요. 점 경로 문자열은 파일 안에서만 쓰고 사용자는 속성으로 접근해요.
* **print.** 트리로 보여줘요. Jupyter 에선 접고 펼 수 있는 HTML 이에요.

```text
GPT[V=50257, C=768, N=12]     162.2M params  f32  649MB
├─ tok: Embedding[V, C]        38.6M  (50257, 768)
├─ blocks: 12 × Block          85.0M
│  └─ [0] Block                 7.1M
│     ├─ attn: Attention        2.4M
│     └─ mlp: MLP               4.7M
└─ head: Linear[C, V]          38.6M
```

- **inspect.** 한 번 돌리며 모든 Fn 호출을 `Call(fn, inputs, kwargs, out, index)` 로 모아요. `acts[f]` 는 늘 하나를 돌려주고, 여러 번 불린 Fn 이면 `acts.calls(f)[i]` 로 꺼내라는 오류를 내요. Fn 출력이 아닌 중간값은 내장 `net.Identity()` 를 끼워 기록해요.
- **합성용 연산자는 없어요.** `f >> g`, `3 * block` 같은 표기는 두지 않아요.

**inspect 와 Identity 예시.** Fn 출력이 아닌 중간값(잔차 덧셈 결과 같은 것)은 새 개념 없이 `net.Identity()` 로 감싸요. Identity 는 값을 그대로 돌려주고, inspect 는 모든 Fn 호출을 기록하니 따로 할 일이 없어요.

```python
class Block[C, N](ax.Fn):
    def __init__(self) -> None:
        self.ln1, self.attn = net.LayerNorm[C](), Attention[C, N]()
        self.ln2, self.mlp = net.LayerNorm[C](), MLP[C]()
        self.resid = net.Identity()  # 첫 잔차 덧셈 결과를 기록하려는 표시

    def forward[B, T](self, x: Tensor[f32, B, T, C]) -> Tensor[f32, B, T, C]:
        x = self.resid(x + self.attn(self.ln1(x)))
        return x + self.mlp(self.ln2(x))


y, acts = model.inspect(idx)  # forward 코드를 고치지 않고 한 번 돌려요
blk = model.blocks[3]
acts[blk.attn].out  # Tensor[f32, B, T, C]  attention 출력 (타입도 나와요)
acts[blk.resid].out  # 첫 잔차 덧셈 결과
(x,) = acts[blk.ln2].inputs  # forward 가 받은 위치 인자. 키워드는 .kwargs
acts.calls(rnn.cell)[3].out  # 여러 번 불린 Fn 은 호출 순서대로
acts[rnn.cell]  # 오류: "rnn.cell 은 12번 호출됐어요. acts.calls(rnn.cell)[i] 로 꺼내세요"
print(acts)  # 호출 트리와 출력 shape
```

- 기록의 키는 문자열이 아니라 Fn 객체라서 잔차나 분기가 있어도 호출마다 잡혀요. 여러 번 불리는 경우는 RNN 셀, 가중치 공유, 같은 블록을 반복 적용하는 구조예요.
- `Call` 은 Fn 의 forward 시그니처를 따라 제네릭이에요. `acts[lin].out` 을 다른 shape 변수에 넣거나 `inputs` 개수를 틀리면 ty 가 잡아요 (`core-poc/fn_shape/inspect_untyped_fn.py`).

**net 의 클래스** (대문자 클래스를 인스턴스로 써요. 소문자 함수나 미리 만든 인스턴스는 없어요)

| 종류 | 클래스 |
| --- | --- |
| 선형 | `Linear[In, Out]`, `Embedding[V, C]` |
| 활성화 | `ReLU`, `GELU`, `Tanh`, `Sigmoid`, `Softmax` |
| 정규화·기타 | `LayerNorm[C]`, `RMSNorm[C]`, `Dropout(p)`, `Identity` |
| 손실 | `CrossEntropy`, `MSE` |

대부분 forward 하나로 연산을 조합해요 (`ReLU`: `x * (x > 0)`). 합성곱, 어텐션, 순환 레이어는 해당 섹션에서 더해요.

## 초기화

초기화는 `axon.net.init` 의 클래스예요. 레이어가 `init=` 으로 받고, fan\_in·fan\_out 은 레이어가 계산해서 넘겨요. 난수는 지금 `ax.seed` 스코프에서 꺼내요.

```python
from axon.net import init

net.Linear[D, H]()  # 기본 init.He(), bias 는 Zeros
net.Linear[H, K](init=init.Xavier(gain=5 / 3))
net.Linear[C, V](bias=False)
net.Embedding[V, C](init=init.Normal(std=0.02, truncate=2.0))
```

| 클래스 | 옵션 (전부 `*` 뒤 키워드) | 값 |
| --- | --- | --- |
| `He` | `gain=√2`, `fan="in" \| "out"`, `dist="normal" \| "uniform"` | std = gain / √fan |
| `Xavier` | `gain=1.0`, `dist="normal" \| "uniform"` | std = gain · √(2 / (fan\_in + fan\_out)) |
| `Normal` | `mean=0.0`, `std=0.02`, `truncate=None` | truncate=2.0 이면 ±2σ 밖은 다시 뽑기 |
| `Zeros`, `Ones` | 없음 | bias, norm 의 shift / scale |
| `Orthogonal` | `gain=1.0` | QR 로 만든 직교 행렬, 3차원 이상은 펴서 만든 뒤 접기 |

- `uniform` 은 같은 분산의 U(−a, a), a = √3 · std 예요.
- 바탕 클래스 `Init` 의 `__call__(shape, *, fan_in, fan_out, dtype)` 만 쓰면 직접 만든 초기화도 똑같이 넣을 수 있어요.
- 레이어 쪽 옵션: `Linear[In, Out](*, init=init.He(), bias=True, bias_init=init.Zeros())`.

## optimizer 와 스케줄

optimizer 는 모델 없이 만들고, 부르면 갱신량만 계산해요. 적용은 모델이 해요.

```python
opt = optim.AdamW(
    lr=optim.sched.warmup_cosine(3e-4, warmup=2000, total=100_000),  # 숫자나 스텝 → lr 함수
    wd=0.1,  # weight decay. 1차원 텐서(bias, norm)는 기본으로 빠져요
    no_decay=(model.tok,),  # 더 뺄 건 객체로
    clip=1.0,  # 전체 기울기 norm 기준 clipping
)
loss, grads = vg(model, x, y)
model.update(opt(grads, model))  # decay 처럼 θ 가 필요한 optimizer 만 model 을 받아요
opt.lr_now, opt.grad_norm  # 지금 lr, clip 전 norm

sgd = optim.SGD(lr=0.1)
model.update(sgd(grads))  # SGD, Adam 은 기울기만

opt.init(model)  # 체크포인트를 먼저 불러올 때만 상태를 미리 만들어요
```

- **상태.** m, v, 스텝 수는 첫 호출 때 기울기 트리의 경로(`fc1.W`)마다 만들어요. 스텝마다 경로와 shape 를 처음과 비교해서, 바뀌면 어느 경로가 어떻게 바뀌었는지 오류로 알려줘요.
- **타입.** `vg` 결과는 `Grads[MLP]`, `opt(grads, model)` 은 `Updates[MLP]`, `model.update` 는 `Updates[Self]` 만 받아요. AdamW 에 model 을 빠뜨리거나, 다른 모델의 기울기나 갱신량을 넣으면 ty 오류예요.
- **메모리.** 갱신은 옛 파라미터 버퍼에 제자리로 써요 (NumPy `out=`, 16 MB 모델에서 최대 추가 메모리 36 MB → 0 MB).
- **지연 계산.** `model.update(...)` 가 끝에서 새 파라미터로 `backend.compute` 를 자동으로 불러요. 학습 루프에서 값을 안 읽으면 MLX 가 스텝마다 계산과 배치를 쌓아요 (배치 128개짜리 784 → 10 선형 모델 468 스텝에 179 MB, 부르면 0 MB). 파라미터만 넘겨도 그걸 만드는 데 쓴 m, v 까지 계산돼요. 파라미터 계산에 안 쓰이는 상태(EMA 등)는 따로 넘겨야 해요.
- **목록.** `optim.SGD`, `optim.Adam`, `optim.AdamW`, 스케줄 `optim.sched.constant`, `linear`, `warmup_cosine`.
- **뜻.** weight decay 는 매 스텝 θ ← θ − lr·wd·θ 로 가중치를 0 쪽으로 당기는 정규화예요. clipping 은 모든 기울기를 한 벡터로 보고 길이가 `clip` 을 넘으면 방향은 두고 길이만 줄여요.
- 옵티마이저를 미분하거나 compile 할 땐 텐서 하나짜리 규칙 `init(p)`, `update[*S](p, g, state)` 를 직접 써요.

## 데이터

가져오기와 전처리는 밖의 도구(HF datasets → NumPy / Polars)가 하고, axon 은 `data.Loader` 하나로 배치를 만들어요.

```python
train = data.Loader(
    x_train,
    y_train,  # NumPy 배열이나 .to_numpy() 가 있는 열 (Polars Series)
    dtypes=(f32, i64),  # 열마다 Tensor dtype. 필수, 추측하지 않아요
    batch=128,  # 필수
    shuffle=True,  # 에폭마다 ax.seed 스코프 난수로
    drop_last=True,  # 배치 shape 를 항상 같게
    transform=f,  # 샘플 하나의 열들 → 열들 (증강, 정규화)
    collate=g,  # 배치 배열들 → 배치 배열들 (패딩)
    prefetch=2,  # 백그라운드 스레드가 미리 만들 배치 수
)
for x, y in train:
    ...  # 에폭 하나 = for 한 번. len(train) = 에폭당 배치 수
```

- `weights=w, samples=n` 으로 가중 복원 추출을 해요 (클래스 불균형). `shuffle` 과는 같이 못 써요.
- 열 길이가 다르거나 `dtypes` 개수가 안 맞으면 만들 때 바로 오류예요.
- 순서: 셔플 → 자르기 → 열마다 인덱싱 → transform → 쌓기 → collate → Tensor. 작업 스레드의 오류는 루프 쪽에서 다시 던져요.
- 다운로드, 디스크 캐시, Dataset 클래스, 멀티프로세스 워커는 없어요.
- 예제 도구 묶음: HF datasets(`with_format("numpy")`), albumentations 2.0.8(증강, MIT, PyTorch 없이 동작), tqdm(진행 표시), Trackio 나 W&B(기록). 프레임워크 의존성은 아니에요.

## 난수와 체크포인트

**난수.** key 를 인자로 넘기지 않아요. 전역 난수 상태가 하나 있고, `with ax.seed(n):` 가 그 구간에서만 다른 상태로 가려요. 초기화, dropout, 셔플이 지금 스코프에서 꺼내 써요.

```python
with ax.seed(42):
    model = MLP[784, 256, 10]()  # 몇 번을 돌려도 같은 초기값
```

- 상태는 (시드, 꺼낸 횟수)라 같은 시드로 다시 들어가면 결과가 같아요. 구간을 나가면 바깥 상태가 끊기지 않고 이어져요. 구현은 `contextvars` 예요 (`core-poc/rng/scoped_rng.py`).
- 난수 생성은 Array API 표준에 없어서 백엔드 파일이 맡아요. (시드, 꺼낸 횟수)를 섞어 정수 key 하나로 만들어 넘겨요. 시제품처럼 `Philox(counter=횟수)` 로 쓰면 다음 난수가 앞 난수를 4칸 민 것과 겹쳐요.

**체크포인트.** 형식은 safetensors 이고, 넘긴 것만 저장해요. 인자는 전부 키워드예요.

```python
ax.save("ckpt.safetensors", model=model, opt=opt, step=step)
ax.save("weights.safetensors", model=model)  # 가중치만

model = MLP[784, 256, 10]()
ax.load("ckpt.safetensors", model=model, opt=opt)  # 모델은 제자리에서 채워요
```

- 키는 파라미터 경로(`"fc1.W"`), optimizer 상태는 `"opt.m.fc1.W"` 처럼 접두사를 붙여 같은 파일에 넣어요. `step` 같은 작은 값은 메타데이터예요. 목표는 HF GPT-2 가중치를 변환 표 하나로 읽는 거예요.
- 경로나 shape 가 다르면 빠진 경로, 남는 경로, 다른 shape 를 이름으로 알려줘요. dtype 이 다르면 조용히 바꾸지 않고 오류예요. 파일에 있는데 넘기지 않은 건 무시하고, 넘겼는데 파일에 없으면 오류예요.
- save/load 는 직접 짜고, 공식 safetensors 패키지는 테스트에서 서로 읽히는지 대조하는 데만 써요.
- 조기 종료는 프레임워크 기능이 아니라 루프 몇 줄이에요: 검증 정확도가 좋아질 때 `ax.save("best.safetensors", model=model)`, `patience` 번 안 좋아지면 `break` 후 `ax.load`.

## 도구와 레포 구조

레포는 [github.com/rhseung/axon](https://github.com/rhseung/axon) 의 main 이에요 (옛 코드는 `legacy` 브랜치).

```bash
uv run ruff format          # 포맷
uv run ruff check           # 린트 (E F I UP B N RUF, 줄 100)
uv run ax check             # ty check + 축 계산 자리 거르기 + shape 검사 (CI 필수). invalid-type-form 만 꺼요
uv run ax server            # 에디터용 LSP. ty server 앞에 서요 (VS Code 는 ty.path = ax-ty)
uv run pytest               # 백엔드 매개변수 테스트, gradcheck, hypothesis
```

- **Python 3.14, uv 만.** 3.14 의 지연 평가 주석 덕에 `Tensor[f32, B, T]` 힌트에 따옴표가 필요 없고, 클래스 타입 매개변수의 기본값(`K = C // N`)을 써요.
- **의존성.** 기본은 numpy, ml-dtypes(bf16), pygls, sympy(shape 도구). 선택은 `axon[mlx]`(Apple Silicon), `axon[cuda]`(cupy). 개발 그룹은 pytest, hypothesis, ruff, ty, safetensors(대조용), mlx(백엔드 테스트. Mac 은 Metal, CI 는 Linux CPU 빌드).
- **CI.** `uv sync --locked` → `ruff format --check` → `ruff check` → `ax check`(안에서 `ty check`) → `pytest`, 그리고 `gen_prims.py --check` 로 생성 코드가 최신인지 봐요.
- **ax 출력.** ruff 형식(`file:line:col: SHP003 메시지`)이고, 줄 단위로 `# ax: ignore[SHP003]` 로 꺼요. 설정은 pyproject 의 `[tool.ax.check]`.
- **백엔드.** 계산은 Array API 표준(`backend.xp`) 한 벌로 하고, 백엔드 파일에는 표준 밖 차이(dtype 대응, 난수, `out=` 제자리 쓰기, Metal f64 오류)만 둬요. NumPy 가 기준이고 MLX(Metal), CuPy(CUDA) 순서로 붙여요.
  - dtype 은 이름 문자열(`"f32"`)로만 주고받아요. 결과 dtype 은 `dtype.py` 가 정하고, `backend.cast(x, dtype)` 가 그 dtype 의 배열로 맞춰요 (argmax 는 NumPy i64, MLX uint32).
  - 배열 타입은 `Array` Protocol 이에요. `shape`, `ndim`, `dtype`, `__array_namespace__`, 인덱싱만 있고 연산자는 없어요. 계산은 `xp` 함수로만 해요.
  - `xp` 의 타입은 `Namespace` Protocol 이에요. 연산이 쓰는 표준 함수만 적고, 새 함수를 쓰게 되면 한 줄 더해요. numpy 와 mlx.core 모듈이 그대로 맞는지 ty 가 봐요.
  - `xp` 의 리덕션은 `keepdims=True` 로만 불러요. 없으면 NumPy 가 배열 대신 스칼라를 줘요. 축을 없애려면 `xp.squeeze` 를 써요.
  - `Any` 는 쓰지 않아요. ruff `TID251` 이 `typing.Any` import 를, ty `missing-type-argument` 가 인자 없는 `Tensor` 를 막아요.
  - 백엔드 이름 타입 `BackendName` 은 바탕 클래스가 아니라 `_load.py` 에 있어요. 바탕 클래스는 자기 하위 클래스를 몰라야 해서예요.
  - MLX 의 지연 계산은 `backend.compute(*arrays)` 로 끝내요 (NumPy 는 아무 일도 안 해요).
  - 합은 `xp.sum` 대신 `backend.sum` 이에요. bf16 은 256 + 1 = 256 이라 NumPy 에서 1 을 1000번 더하면 256 이 나와요. 16비트 실수는 f32 로 더하고 마지막에 반올림해요.
  - NumPy 와 주고받을 때는 항상 복사해요. 난수는 정수 key 를 받아 f32 로 줘요.

**공개 이름**

| import | 안에 있는 것 |
| --- | --- |
| `import axon as ax` | `Tensor`, `Fn`, dtype(`bool_ i32 i64 f16 bf16 f32 f64`, `DType`), `Shape`, `grad`, `value_and_grad`, `seed`, `save`, `load` |
| `axon.net` | 레이어·활성화·손실 클래스, `net.init` |
| `axon.optim` | `SGD`, `Adam`, `AdamW`, `optim.sched` |
| `axon.data` | `Loader` |
| `axon.testing` | `check_grad` (테스트용) |

**폴더** (파일 하나에 클래스나 공개 함수 하나, 파일 이름은 그 이름의 snake\_case)

```text
src/axon/
├── __init__.py               # 맨 이름만 다시 내보내요
├── _core/                    # 속. 사용자는 import 하지 않아요
│   ├── dtype.py  shape.py  tensor.py  fn.py  op.py
│   ├── primitive.py              # Op 를 끼우는 칸
│   ├── binding.py  exact.py      # Fn 이 축을 묶고 파생 축을 계산하는 곳
│   ├── ops/                  # 프리미티브 하나에 파일 하나 (손으로 쓰는 곳)
│   ├── _probes.py            # [생성] 타입 검사용
│   ├── autodiff.py           # 노드 기록, 역전파, grad, value_and_grad
│   ├── rng.py                # seed 스코프
│   └── backend/  _array.py  _base.py  _numpy.py  _mlx.py  _cupy.py  _load.py  _backend_of.py
├── net/                      # linear.py  relu.py  layer_norm.py ...  init/he.py ...
├── optim/                    # _base.py  sgd.py  adam.py  adamw.py  sched/
├── data.py                   # Loader
├── io.py                     # save, load
├── testing/                  # check_grad.py
└── tools/                    # ax 명령: __main__.py  engine.py  check.py  server.py
scripts/gen_prims.py          # ops/ 를 읽어 생성 영역과 _probes.py 를 만들어요
tests/                        # src 와 같은 모양
examples/
```

의존 방향은 `dtype ← shape ← op ← primitive ← tensor ← binding ← fn ← ops ← autodiff ← net, optim, io, data ← axon/__init__` 한 방향이고, 테스트로 지켜요.

## 구현 순서

날짜 없이 순서만이에요. 본문은 단계마다 같이 써요.

1. **Tensor, dtype, 축 코어.** dtype 표와 승격, NumPy 백엔드, `Axis` 와 `Shape`, Tensor 감싸기, 연산자, 이름으로 축 맞추기.
2. **Fn 호출과 Add.** 축 크기 묶기(호출 축의 기본값 `S = T` 포함), 입력·출력 검사, 이름 없는 축에 이름 붙이기. 프리미티브는 `Add` 하나. 다른 연산을 쓰기 전에 `gen_prims.py` 를 먼저 만들어 `Add` 부터 생성해요.
3. **shape 추론 엔진 (최소판).** AST 를 따라가는 정적 추론, ty 앞에 서는 `ax server` 와 `ax-ty`, ty 결과를 거르는 `ax check`. `a + b` 와 Fn 경계만 (축 기본값 `S = T`, `K = C // N` 읽기 포함). 축 규칙은 실행할 때와 같은 `shape.py` 를 써요. ty 버전을 고정하고, 실제 VS Code 창에서 `ty.path` 로 붙여 확인해요. 이 뒤로는 프리미티브를 하나 쓸 때마다 추론 규칙도 같이 써요.
4. **1단계 프리미티브 본문.** sub, mul, div, neg, matmul, 비교 6개, exp, log, sum, max, mean, argmax, astype, detach, where, cross\_entropy 의 forward·backward. 지금 생성하는 오버로드는 dtype 이 같고 앞 축이 하나 빠진 경우까지예요. bool 이나 다른 비트 수와 섞기, 축이 둘 이상 빠진 경우, `One` 은 실행은 되지만 ty 가 오류를 내니 여기서 `gen_prims.py` 에 더해요. bool 텐서 + Python 숫자도 결과 dtype 이 ty 에는 `bool_` 로 보여요.
5. **자동미분 엔진.** 노드 기록, 위상 정렬, broadcast 축 합치기, 승격된 입력의 기울기를 원래 dtype 으로 되돌리기, `grad`, `value_and_grad`, `check_grad`.
6. **Fn 나머지.** 파라미터 트리, `update`, `train()`, `copy`, 트리 `print`, `inspect`.
7. **net 과 init.** Linear(안에 Affine), ReLU, Dropout, CrossEntropy, Identity 와 He, Xavier, Normal, Zeros, Ones, Orthogonal.
8. **optimizer 와 데이터.** SGD, Adam, AdamW, 스케줄, `data.Loader`, `ax.seed`.
9. **MNIST 통과.** 테스트 정확도 98%. 여기까지가 코어예요.
10. **save / load.**
11. **shape 도구 마무리.** 프로젝트 전체 진단(ty 의 workspace 모드) 거르기, code action, 범위 제약, `reshape` 크기 계산, 2단계 연산 규칙.
12. **MLX 백엔드.** 같은 테스트를 Metal 에서.
13. **2단계 프리미티브와 GPT.** pow, sqrt, tanh, reshape, transpose, take, concat, split, var, softmax 와 Embedding, LayerNorm, GELU, 고계 미분 테스트.

손으로 먼저 유도해볼 질문: matmul 의 backward 를 인덱스로 쓰면 왜 전치가 나오나요? broadcast 된 입력의 기울기는 왜 그 축으로 더하나요? 순차 MLP 에서도 왜 위상 정렬이 필요한가요? softmax 와 cross-entropy 를 합쳐 미분하면 왜 p − y 인가요?

## 열린 항목

정해지면 위 섹션으로 옮기고 여기서 지워요.

**설계가 더 필요한 것**

- 클래스 밖에서 축 이름 쓰기: `data.Loader` 의 shape 힌트, 구체값 미리보기(`shape_only`)에 크기 주기, 모듈 수준 함수의 축. 지금 예제는 Loader 에도 손실 lambda 에도 축 힌트가 없고, shape 검사는 모델의 `forward[B]` 가 맡아요.
- 텐서 생성 함수: `zeros`, `ones`, `arange`, 하삼각 마스크. GPT 의 위치 임베딩과 causal mask 에 필요해요.
- shape 가 일반화된 forward 의 `inspect` 결과 타입 (ty 가 못 정하는 경우의 오버로드).
- Fn 후보 기능: freeze, share(가중치 공유), replace, to·astype(장치·dtype 이동), recompute, compile.
- `Tensor | None` 이나 `tuple[Tensor[...], ...]` 힌트. 지금 Fn 은 `Tensor[...]` 하나인 인자와 반환만 맞춰 보고 나머지는 그대로 통과시켜요.
- `forward[B, T, S = T]` 에 이름이 이미 `S` 인 축이 T 자리로 들어오면 S 축이 둘이 돼요. 그 이름으로 고를 때 오류가 나는데, 새 이름을 지어 줄지.
- 난수 상태를 체크포인트에 넣는 키워드 (`rng=True` 같은 것).
- `data.Loader` 의 멀티프로세스 워커, 복사 없는 경로(DLPack, Arrow), 메모리보다 큰 데이터.
- 사용자가 백엔드와 장치를 고르는 방법. 지금은 내부 함수 `load("mlx")` 까지만 있어요.
- 사용자가 만든 백엔드를 `Backend` 객체로 등록하는 길 (`register`). `backend_of` 가 등록된 것도 찾게 하면 돼요.
- 갱신의 `out=` 제자리 쓰기와 텐서 불변이 부딪히는 경우: `W0 = model.W` 를 들고 있으면 갱신 뒤 `W0` 도 바뀌어요.
- MLX 의 `take` 는 범위를 벗어난 번호에 오류를 내지 않아요. `Take` 에서 검사할지.
- mixed precision(bf16 계산 + f32 마스터 가중치), 기울기 누적.
- 그래프 그리기의 역전파 그래프(`p.backward()`)와 터미널 텍스트 출력.
- MLX 를 실제 Metal 에서, CuPy 를 실제 GPU 에서 돌려보기 (지금은 Linux CPU 빌드로만 확인).
- 문서 사이트는 나중에.

## 고르지 않은 안

| 안 | 고르지 않은 이유 |
| --- | --- |
| Rust 코어 + Python 앞단 | 두 언어로 나뉘는 게 싫어서. 전부 Python |
| mypy, pyright, pyrefly | 툴체인을 Astral(uv, ruff, ty)로 통일. pyrefly 는 shape 오류를 하나도 못 잡았어요 |
| `ax.dims("B T C")`, `ax.dims("B D=784")` | 문자열이라 이름, 개수, 크기를 아무도 검사 못 해요 |
| `ax.dims(B=None, D=784)`, `ax.dims("B", D=784)` | 크기가 타입이 아니라 값으로 내려가요. 축 = 타입 매개변수로 대체 |
| `class D(Dim, size=784)` 축마다 클래스 | 축마다 한 줄씩 늘어나서 번거로워요 |
| `with ax.sizes({C: 768})`, `GPT2.sized(...)`, `C(768)` | 모델 밖에서 크기를 바꾸는 모양이고, 크기가 값 수준으로 떨어져요 |
| `net.Linear[D, H](784, 256)`, `net.Linear(D, H)` | 같은 정보를 두 번 쓰거나 크기가 값이 돼요 |
| `init="he"` 문자열 | 옵션이 엉뚱한 조합으로 붙어요 (`init="he", std=0.02`). 클래스로 |
| einops 같은 문자열 패턴 | 오타를 못 잡아요. 축 튜플로 쓰는 rearrange |
| `.grad` 에 쌓기 | 상태를 몰래 바꾸고, 비우는 걸 잊으면 조용히 틀려요. 기울기는 반환값 |
| `grad(L, W)` 처럼 값을 미분 | 계산된 값은 상수라 도함수가 0. 미분은 함수에 |
| `deriv`, `D` 라는 이름 | `D` 는 축 이름과 겹치고 ruff N802 에 걸려요. `grad` |
| `with_value`, `loss.grad()`, `f.at(x)` | 수학적으로 어색해요. `value_and_grad` 를 따로 |
| 인자 번호나 `Diff[...]` 표시로 미분 대상 지정 | 모델이 바뀌는 그릇이 되며 객체로 바로 가리킬 수 있게 됐어요 |
| `model.train()` / `model.eval()` 메서드 | 켜고 끄는 줄을 잊기 쉬워요. 컨텍스트 매니저로 |
| 순수 함수 optimizer, `TrainState`, `opt.step(model, grads)` | 상태가 루프에 드러나거나 optimizer 가 모델을 바꿔요. 갱신량만 계산하고 모델이 적용 |
| 넘겨줌(donation) 표시, `donate=False` | 모델이 제자리에서 바뀌며 필요 없어졌어요 |
| 따로 도는 스케줄러 객체 | 부르는 걸 잊으면 lr 이 안 바뀌어요. `lr=` 에 함수 |
| 파라미터를 `Param(..., decay=False)` 로 감싸기 | 감싸기가 하나 더 생겨요. 1차원 기본 제외 + `no_decay=` |
| `@slot` + `@add.impl`, 문자열 연산 레지스트리 | 연산 하나에 고칠 곳이 많거나 시그니처 검사가 빠져요. Op 클래스 + 생성 |
| `differentiable = False` 표시 | 출력 dtype 으로 알 수 있어요 |
| 데이터 모듈 없음 | 루프마다 `from_numpy` 를 쓰게 돼요. 작은 `data.Loader` 하나 |
| AlbumentationsX, imgaug | PyTorch 의존 + AGPL, NumPy 2 에서 import 안 됨. albumentations 2.0.8 |
| 난수 key 를 인자로 넘기기 | 모든 함수에 key 가 따라다녀요. 스코프 시드로 |
| `axon[tools]` 선택 설치 | shape 도구는 필수라 항상 같이 설치 |
| `f >> g`, `3 * block` 합성 연산자 | 읽기 어렵고 얻는 게 적어요 |
| Rust 테스트 러너(karva, rustest, rtest) | 아직 어려요. pytest |
