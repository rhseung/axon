# axon 설계

공개 API 모양, 구현 순서, 코드만 봐서는 이유를 알 수 없는 큰 결정만 적어요. 이 셋이 바뀔 때만 코드와 같은 커밋으로 고쳐요.

목표는 자동미분, Tensor, shape 검사, optimizer 를 직접 만들며 프레임워크 속을 이해하고, 그 위에서 비전, LLM, 생성 모델, 강화학습 모델을 구현하는 거예요. 배열 커널(행렬곱, exp, 합)만 NumPy, MLX, CuPy 를 써요. 코어의 통과 기준은 MNIST 98%, LLM 의 최종 확인은 GPT-2 124M 공개 가중치로 출력 맞추기예요.

## 전체 예제

```python
import axon as ax
from axon import Tensor, data, f32, i64, net, optim
from axon.net import init


class MLP[D, H, K](ax.Fn):  # [] 는 shape
    def __init__(self, *, p: float = 0.1) -> None:  # () 는 설정
        self.fc1 = net.Linear[D, H]()
        self.act = net.ReLU()
        self.drop = net.Dropout(p)
        self.fc2 = net.Linear[H, K](init=init.Xavier())

    def forward[B](self, x: Tensor[f32, B, D]) -> Tensor[f32, B, K]:  # B 는 호출마다
        return self.fc2(self.drop(self.act(self.fc1(x))))


train = data.Loader(x_train, y_train, dtypes=(f32, i64), batch=128, shuffle=True)

with ax.seed(42):
    model = MLP[784, 256, 10]()
loss_fn = net.CrossEntropy()
vg = ax.value_and_grad(lambda m, x, y: loss_fn(m(x), y), model)
opt = optim.AdamW(lr=optim.sched.warmup_cosine(1e-3, warmup=500, total=4680), wd=0.01, clip=1.0)

for epoch in range(10):
    with model.train():
        for x, y in train:
            loss, grads = vg(model, x, y)
            model.update(opt(grads, model))

ax.save("mnist.safetensors", model=model, opt=opt)
```

축 계산은 기본값으로 써요.

```python
class Attention[C, N, K = C // N](ax.Fn):
    def __init__(self) -> None:
        self.q, self.k, self.v = net.Linear[C, C](), net.Linear[C, C](), net.Linear[C, C]()
        self.o = net.Linear[C, C]()

    def forward[B, T, S = T](self, x: Tensor[f32, B, T, C]) -> Tensor[f32, B, T, C]:
        q: Tensor[f32, B, N, T, K] = self.q(x).reshape(B, T, N, K).transpose(T, N)
        k: Tensor[f32, B, N, S, K] = self.k(x).reshape(B, S, N, K).transpose(S, N)
        v: Tensor[f32, B, N, S, K] = self.v(x).reshape(B, S, N, K).transpose(S, N)
        att = (q @ k.transpose(S, K) / K**0.5).softmax(S)  # (B, N, T, S)
        y: Tensor[f32, B, T, C] = (att @ v).transpose(N, T).reshape(B, T, C)
        return self.o(y)
```

## 축과 shape

```python
Attention[768, 12]()  # Attention[C=768, N=12, K=64]
x.shape  # (B=32, T=32, C=768)
x.sum(T), x.sum(-1)  # 이름이나 위치로
Tensor.from_numpy(a, f32).shape  # (32, 784), 이름은 Fn 에 들어갈 때 붙어요
```

- **축은 타입 매개변수예요.** 크기가 값이 아니라 타입에 있어야 ty 와 `ax check` 가 볼 수 있어요.
- **힌트에는 축 이름만 써요.** 계산은 기본값으로: `forward[B, T, U = 2 * T]`. 호출 축은 부르기 전에 크기가 없어서예요.
- **텐서가 축 이름을 들고 다녀요.** 중간값에는 힌트가 없어서, `x.sum(T)` 가 T 의 위치를 찾으려면 텐서가 알아야 해요.
- **축은 이름으로 비교해요.** 크기가 같아도 이름이 다르면 오류예요 (`Linear[C=16, C=16]` 에 `F=16` 축). 이름 없는 축은 크기만 봐요.
- **broadcasting 도 이름으로.** 오른쪽 끝부터 맞추고, 빈 자리와 이름 없는 1 만 늘어나요. 이름 있는 축은 `T=1` 이어도 안 늘어나요.
- **같은 이름이 두 번 있어도 돼요.** `Linear[C, C]` 의 가중치가 `(C, C)` 예요. 그 이름으로 축을 고를 때만 오류예요. 크기가 같은 다른 축은 `S = T` 로 이름을 나눠요.
- **`ax server` 는 ty server 앞에 서요.** ty 는 `C // N` 과 `x.sum(T)` 의 shape 를 못 읽어요. 그래서 축 계산 자리의 ty 오류를 거르고 Tensor 의 hint 와 hover 만 바꿔요. 나머지는 ty 답 그대로예요. `ax check` 도 같은 규칙이고 CI 는 이것만 돌려요.
- **shape 추론은 실제 연산을 작은 텐서로 불러서 해요.** 실행할 때와 규칙이 하나라서, 새 프리미티브에 추론 규칙을 따로 쓰지 않아요. 모르는 곳은 조용히 넘어가요.

아직 안 만든 shape 도구: code action, `rearrange(x, (B, T, (N, K)), (B, N, T, K))`, 범위 제약 `require(T <= 1024)`, 레이어별 shape·메모리·FLOPs 미리보기, backward shape 검사.

## dtype

```python
x + 1.0  # Tensor[f32, ...]  Python 숫자는 텐서 dtype 을 따라요
x * (x > 0)  # Tensor[f32, ...]  bool 은 숫자 쪽 dtype
(x > 0).sum(K)  # Tensor[i64, B]
i / i  # f32
i.astype(f32) + x  # i64 + f32 는 오류
```

- **목록.** `bool i32 i64 f16 bf16 f32 f64`. 묶음은 `integer`(정수), `floating`(실수). 내장 `bool` 을 가리지 않게 `ax.bool` 로 써요. 타입 자리에 쓰려고 dtype 은 클래스예요.
- **항상 명시해요.** 백엔드 기본값(NumPy f64, MLX f32)이 끼어들지 않게요.
- **승격은 둘 다 담는 가장 작은 dtype 이에요.** 최소 상계라서 섞는 순서와 상관없어요. 그래서 `f16 + bf16` 은 `f32` 이고, 정수와 실수는 만나는 곳이 없어 오류예요.
- **Metal 에서 `f64` 는 오류예요.** 몰래 CPU 로 돌리지 않아요.

## Tensor

```python
x @ W + b, -x, x**2, x > 0  # 비교는 원소별 bool 마스크
x.equal(y), x.allclose(y)  # 전체 비교 -> bool
x.exp(), x.log(), x.sqrt(), x.tanh(), x.softmax(K)
x.sum(K), x.mean(K), x.max(K, keep=True), x.var(K), x.argmax(K)
x.reshape(B, T, N, K), x.transpose(T, N), a.concat(b, T), x.split(C, (C1, C2))
emb.take(idx, V), x.where(cond, other), x.detach(), x.astype(f16)
Tensor.from_numpy(a, f32), t.to_numpy(), Tensor.from_list([[1, 2]], i64), t.to_list(), t.item()
```

- **불변이에요.** `+=` 는 막아요.
- **NumPy 배열과 바로 섞으면 오류예요.** 조용히 바꾸면 dtype 과 장치를 놓쳐요.
- **프리미티브는 `_core/ops/` 의 Op 클래스만 손으로 써요.** 연산 칸, Tensor 메서드, 타입 probe 는 `scripts/gen_prims.py` 가 만들어요.

## 자동미분

```python
loss, grads = ax.value_and_grad(f, model)(model, x, y)  # grads 는 model 과 같은 모양
gW = ax.grad(f, W)(W, x)
gW, gb = ax.grad(h, (W, b))(W, b, x)
gx, gy = ax.grad(g)(x, y)  # 대상을 생략하면 모든 입력
d2 = ax.grad(ax.grad(f, W), W)(W, x)
loss.plot(highlight=(W,)).save("mlp.svg")  # 연산 그래프, Graphviz
```

- **값이 아니라 함수를 미분해요.** 계산이 끝난 값은 상수예요.
- **대상은 호출 인자에 있어야 해요.** 인자에 없는 건 상수라서, 기울기 0 대신 오류를 내요.
- **기록은 `grad` 안에서만 해요.** 그래서 `no_grad` 가 필요 없어요.
- **기울기는 반환값이에요.** `.grad` 에 쌓지 않아요.
- **broadcast 로 늘어난 축은 엔진이 한 곳에서 합쳐요.** 연산마다 쓰지 않아요.
- **고계 미분을 열어 둬요.** backward 는 Tensor 연산으로 쓰고, 추적 표시에 grad 층 번호를 둬요.

**backward 규칙** (Op 와 Fn 이 같아요)

- 안 쓰면 안쪽 연산으로 미분하고, 쓰면 그 호출이 노드 하나가 돼요.
- forward 인자 순서대로 기울기 하나씩을 튜플로 돌려줘요. 상수 자리는 `None`.
- 상수는 bool·정수 dtype, `x.detach()`, 미분 대상과 이어지지 않은 값이에요.
- 파라미터가 있는 레이어는 계산을 W, b 도 인자로 받는 Fn 으로 빼요. 그래야 "인자마다 기울기 하나" 가 그대로예요.

```python
class Affine(ax.Fn):
    def forward[B, I, O](
        self, x: Tensor[f32, B, I], W: Tensor[f32, I, O], b: Tensor[f32, O]
    ) -> Tensor[f32, B, O]:
        self.x, self.W = x, W
        return x @ W + b

    def backward[B, I, O](
        self, g: Tensor[f32, B, O]
    ) -> tuple[Tensor[f32, B, I], Tensor[f32, I, O], Tensor[f32, O]]:
        return g @ self.W.transpose(I, O), self.x.transpose(B, I) @ g, g.sum(B)


class Linear[I, O](ax.Fn):
    def forward[B](self, x: Tensor[f32, B, I]) -> Tensor[f32, B, O]:
        return self.affine(x, self.W, self.b)
```

직접 쓴 backward 는 `ax.testing.check_grad(Affine(), shapes=[(B, I), (I, O), (O,)])` 로 수치 미분과 비교해요.

## Fn

```python
model.fc1.W  # 파라미터는 속성
model.update(opt(grads, model))
ema = model.copy()
with model.train():  # 밖은 평가 모드
    ...
print(model)  # 파라미터 트리, shape, 메모리
y, acts = model.inspect(x)  # 모든 Fn 호출의 입출력
acts[model.fc1].out  # 키는 Fn 객체
acts.calls(rnn.cell)[3].out  # 여러 번 불린 Fn
```

- **모델은 바뀌고 텐서는 안 바뀌어요.** 모델은 텐서를 담는 그릇이에요.
- **켜고 끄는 메서드는 없어요.** 되돌리는 줄을 잊지 않게, 환경이 다른 구간은 컨텍스트 매니저예요.
- **파라미터 경로(`"blocks.0.attn.q.W"`)는 하나예요.** 기울기, 갱신량, 체크포인트가 같은 키를 써요.
- **`inspect` 로 중간값을 보려면 `net.Identity()` 를 끼워요.** Fn 출력만 기록돼서예요.

## net 과 init

| 종류 | 클래스 |
| --- | --- |
| 선형 | `Linear[I, O](*, init=He(), bias=True, bias_init=Zeros())`, `Embedding[V, C]` |
| 활성화 | `ReLU`, `GELU`, `Tanh`, `Sigmoid`, `Softmax` |
| 정규화·기타 | `LayerNorm[C]`, `RMSNorm[C]`, `Dropout(p)`, `Identity` |
| 손실 | `CrossEntropy`, `MSE` |
| `net.init` | `He(gain=sqrt(2), fan="in", dist="normal")`, `Xavier(gain=1.0, dist="normal")`, `Normal(mean=0.0, std=0.02, truncate=None)`, `Zeros`, `Ones`, `Orthogonal(gain=1.0)` |

직접 만드는 초기화는 `Init` 을 상속해 `__call__(shape, *, fan_in, fan_out, dtype)` 를 써요.

## optim

```python
opt = optim.AdamW(lr=3e-4, wd=0.1, no_decay=(model.tok,), clip=1.0)  # lr 은 숫자나 step -> lr
model.update(opt(grads, model))  # decay 에 파라미터가 필요해서 model 도 받아요
model.update(optim.SGD(lr=0.1)(grads))
opt.lr_now, opt.grad_norm
opt.init(model)  # 체크포인트를 먼저 불러올 때만
```

- **목록.** `SGD`, `Adam`, `AdamW`, `sched.constant`, `sched.linear`, `sched.warmup_cosine`.
- **optimizer 는 갱신량만 계산하고 모델이 적용해요.** optimizer 가 모델을 몰래 바꾸지 않아요.
- **1차원 텐서(bias, norm)는 기본으로 decay 에서 빠져요.**
- **`Grads[MLP]` -> `Updates[MLP]` 로 타입이 이어져요.** 다른 모델의 기울기는 ty 오류예요.
- **`model.update` 는 끝에서 `backend.compute` 를 불러요.** 안 부르면 MLX 가 스텝마다 미룬 계산과 배치를 쌓아요 (468 스텝에 179 MB). EMA 처럼 파라미터 계산에 안 쓰이는 값은 따로 계산해야 해요.
- **갱신은 옛 파라미터 버퍼에 써요.** 16 MB 모델에서 추가 메모리가 36 MB 에서 0 이 돼요.

## data

```python
data.Loader(
    x_train,
    y_train,  # NumPy 배열이나 .to_numpy() 가 있는 열
    dtypes=(f32, i64),
    batch=128,
    shuffle=True,  # 또는 weights=w, samples=n
    drop_last=True,
    transform=f,  # 샘플마다
    collate=g,  # 배치마다
    prefetch=2,
)
```

다운로드, 전처리, 증강은 밖의 도구(HF datasets, Polars, albumentations 2.0.8)가 해요. axon 은 배열을 배치 텐서로 바꾸기만 해요.

## 난수와 체크포인트

```python
with ax.seed(42):  # 이 구간만 다른 난수 상태
    model = MLP[784, 256, 10]()

ax.save("ckpt.safetensors", model=model, opt=opt, step=step)  # 넘긴 것만 저장
ax.load("ckpt.safetensors", model=model, opt=opt)
```

- **난수 key 를 인자로 넘기지 않아요.** 모든 함수에 key 가 따라다녀서예요.
- **백엔드에는 (시드, 꺼낸 횟수)를 섞은 key 하나를 넘겨요.** `Philox(counter=횟수)` 는 앞 난수와 겹쳐요.
- **체크포인트가 모델과 다르면 오류예요.** 빠진 경로와 다른 shape 를 알려주고, dtype 도 조용히 바꾸지 않아요.
- **형식은 safetensors, 코드는 직접 써요.** 공식 패키지는 대조 테스트에만 써요. HF GPT-2 가중치를 변환 표 하나로 읽는 게 목표예요.

## 백엔드

계산은 Array API 표준(`backend.xp`) 한 벌이고, 백엔드 파일에는 표준 밖 차이만 둬요. NumPy 가 기준이고 MLX, CuPy 순서예요.

## 공개 이름

| import | 이름 |
| --- | --- |
| `axon` | `Tensor`, `Fn`, `Shape`, `DType`, `integer`, `floating` 과 dtype, `grad`, `value_and_grad`, `seed`, `save`, `load` |
| `axon.net` | 레이어, 활성화, 손실, `net.init` |
| `axon.optim` | `SGD`, `Adam`, `AdamW`, `optim.sched` |
| `axon.data` | `Loader` |
| `axon.testing` | `check_grad` |

## 구현 순서

1. [x] Tensor, dtype, 축 코어
2. [x] Fn 호출과 `Add`, `gen_prims.py`
3. [x] shape 추론, `ax check`, `ax server`
4. [x] 1단계 프리미티브: add, sub, mul, div, neg, matmul, 비교 6개, exp, log, sum, max, mean, argmax, astype, detach, where, cross_entropy
5. [ ] 자동미분 엔진, `check_grad`
6. [ ] Fn 나머지: 파라미터 트리, `update`, `train`, `copy`, `print`, `inspect`
7. [ ] net 과 init: Linear, ReLU, Dropout, CrossEntropy, Identity, 초기화 전부
8. [ ] optim, `data.Loader`, `ax.seed`
9. [ ] MNIST 98%
10. [ ] save / load
11. [ ] shape 도구 마무리
12. [ ] MLX 를 Metal 에서 테스트
13. [ ] 2단계 프리미티브와 GPT
    - [x] pow, sqrt, tanh, reshape, transpose, var, softmax, take, concat, split
    - [ ] Embedding, LayerNorm, GELU, 고계 미분

## 열린 항목

- 클래스 밖에서 축 이름 쓰기: `data.Loader`, 모듈 수준 함수
- 텐서 생성 함수: `zeros`, `ones`, `arange`, 하삼각 마스크 (위치 임베딩과 causal mask 에 필요)
- shape 가 일반화된 forward 의 `inspect` 결과 타입
- `Tensor | None`, `tuple[Tensor[...], ...]` 힌트 검사
- Fn 기능: freeze, 가중치 공유, replace, 장치·dtype 이동, recompute, compile
- 체크포인트에 난수 상태 넣기
- `data.Loader` 의 멀티프로세스, 복사 없는 경로, 메모리보다 큰 데이터
- 백엔드와 장치 고르기, 사용자 백엔드 등록
- 옛 버퍼에 쓰는 갱신과 텐서 불변의 충돌: `W0 = model.W` 를 들고 있으면 `W0` 도 바뀌어요
- MLX 의 `take` 는 범위를 벗어난 번호를 못 잡아요
- mixed precision, 기울기 누적
- 역전파 그래프 그리기, 터미널 출력

## 고르지 않은 안

| 안 | 이유 |
| --- | --- |
| Rust 코어 | 두 언어로 나뉘어요 |
| mypy, pyright, pyrefly | 툴체인을 uv, ruff, ty 로 통일 |
| `ax.dims("B D=784")`, `init="he"`, einops 패턴 | 문자열은 검사할 수 없어요 |
| `Linear(784, 256)`, `ax.sizes(...)`, `GPT2.sized(...)` | 크기가 타입에서 값으로 내려가요 |
| 축마다 `class D(Dim)` | 축마다 한 줄씩 늘어요 |
| 인자 번호나 `Diff[...]` 로 미분 대상 지정 | 모델 객체로 바로 가리킬 수 있어요 |
| `with_value`, `loss.grad()`, `f.at(x)`, `deriv` | 수학적으로 어색하거나 축 이름 `D` 와 겹쳐요 |
| `opt.step(model, grads)`, `TrainState` | optimizer 가 모델을 바꾸거나 상태가 루프에 드러나요 |
| 스케줄러 객체 | 부르는 걸 잊으면 lr 이 안 바뀌어요 |
| `Param(..., decay=False)` | 감싸기가 하나 더 생겨요. `no_decay=` 로 충분해요 |
| `f >> g`, `3 * block` | 읽기 어렵고 얻는 게 적어요 |
| AlbumentationsX | PyTorch 의존, AGPL |
| `axon[tools]` 선택 설치 | shape 도구는 필수예요 |
