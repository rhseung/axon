"""가중치 초기화 클래스. 하나에 파일 하나.

레이어가 `init=` 으로 받아요: `net.Linear[D, H](init=init.Xavier())`.
fan_in, fan_out 은 레이어가 계산해서 넘겨줘요
(Linear 는 입력·출력 크기, Conv 는 채널 수 * 커널 넓이).
난수는 전역 RNG 를 써서 `with ax.seed(0):` 안에서 같은 값이 나와요.

아직 구현 전이에요. 같이 써요.
"""
