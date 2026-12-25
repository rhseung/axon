"""프리미티브 Op 클래스. 하나에 파일 하나. 여기서 tensor.py 의 칸에 끼워요."""

from axon._core import tensor
from axon._core.ops.add import Add

tensor.add.op = Add
