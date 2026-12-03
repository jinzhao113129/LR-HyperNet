"""跨空间注意力独立组件快测，默认batch4/累积8/增强3/EMA.999，先打印不训练。"""
from launch_common import entry


if __name__ == '__main__':
    entry('quick')
