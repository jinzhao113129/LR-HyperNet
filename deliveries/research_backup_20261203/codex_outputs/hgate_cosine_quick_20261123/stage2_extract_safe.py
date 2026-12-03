"""在独立快照上注入严格骨干恢复，再调用已有特征提取入口。"""
import importlib.util
import sys

from launch_common import BUNDLE
from stage2_backbone import load_backbone


def main() -> None:
    """保持已有提取逻辑与split种子，只修复本包的组件恢复路径。"""
    sys.path.insert(0, str(BUNDLE/'stage2'))
    path = BUNDLE/'stage2/stage2_extract_features.py'
    spec = importlib.util.spec_from_file_location('packet_stage2_extract', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.load_backbone = load_backbone
    module.main()


if __name__ == '__main__':
    main()
