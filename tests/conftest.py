"""把项目根加进 sys.path，让 tests/ 里能直接 import core.*。

项目用命名空间包（core 无 __init__.py），pytest 的 rootdir 推断不一定把根目录
放进 sys.path，所以这里显式加一次。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
