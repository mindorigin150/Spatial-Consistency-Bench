"""保持向后兼容的统一评测入口脚本。

实际逻辑已经迁移到包 ``spatial_eval_toolkit.cli`` 中，这里只是一个薄封装。
"""

from spatial_eval_toolkit.cli import main


if __name__ == "__main__":
    main()
