"""Lightweight baseline CLI, usable before installing the model runtime."""

import argparse
import json
import sys

from .baseline import export_baseline, import_baseline, verify_archive


def main(argv=None):
    parser = argparse.ArgumentParser(description="MSSF-PP 大作业工程：实际基线的导出、校验与导入")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export-baseline", help="在原 MSSF 环境中导出真实基线")
    export.add_argument("--source", required=True, help="原 MSSF 源码根目录（绝对路径）")
    export.add_argument("--config", required=True, help="实际使用的配置（绝对路径）")
    export.add_argument("--checkpoint", required=True, help="与配置匹配的权重（绝对路径）")
    export.add_argument("--out-dir", required=True, help="尚不存在的输出目录（绝对路径）")
    export.add_argument("--server", action="store_true", help="强制所有产物位于 /data/yangxihao/")
    export.add_argument("--include-checkpoint", action="store_true", help="将权重也打入归档，文件会较大")
    verify = commands.add_parser("verify-baseline", help="只读校验导出归档")
    verify.add_argument("archive")
    intake = commands.add_parser("import-baseline", help="校验后导入快照，供依赖追踪与迁移")
    intake.add_argument("archive")
    intake.add_argument("--destination", required=True)
    intake.add_argument("--server", action="store_true")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command == "export-baseline":
            result = export_baseline(**args)
        elif command == "import-baseline":
            result = import_baseline(args["archive"], args["destination"], args["server"])
        else:
            manifest = verify_archive(args["archive"])
            result = {"verified": True, "source_commit": manifest["source_commit"],
                      "files": len(manifest["files"]), "config_resolved": manifest["config_resolved"],
                      "warnings": manifest.get("warnings", [])}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, RuntimeError, OSError, KeyError, zipfile.BadZipFile) as error:
        print("错误: {}".format(error), file=sys.stderr)
        return 2


import zipfile

if __name__ == "__main__":
    raise SystemExit(main())
