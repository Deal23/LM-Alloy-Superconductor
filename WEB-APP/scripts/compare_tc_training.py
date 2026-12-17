"""Compare standard vs. automatically selected ET on the same frozen composition holdout."""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description="在临时目录比较两次 ET 训练，不读写工作台模型库。")
    parser.add_argument("--trees", type=int, default=300, help="两组最终模型使用相同树数（默认 300）")
    args = parser.parse_args()
    if not 10 <= args.trees <= 2000:
        parser.error("--trees 须在 10 至 2000 之间")

    import numpy as np
    import sklearn
    from app.services.models import ModelService
    from app.services.training import TrainingService

    path = ROOT / "data" / "superconductors.csv"
    report = {"dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "sklearn": sklearn.__version__, "trees": args.trees, "runs": {}}
    train_digest = None
    with tempfile.TemporaryDirectory(prefix="lmsc-tc-compare-") as scratch:
        for name, tune in (("standard", False), ("auto", True)):
            start = perf_counter()
            ok, info = TrainingService.train(project_root=scratch, data_path=str(path), model_type="ET",
                                             n_estimators=args.trees, validation_mode="composition", auto_tune=tune)
            if not ok:
                raise SystemExit(info["error"])
            # Equal row/group counts alone do not establish that the held-out compositions are the same.
            ref = ModelService.active()["model"].lmsc_training_compositions_
            digest = hashlib.sha256(np.ascontiguousarray(ref, dtype="<f8").tobytes()).hexdigest()
            if train_digest is not None and digest != train_digest:
                raise SystemExit("两次拟合的配比不同，不能直接比较。")
            train_digest = digest
            report["runs"][name] = {k: info[k] for k in ("n_samples_train", "n_samples_test", "validation", "tuning", "metrics")}
            report["runs"][name]["seconds_including_save"] = round(perf_counter() - start, 2)
    report["training_compositions_sha256"] = train_digest
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
