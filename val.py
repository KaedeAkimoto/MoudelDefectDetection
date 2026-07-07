from HyperParameters import HyperParameters
from ultralytics import YOLO
import multiprocessing
from collections.abc import Callable
from typing import Any
from argparse import Namespace
import yaml
from pathlib import Path
import glob



def update_control_params(model: YOLO, params: dict):
    """
        加载 checkpoint 时 model.overrides 和 model.model.args 指向同一个 dict, 校验参数会报错.
        在设置控制参数前断开引用， model.overrides 复制为新 dict, 不会进入 trainer 的参数校验.
    """
    if model.overrides is model.model.args:
        model.overrides = dict(model.overrides)

    for k, v in params.items():
        model.model.args[k] = v


def get_val_images(data_yaml: str) -> list[str]:
    """从数据集配置中获取验证集所有图片路径."""
    with open(data_yaml, encoding='utf-8') as f:
        data_cfg = yaml.safe_load(f)
    base = Path(data_cfg.get('path', ''))
    val_rel = data_cfg.get('val', 'val/images')
    val_dir = base / val_rel
    if not val_dir.exists():
        val_dir = Path(val_rel)
    exts = ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.webp')
    images = []
    for ext in exts:
        images.extend(glob.glob(str(val_dir / ext)))
    return sorted(images)


def val(
        val_model: Namespace,
        controls: Callable[[YOLO, dict], Any] = lambda model, params: None,
        load_weight: bool = False,
        save_predictions: bool = True,
    ) -> dict[str, Any]:
    """验证模型并输出预测图像.

    Args:
        val_model: HyperParameters 中的方案配置（需含 model, load_weight, control_params 等）
        controls: 控制参数回调函数
        load_weight: 是否从 checkpoint 加载权重
        save_predictions: 是否保存预测结果图像
    """
    assert val_model.model is not None, "model is None"

    model = None
    if load_weight:
        assert val_model.load_weight is not None, "load_weight is None"
        model = YOLO(val_model.load_weight)
    else:
        model = YOLO(val_model.model)

    assert model is not None, "model is None"

    val_params = val_model.__dict__
    if hasattr(val_model, 'control_params') and val_model.control_params is not None:
        controls(model, val_model.control_params)
    multiprocessing.freeze_support()
    data_yaml = val_params.get('data', 'DefectDetection.yaml')
    project = val_params.get('project', 'runs/val')
    name = val_params.get('name', 'val')
    save_dir = Path(project) / name

    val_params.pop('control_params', None)
    val_params.pop('load_weight', None)
    val_params.pop("model", None)
    print(f"Val params: {val_params}")

    # 在验证集上评估
    results = model.val(
        **val_params,
    )

    if hasattr(results, 'results_dict') and results.results_dict:
        print("\n验证指标:")
        for key, value in results.results_dict.items():
            print(f"  {key}: {value:.4f}")

    # 在验证集上预测并保存图像
    if save_predictions:
        val_images = get_val_images(data_yaml)
        if val_images:
            predict_dir = save_dir / 'predictions'
            print(f"\n验证集共 {len(val_images)} 张图片，预测结果保存至: {predict_dir}")
            model.predict(
                source=val_images,
                save=True,
                project=str(save_dir),
                name='predictions',
                exist_ok=True,
                imgsz=val_params.get('imgsz', 640),
                device=val_params.get('device', 0),
                workers=val_params.get('workers', 0),
            )
            print(f"预测图像已保存至: {predict_dir}")
        else:
            print(f"警告: 未找到验证集图片 (路径: {data_yaml})")

    return results


def main():

    plan = HyperParameters._13v1_RUN
    plan.load_weight = plan.project + "/train3/weights/best.pt"
    plan.device = "cuda"
    plan.batch = 16  # 验证时减小 batch 避免 OOM

    val(plan, controls=update_control_params, load_weight=True, save_predictions=True)


if __name__ == '__main__':
    main()
