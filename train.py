from HyperParameters import HyperParameters
from collections.abc import Callable
from typing import Any, Annotated
from argparse import Namespace



yolo_result_set = Annotated[Any, "results of model.train/model.val"]
results_tuple = Annotated[tuple[yolo_result_set, yolo_result_set], "(model.train, model.val)"]


def update_control_params(model, params: dict): 
    """
        加载 checkpoint 时 model.overrides 和 model.model.args 指向同一个 dict, 校验参数会报错.
        在设置控制参数前断开引用， model.overrides 复制为新 dict, 不会进入 trainer 的参数校验.
    """
    if model.overrides is model.model.args:
        model.overrides = dict(model.overrides)

    for k, v in params.items():
        model.model.args[k] = v

def export_model(model, results: results_tuple, fmt: str = 'onnx') -> results_tuple:
    model.export(format=fmt, opset=18)
    return results


def train(
        train_model: Namespace, 
        controls: Callable[[Any, dict], Any] = lambda model, params: None, 
        load_weight: bool = False,
        after_train: Callable[[Any, results_tuple], Any] = export_model
    ) -> results_tuple | Any:


    import multiprocessing
    import os
    if os.name == "nt": multiprocessing.freeze_support() # Windows only

    from ultralytics import YOLO
    
    assert train_model.model is not None, "train_model is None"
    
    model = None
    if load_weight:
        assert train_model.load_weight is not None, "load_weight is None"
        model = YOLO(train_model.load_weight)
    else:
        model = YOLO(train_model.model)

    assert model is not None, "model is None"

    train_params = train_model.__dict__
    if hasattr(train_model, 'control_params') and train_model.control_params is not None:
        controls(model, train_model.control_params)
    
    train_params.pop('control_params', None)
    train_params.pop('load_weight', None)
    train_params.pop("model", None)
    print(train_params)
    train_results = model.train(
        **train_params,
    )
    val_results = model.val()
    results = (train_results, val_results)
    rtv = results
    try:
        rtv = after_train(model, results)

    except Exception as e:
        print("after_train failed")
        print(repr(e))

    finally:
        return rtv


def main():

    train(HyperParameters._TEST_RUN, controls=update_control_params)



if __name__ == '__main__':
    main()
