from ultralytics import YOLO

from ultralytics.models.yolo.detect import COCOTrainer



if __name__ == '__main__':
    model = YOLO("yolo26l.pt")
    model.train(data=r"F:\YOLO\ultralytics\my_test\dataset.yaml", epochs=100, imgsz=640, trainer=COCOTrainer)