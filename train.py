from ultralytics import YOLO

def train_nail_detector():
    data_config_path = 'data.yaml'
    model_name = 'yolov8n.pt'
    epochs = 100
    img_size = 640
    model = YOLO(model_name)

    print(f"'{model_name}' 모델 / '{data_config_path}' config로 학습을 시작")
    print(f"Epochs: {epochs}, Image size: {img_size}")

    model.train(
        data=data_config_path,
        epochs=epochs,
        imgsz=img_size,
        project='runs/detect',
        name='train_nail_detector'
    )

    print("\n학습 완료")
    print("모델 저장 경로: 'runs/detect/train_nail_detector/weights/best.pt'")

if __name__ == '__main__':
    train_nail_detector()
