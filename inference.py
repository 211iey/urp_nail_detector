import os
import pandas as pd
from ultralytics import YOLO
from glob import glob

def inference_and_save_to_csv():
    model_path = 'runs/detect/train_nail_detector/weights/best.pt'
    image_folder_path = 'data1/photo'
    output_csv_path = 'nail_detection_results.csv'
    
    # 최소 신뢰도 점수 (이 값 이상인 결과만 저장)
    min_confidence = 0.5

    try:
        model = YOLO(model_path)
        print(f"'{model_path}' 모델 불러오기 성공")
    except Exception as e:
        print(f"error: 모델 경로 확인 -> {model_path}")
        print(f"에러 메시지: {e}")
        return

    image_paths = glob(os.path.join(image_folder_path, '*.jpg')) 

    if not image_paths:
        print(f"오류: '{image_folder_path}' 폴더에 이미지 없음")
        return

    print(f"총 {len(image_paths)}개 이미지 추론")

    results_list = []

    for img_path in image_paths:
        results = model(img_path)

        for result in results:
            boxes = result.boxes
            for box in boxes:
                conf = box.conf.item()
                if conf < min_confidence:
                    continue

                cls_id = int(box.cls.item())
                cls_name = model.names[cls_id]
                
                x_min, y_min, x_max, y_max = box.xyxy[0].tolist()

                results_list.append({
                    'filename': os.path.basename(img_path),
                    'x_min': int(x_min),
                    'y_min': int(y_min),
                    'x_max': int(x_max),
                    'y_max': int(y_max),
                    'confidence': conf,
                    'class': cls_name
                })
    
    if not results_list:
        print("저장할 손톱이 없음. 데이터... 처리 다시 할 것")
        return

    df = pd.DataFrame(results_list)
    df.to_csv(output_csv_path, index=False)

    print(f"\n추론 완료")
    print(f"총 {len(df)}개의 손톱을 '{output_csv_path}' 파일에 저장")


if __name__ == '__main__':
    inference_and_save_to_csv()
