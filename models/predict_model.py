# models/predict_model.py
import torch
import numpy as np
import joblib

from models.mlp_model import MLP
from config.settings import MODEL_PATH, SCALER_PATH

def load_prediction_model():
    """
    학습된 모델과 스케일러를 로드합니다.
    """
    try:
        # 모델 구조를 먼저 정의해야 state_dict를 로드할 수 있습니다.
        # 입력 피처 개수는 3개 (elapsed_time, subscriber_count, like_count)
        model = MLP(input_size=3)
        model.load_state_dict(torch.load(MODEL_PATH))
        model.eval()  # 예측 모드로 설정
        
        scaler = joblib.load(SCALER_PATH)
        
        print("[✅] 모델 및 스케일러 로딩 완료.")
        return model, scaler
    except FileNotFoundError:
        print(f"[❌] 모델 파일({MODEL_PATH}) 또는 스케일러 파일({SCALER_PATH})을 찾을 수 없습니다.")
        print("먼저 main.py 또는 train_model.py를 실행하여 모델을 학습시켜주세요.")
        return None, None

def predict_view_count(model, scaler, input_data):
    """
    새로운 입력 데이터에 대해 조회수를 예측합니다.
    
    Args:
        model: 로드된 PyTorch 모델
        scaler: 로드된 StandardScaler
        input_data (dict): 예측에 사용할 피처 값들.
                           예: {"elapsed_time": 3600, "subscriber_count": 500000, "like_count": 12000}
    
    Returns:
        int: 예측된 조회수
    """
    if model is None or scaler is None:
        raise ValueError("모델 또는 스케일러가 로드되지 않았습니다.")

    # 1. 입력 데이터를 DataFrame 형태로 변환
    features = ['elapsed_time', 'subscriber_count', 'like_count']
    input_df = np.array([input_data[feature] for feature in features]).reshape(1, -1)
    
    # 2. 데이터 정규화
    input_scaled = scaler.transform(input_df)
    
    # 3. PyTorch Tensor로 변환
    input_tensor = torch.FloatTensor(input_scaled)
    
    # 4. 예측 수행
    with torch.no_grad():
        predicted_value = model(input_tensor)
        
    return int(predicted_value.item())

if __name__ == '__main__':
    # 스크립트 직접 실행 시 테스트
    loaded_model, loaded_scaler = load_prediction_model()
    
    if loaded_model and loaded_scaler:
        # API 요청 예시와 동일한 데이터
        sample_input = {
            "elapsed_time": 3600, 
            "subscriber_count": 500000, 
            "like_count": 12000
        }
        prediction = predict_view_count(loaded_model, loaded_scaler, sample_input)
        print(f"\n입력 데이터: {sample_input}")
        print(f"예측된 조회수: {prediction:,}")
