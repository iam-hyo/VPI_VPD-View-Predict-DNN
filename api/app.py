# api/app.py
from flask import Flask, request, jsonify
import sys
import os

# 프로젝트 루트 경로를 sys.path에 추가하여 다른 모듈을 임포트할 수 있도록 함
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.predict_model import load_prediction_model, predict_view_count

app = Flask(__name__)

# 애플리케이션 시작 시 모델 로드
try:
    model, scaler = load_prediction_model()
except Exception as e:
    print(f"모델 로딩 실패: {e}")
    model, scaler = None, None

@app.route('/')
def index():
    return "<h1>유튜브 조회수 예측 API</h1><p>POST /predict/views 로 요청하세요.</p>"

@app.route('/predict/views', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return jsonify({"error": "모델이 로드되지 않았습니다. 서버 로그를 확인하세요."}), 500

    if not request.is_json:
        return jsonify({"error": "요청 형식이 JSON이 아닙니다."}), 400

    data = request.get_json()
    
    # 필수 필드 확인
    required_fields = ["elapsed_time", "subscriber_count", "like_count"]
    if not all(field in data for field in required_fields):
        return jsonify({"error": f"필수 필드가 누락되었습니다: {required_fields}"}), 400

    try:
        # 입력 데이터 타입 변환
        input_data = {field: float(data[field]) for field in required_fields}
        
        # 예측 수행
        prediction = predict_view_count(model, scaler, input_data)
        
        # 결과 반환
        return jsonify({"predicted_view_count": prediction})

    except (ValueError, TypeError) as e:
        return jsonify({"error": f"입력 데이터 형식이 잘못되었습니다. 모든 값은 숫자여야 합니다. 상세: {e}"}), 400
    except Exception as e:
        # 기타 예외 처리
        print(f"예측 중 에러 발생: {e}")
        return jsonify({"error": "예측 중 서버에서 오류가 발생했습니다."}), 500

if __name__ == '__main__':
    # host='0.0.0.0'으로 설정하여 외부에서도 접속 가능하도록 함
    app.run(host='0.0.0.0', port=5001, debug=True)
