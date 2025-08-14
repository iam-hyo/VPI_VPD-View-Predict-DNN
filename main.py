# main.py
import pandas as pd
from data.data_loader import fetch_all_data
from features.feature_engineering import preprocess_data, split_and_scale_data
from models.train_model import train_model, evaluate_model

def run_training_pipeline():
    """
    데이터 로딩, 전처리, 모델 학습 및 평가 파이프라인을 실행합니다.
    Shorts와 일반 영상 모델을 분리하여 학습합니다.
    """
    print("🚀 --- 조회수 예측 모델 학습 파이프라인 시작 --- 🚀")

    # 1. 데이터 로딩
    df_videos, df_video_snapshots, df_channel_snapshots = fetch_all_data()
    if df_videos is None:
        print("❌ 데이터 로딩 실패. 파이프라인을 중단합니다.")
        return

    # 2. 데이터 전처리 및 피처 엔지니어링
    df_processed = preprocess_data(df_videos, df_video_snapshots, df_channel_snapshots)
    if df_processed.empty:
        print("❌ 데이터 처리 후 남은 데이터가 없습니다. 파이프라인을 중단합니다.")
        return

    # 3. Shorts와 일반 영상 데이터 분리
    df_long = df_processed[df_processed['is_short'] == False].copy()
    df_shorts = df_processed[df_processed['is_short'] == True].copy()
    
    print(f"\n[📊] 데이터 분리 완료: 일반 영상({len(df_long)}), Shorts({len(df_shorts)})")

    # 모델 학습을 위한 루프
    for model_type, df_data in [('long', df_long), ('short', df_shorts)]:
        if len(df_data) < 100: # 학습하기에 데이터가 너무 적으면 건너뛰기
            print(f"\n[⚠️] {model_type.upper()} 영상 데이터가 너무 적어({len(df_data)}개) 학습을 건너뜁니다.")
            continue

        print(f"\n--- [⚙️] {model_type.upper()} 영상 모델 학습 시작 ---")
        
        # 4. 데이터 분할 및 정규화
        # is_short 컬럼은 모델 입력 피처가 아니므로 제외합니다.
        features_df = df_data.drop(columns=['is_short', 'view_count'])
        target_series = df_data['view_count']
        
        X_train, X_val, X_test, y_train, y_val, y_test = split_and_scale_data(features_df, target_series, model_type)
        
        # 입력 피처 개수 확인
        input_size = X_train.shape[1]

        # 5. 모델 학습
        trained_model = train_model(X_train, y_train, X_val, y_val, input_size=input_size, model_type=model_type)
        
        # 6. 모델 평가
        evaluate_model(trained_model, X_test, y_test)
        
        print(f"--- [✅] {model_type.upper()} 영상 모델 학습 완료 ---")

    print("\n✅ --- 모든 파이프라인 작업이 성공적으로 완료되었습니다. --- ✅")
    print("이제 'api/app.py'를 실행하여 예측 서버를 시작할 수 있습니다.")


if __name__ == '__main__':
    run_training_pipeline()
