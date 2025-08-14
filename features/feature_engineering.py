# features/feature_engineering.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
from config.settings import SCALER_PATH
import datetime as dt

# features/feature_engineering.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os
from config.settings import SCALER_PATH # 이제는 사용하지 않음

def preprocess_data(df_videos, df_video_snapshots, df_channel_snapshots):
    """
    데이터프레임들을 병합하고 피처를 계산하여 모델 학습에 사용할 데이터를 생성합니다.
    is_short 컬럼을 포함하여 반환합니다.
    """
    print("[🔄] 데이터 전처리 시작...")
    
    # 데이터 타입 변환
    df_videos['published_at'] = pd.to_datetime(df_videos['published_at'])
    df_video_snapshots['collected_at'] = pd.to_datetime(df_video_snapshots['collected_at'], format='ISO8601').dt.floor('s')
    
    # 데이터 병합 df_final
    # ['id', 'video_id', 'collected_at', 'view_count', 'like_count','comment_count', 'subscriber_count', 'published_at', 'channel_id'
    df_final = pd.merge(df_video_snapshots, df_videos[['video_id', 'published_at', 'channel_id', 'is_short']], on='video_id')

    # 피처 계산
    df_final['elapsed_time'] = (df_final['collected_at'] - df_final['published_at']).dt.total_seconds() / 60
    
    # 결측치 처리
    for col in ['like_count', 'comment_count', 'subscriber_count']:
        df_final[col] = df_final[col].fillna(0)
    
    # 피처 및 레이블 선택 (is_short 포함)
    features = ['is_short', 'elapsed_time', 'subscriber_count', 'like_count']
    target = 'view_count'
    
    df_model_input = df_final[features + [target]].copy()
    
    # 숫자형 변환 및 NaN 제거
    for col in df_model_input.columns:
        if col != 'is_short': # is_short는 boolean이므로 제외
            df_model_input[col] = pd.to_numeric(df_model_input[col], errors='coerce')
    df_model_input.dropna(inplace=True)

    print(f"[✅] 데이터 전처리 완료. 최종 데이터 수: {len(df_model_input)}")
    
    return df_model_input

def split_and_scale_data(features_df, target_series, model_type):
    """
    데이터를 학습, 검증, 테스트 세트로 나누고 피처를 정규화합니다.
    model_type에 따라 스케일러를 별도로 저장합니다.
    """
    print(f"[🔄] [{model_type.upper()}] 데이터 분할 및 정규화 시작...")
    
    X = features_df
    y = target_series
    
    # 데이터 분할
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=(0.15/0.85), random_state=42)
    
    print(f"분할 결과: Train({len(X_train)}), Validation({len(X_val)}), Test({len(X_test)})")

    # 데이터 정규화
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # model_type에 맞는 스케일러 저장
    scaler_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    os.makedirs(scaler_dir, exist_ok=True)
    scaler_path = os.path.join(scaler_dir, f'scaler_{model_type}.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"[✅] 데이터 정규화 완료 및 스케일러 저장: {scaler_path}")
    
    return X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test