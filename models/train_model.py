# models/train_model.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import os

from models.mlp_model import MLP
from config.settings import MODEL_PATH # 이제는 사용하지 않음

def train_model(X_train, y_train, X_val, y_val, input_size, model_type, epochs=50, batch_size=32, learning_rate=0.001):
    """
    MLP 모델을 학습하고 검증합니다.
    model_type에 따라 모델을 별도로 저장합니다.
    """
    print(f"[🔄] [{model_type.upper()}] 모델 학습 시작...")
    
    # PyTorch Tensor로 변환
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train.values).view(-1, 1)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val.values).view(-1, 1)

    # DataLoader 생성
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)

    # 모델, 손실 함수, 옵티마이저 정의
    model = MLP(input_size=input_size)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 모델 학습 루프
    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        # 검증 세트로 평가
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor)
            y_val_pred = val_outputs.numpy()
            mae = mean_absolute_error(y_val.values, y_val_pred)
            rmse = np.sqrt(mean_squared_error(y_val.values, y_val_pred))

        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {loss.item():.4f}, Val Loss: {val_loss.item():.4f}, Val MAE: {mae:.2f}, Val RMSE: {rmse:.2f}')

    # model_type에 맞는 모델 저장
    model_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, f'mlp_model_{model_type}.pkl')
    torch.save(model.state_dict(), model_path)
    print(f"[✅] 모델 학습 완료 및 저장: {model_path}")
    
    return model

def evaluate_model(model, X_test, y_test):
    """
    테스트 세트로 최종 모델 성능을 평가합니다.
    """
    print("\n[🔄] 최종 모델 평가 시작 (Test Set)...")
    
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.FloatTensor(y_test.values).view(-1, 1)
    
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_tensor)
        test_loss = nn.MSELoss()(test_outputs, y_test_tensor)
        y_test_pred = test_outputs.numpy()
        mae = mean_absolute_error(y_test.values, y_test_pred)
        rmse = np.sqrt(mean_squared_error(y_test.values, y_test_pred))
        
        print(f"테스트 결과 -> Loss: {test_loss.item():.4f}, MAE: {mae:.2f}, RMSE: {rmse:.2f}")
    
    return mae, rmse
