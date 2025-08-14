# models/mlp_model.py
import torch
import torch.nn as nn

class MLP(nn.Module):
    """
    다층 퍼셉트론 모델 구조 정의
    """
    def __init__(self, input_size, hidden_size1=64, hidden_size2=32):
        super(MLP, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size1),
            nn.ReLU(),
            # nn.Dropout(0.2), # 과적합 방지를 위해 필요시 추가
            nn.Linear(hidden_size1, hidden_size2),
            nn.ReLU(),
            # nn.Dropout(0.2),
            nn.Linear(hidden_size2, 1) # 회귀 문제이므로 최종 출력은 1개, 활성화 함수 없음(Linear)
        )

    def forward(self, x):
        return self.layers(x)

if __name__ == '__main__':
    # 모델 구조 테스트
    input_size = 3 # elapsed_time, subscriber_count, like_count
    model = MLP(input_size=input_size)
    print("--- MLP 모델 구조 ---")
    print(model)
    
    # 임의의 입력으로 테스트
    test_input = torch.randn(10, input_size) # 10개의 샘플
    output = model(test_input)
    print(f"\n테스트 입력 크기: {test_input.shape}")
    print(f"테스트 출력 크기: {output.shape}")
