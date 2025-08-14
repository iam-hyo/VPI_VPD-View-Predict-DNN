# 유튜브 Video 조회수 Predict DNN : VPD

## 1. 개요
영상 관련 주요 지표들을 입력받아, 특정 시점의 영상 조회수를 예측하는 머신러닝 모델을 개발하고, 이를 API 형태로 제공하는 MVP 프로젝트입니다.

## 2. 프로젝트 구조
- `api/`: 예측을 위한 REST API 서버 (Flask)
- `config/`: 환경 변수 및 설정 관리
- `data/`: 데이터 소스(Supabase)로부터 데이터를 로드하는 스크립트
- `features/`: 원본 데이터를 가공하여 모델 학습용 피처를 생성하는 스크립트
- `models/`: MLP 모델 정의, 학습, 예측 관련 스크립트 및 저장된 모델 파일
- `notebooks/`: 데이터 탐색 및 모델링 실험을 위한 Jupyter Notebook
- `main.py`: 전체 모델 학습 파이프라인을 실행하는 메인 스크립트

## 3. 실행 방법

### 3.1. 환경 설정
1. Python 가상환경을 생성하고 활성화합니다.
   ```bash
   python -m venv venv
   source venv/bin/activate
