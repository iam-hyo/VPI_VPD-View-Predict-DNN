# data/data_loader.py
import pandas as pd
from config.settings import supabase_client
import time

def fetch_all_rows_paginated(table_name: str) -> pd.DataFrame:
    """
    Supabase 테이블에서 페이지네이션을 통해 모든 행을 가져옵니다.
    
    Args:
        table_name: 데이터를 가져올 테이블 이름
    
    Returns:
        Pandas DataFrame
    """
    PAGE_SIZE = 1000
    all_data = []
    current_page = 0
    
    print(f"[🔄] '{table_name}' 테이블 데이터 로딩 중...")
    
    while True:
        start_index = current_page * PAGE_SIZE
        end_index = start_index + PAGE_SIZE - 1
        
        try:
            response = supabase_client.table(table_name).select('*', count='exact').range(start_index, end_index).execute()
            
            # API 응답에서 데이터와 전체 개수 추출
            data = response.data
            total_count = response.count

            if not data:
                break
            
            all_data.extend(data)
            
            # 진행 상황 표시
            print(f"\r   ... {len(all_data)} / {total_count} 행 로드 완료", end="")

            if len(data) < PAGE_SIZE:
                break
                
            current_page += 1
            time.sleep(0.1) # API 서버 부하를 줄이기 위한 약간의 딜레이

        except Exception as e:
            print(f"\n[❌] '{table_name}' 테이블 로딩 중 에러 발생: {e}")
            # 부분적으로라도 로드된 데이터가 있으면 반환
            break
            
    print(f"\n[✅] '{table_name}' 테이블 로딩 완료. 총 {len(all_data)} 행.")
    return pd.DataFrame(all_data)


def fetch_all_data():
    """
    Supabase에서 videos, video_snapshots, channel_snapshots 테이블의 모든 데이터를 가져와 반환합니다.
    """
    print("\n--- [🚀] Supabase 전체 데이터 로딩 시작 ---")
    
    df_videos = fetch_all_rows_paginated('videos')
    df_video_snapshots = fetch_all_rows_paginated('video_snapshots')
    df_channel_snapshots = fetch_all_rows_paginated('channel_snapshots')
    
    if df_videos.empty or df_video_snapshots.empty or df_channel_snapshots.empty:
        print("[⚠️] 하나 이상의 테이블에서 데이터를 가져오지 못했습니다.")
        return None, None, None

    print("\n--- [✅] Supabase 전체 데이터 로딩 성공 ---")
    return df_videos, df_video_snapshots, df_channel_snapshots


if __name__ == '__main__':
    # 스크립트 직접 실행 시 테스트
    fetch_all_data()
