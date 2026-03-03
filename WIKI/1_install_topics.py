import json
import re
import argparse
import os
from tqdm import tqdm
from datasets import load_dataset
from data.topic_config import TOPIC_CONFIG

# ==========================================
# 1. 설정 (Configuration)
# ==========================================
TARGET_COUNT = 200        
# OUTPUT_FILE will be determined by arguments
ASSIGNED_TOPIC_GROUP_SIZE = 20 

# 임계값 및 분석 범위 설정
MIN_CONTENT_LENGTH = 3000   # 최소 본문 길이 (너무 짧으면 RAG용으로 부적합)
ANALYSIS_CHAR_LIMIT = 6000 # 점수 계산을 위해 스캔할 본문 길이 (속도 최적화)
SAVE_CHAR_LIMIT = 6000     # 파일에 저장할 본문 길이 (RAG 컨텍스트 확보용)
MIN_SCORE_THRESHOLD = 3    # 본문에 3번 이상 등장하거나, 제목에 있으면 통과

# 상태 추적
topic_counters = {topic_id: 0 for topic_id in TOPIC_CONFIG.keys()}
total_target = len(TOPIC_CONFIG) * TARGET_COUNT

# 정규식 컴파일 (최적화)
topic_regex_map = {}
for t_id, config in TOPIC_CONFIG.items():
    # \b로 단어 경계 지정, 대소문자 무시
    patterns = [r'\b' + re.escape(k) + r'\b' for k in config['keywords']]
    topic_regex_map[t_id] = re.compile('|'.join(patterns), re.IGNORECASE)

# ==========================================
# 2. 유틸리티 함수 (개선됨)
# ==========================================
def get_clean_content(text):
    """
    Hugging Face 데이터셋은 이미 텍스트가 추출되어 있으므로 
    과도한 라인 필터링보다는 공백 정리 위주로 처리합니다.
    """
    if not text: return ""
    
    # 불필요한 공백 및 개행 정리
    text = re.sub(r'\n+', '\n', text).strip()
    
    # 제어 문자 제거 (JSON 호환성 확보, \n 제외)
    text = re.sub(r'[\x00-\x09\x0b\x0c\x0e-\x1f\x7f]', '', text)
    
    # 데이터셋 아티팩트 제거 (반점 반복 등)
    text = re.sub(r'(?:,\s*){2,}', ', ', text)
    
    # 위키백과 특유의 'See also', 'References', 'External links' 이후 삭제
    # (RAG 검색 시 노이즈가 될 수 있음)
    footer_markers = ["See also", "References", "External links", "Further reading"]
    for marker in footer_markers:
        idx = text.rfind(f"\n{marker}")
        if idx != -1:
            text = text[:idx]
            
    return text

def is_noise_document(title, content):
    """노이즈 필터링 강화"""
    title_lower = title.lower()
    
    # 메타 데이터 성격의 문서 제거
    if any(x in title_lower for x in ["(disambiguation)", "list of", "timeline of", "index of"]):
        return True
    
    # 내용이 너무 적거나 'redirect' 류의 문서 제거
    if len(content) < MIN_CONTENT_LENGTH:
        return True
        
    return False

def is_valid_end_segment(text):
    """
    텍스트가 깔끔하게 끝나는지 검증하는 헬퍼 함수
    1. 문장 부호로 끝나는지
    2. 불완전한 접속사로 끝나지 않는지 (and. or. 등)
    3. 반복된 특수문자가 없는지
    """
    if not text: return False
    
    # 1. 문장 종료 부호 확인
    if text[-1] not in ['.', '!', '?', '"', "'", ')', ']', '}']:
        return False
        
    # 2. 끝부분에 문법적 오류/노이즈 확인 (마지막 50자)
    tail = text[-50:]
    
    # 접속사로 끝나는 경우 필터링 (e.g. "apples, oranges, and.")
    if re.search(r'\b(and|or|but|because|however|although)\s*[.!?]["\']?$', tail, re.IGNORECASE):
        return False
        
    # 반복된 반점 등 확인
    if re.search(r'[,;]\s*[,;]', tail):
        return False
        
    return True

def truncate_to_paragraph_boundary(text, limit):
    """
    지정된 길이(limit) 내에서 가능한 한 문단(줄바꿈) 단위로 자릅니다.
    문단 구분이 없거나 적절하지 않으면 문장 단위로 절삭하여,
    문서 끝에 반점(,)이나 특수문자가 남지 않도록 합니다.
    """
    if len(text) <= limit:
        return text

    candidate = text[:limit]

    # 1. 문단(줄바꿈) 기준으로 자르기 (강력한 백트래킹)
    # 문서의 품질을 위해, 문단이 문장 부호로 깔끔하게 끝날 때까지 계속 위로 찾습니다.
    # 단, 문서 길이가 너무 짧아지는 것(50% 이하)을 방지합니다.
    search_pos = len(candidate)
    min_length = int(limit * 0.5)
    
    while search_pos > min_length:
        last_newline = candidate.rfind('\n', 0, search_pos)
        
        if last_newline == -1:
            break
            
        cut_text = candidate[:last_newline].strip()
        
        # 검증 로직 통과 시 반환
        if is_valid_end_segment(cut_text):
            return cut_text
            
        # 실패 시 더 이전 문단으로 이동
        search_pos = last_newline

    # 2. 문단 단위 실패 시, 문장 단위로 자르기 (Fallback)
    # 문단 구분이 깔끔하지 않으면, 문장 부호를 찾습니다.
    # 마찬가지로 is_valid_end_segment를 만족할 때까지 찾습니다.
    search_pos = len(candidate)
    
    while search_pos > min_length:
        # 가장 마지막 문장 부호 찾기
        last_punct = -1
        for char in ['.', '!', '?', '"', "'", ')', ']', '}']:
            idx = candidate.rfind(char, 0, search_pos)
            if idx > last_punct:
                last_punct = idx
                
        if last_punct == -1:
            break
            
        cut_text = candidate[:last_punct+1]
        
        if is_valid_end_segment(cut_text):
            return cut_text
            
        # 실패 시 해당 문장 부호 이전으로 이동
        search_pos = last_punct

    # 3. 정 안되면... 최후의 수단
    # 위 과정에서 모두 실패했다면(예: 리스트만 가득하거나 문장 부호가 없는 경우),
    # 그냥 가장 마지막 문장 부호에서 자릅니다. (접속사 이슈가 있더라도 공백 절삭보단 나음)
    last_punct = -1
    for char in ['.', '!', '?']:
        idx = candidate.rfind(char)
        if idx > last_punct:
            last_punct = idx
            
    if last_punct != -1:
        return candidate[:last_punct+1]
        
    # 정말 문장 부호조차 없다면... 공백 절삭하고 특수문자 제거
    last_space = candidate.rfind(' ')
    if last_space != -1:
        cut_text = candidate[:last_space].strip()
        return cut_text.rstrip(",:;-([{")
        
    return candidate

def calculate_score_fast(title, content, regex):
    """
    속도 최적화된 점수 계산
    - 제목 매칭 (5점) 확인 시, 본문 스캔을 건너뛰거나 최소화할 수도 있음 (여기선 정석대로 계산)
    """
    score = 0
    
    # 1. 제목 매칭 (가중치 5점)
    if regex.search(title):
        score += 5
    
    # 2. 본문 매칭 (가중치 1점) - 분석 범위 제한 (ANALYSIS_CHAR_LIMIT)
    # findall은 전체를 찾으므로, 큰 텍스트에서는 느릴 수 있음. 제한된 범위만 검색.
    matches = regex.findall(content[:ANALYSIS_CHAR_LIMIT])
    score += len(matches)
    
    return score

# ==========================================
# 3. 메인 프로세스
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="Install Topics (Data Preparation)")
    parser.add_argument("--data_version", type=str, default="v9", help="Data version string (e.g., v9)")
    parser.add_argument("--output_dir", type=str, default="./data", help="Output directory")
    args = parser.parse_args()

    output_file = os.path.join(args.output_dir, f"dbpedia_style_400topics_{args.data_version}.jsonl")
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"🚀 고품질 RAG 데이터 수집 시작 | 목표: 토픽당 {TARGET_COUNT}건")
    print(f"📂 Output File: {output_file}")
    
    # Streaming 모드 유지
    dataset = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    
    f_out = open(output_file, 'w', encoding='utf-8')
    pbar = tqdm(total=total_target, desc="Docs Collected", unit="doc")
    
    # 수집 완료된 토픽을 추적하여 루프 부하 감소
    completed_topics = set()

    for i, doc in enumerate(dataset):
        # 모든 토픽 완료 시 종료
        if len(completed_topics) == len(TOPIC_CONFIG):
            print("\n✅ 모든 토픽 수집 완료!")
            break

        title = doc['title']
        raw_text = doc['text']
        
        # 전처리
        content = get_clean_content(raw_text)
        if is_noise_document(title, content):
            continue

        best_topic_id = -1
        max_score = 0
        
        # [최적화 1] 제목에 키워드가 포함된 토픽이 있는지 먼저 빠르게 확인 (O(M) -> O(1) 효과 기대)
        # 제목이 명확하게 매칭되면, 해당 토픽만 정밀 검사하거나 우선순위를 부여
        
        # 아직 목표 미달성인 토픽들만 순회
        active_topics = [t_id for t_id in topic_regex_map if t_id not in completed_topics]
        
        for topic_id in active_topics:
            regex = topic_regex_map[topic_id]
            
            # [최적화 2] 점수 계산 (제목+본문앞부분)
            score = calculate_score_fast(title, content, regex)
            
            if score > max_score:
                max_score = score
                best_topic_id = topic_id
                
                # [최적화 3] 조기 종료 (Early Exit)
                # 점수가 매우 높으면(예: 제목 매칭 + 본문 5회 이상) 
                # 다른 토픽 검사 안 하고 바로 할당해도 될 정도로 강력함
                if max_score >= 10: 
                    break
        
        # 할당 및 저장
        if best_topic_id != -1 and max_score >= MIN_SCORE_THRESHOLD:
            cluster_id = int(best_topic_id) // ASSIGNED_TOPIC_GROUP_SIZE # 수정: int 형변환 및 클러스터 ID 계산 (0부터 시작 시 +1 제거 고려)
            
            # 저장 데이터 구성
            doc_entry = {
                "id": f"wiki_{i}", # 고유 ID 부여
                "topic_id": best_topic_id,
                "cluster_id": cluster_id,
                "cluster_name": f"Cluster_{cluster_id}", 
                "topic_name": TOPIC_CONFIG[best_topic_id]['name'],
                "score": max_score,
                "title": title,
                "content": truncate_to_paragraph_boundary(content, SAVE_CHAR_LIMIT), # RAG를 위해 충분한 길이 저장 (문단 단위 절삭)
                "url": doc['url']
            }
            
            f_out.write(json.dumps(doc_entry, ensure_ascii=False) + "\n")
            
            # 카운터 업데이트
            topic_counters[best_topic_id] += 1
            if topic_counters[best_topic_id] >= TARGET_COUNT:
                completed_topics.add(best_topic_id)
            
            pbar.update(1)

            # 상태 로그 (500건마다)
            if pbar.n % 500 == 0:
                filled_count = len(completed_topics)
                tqdm.write(f"📊 Progress: {filled_count}/{len(TOPIC_CONFIG)} topics completed.")

    pbar.close()
    f_out.close()
    print(f"🎉 수집 완료! 저장 경로: {output_file}")

if __name__ == "__main__":
    main()
