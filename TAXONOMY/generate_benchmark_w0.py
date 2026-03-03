import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import json
import uuid
import re
import os
from typing import List, Dict, Set
from tqdm import tqdm # 진행 상황 시각화

# ==========================================
# 1. Configuration & Persona
# ==========================================
CONFIG = {
    "root_node": "Deep Learning",
    "max_depth": 4,           # 트리 깊이 (루트 -> 자식 -> 손자)
    "branching_factor": 3,    # 노드당 하위 분야 개수
    "docs_per_node": 20,      # 노드당 생성할 문서 수 (500개 달성용)
    "queries_per_node": 5,    # 노드당 생성할 쿼리 수 (약 60~80개 예상)
    "model_id": "Qwen/Qwen3-4B" # Colab용 경량 모델
    # "model_id": "Qwen/Qwen3-30B-A3B-Instruct-2507" 

}

# ==========================================
# 2. LLM Wrapper (Optimized)
# ==========================================
class HuggingFaceLLM:
    def __init__(self, model_id: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"⚡ Loading Model: {model_id} on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, 
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto"
        )
        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            max_new_tokens=4096, # 속도를 위해 길이 조정
            temperature=0.7,
            top_p=0.9,
            pad_token_id=self.tokenizer.eos_token_id
        )

    def _strip_think(self, text: str) -> str:
        """
        Remove <think>...</think> or stray think tags so only the visible answer is kept.
        This is needed for Qwen "thinking" models that emit reasoning blocks.
        """
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"</?think>", "", cleaned, flags=re.IGNORECASE)
        return cleaned

    def _strip_bold(self, text: str) -> str:
        """Remove Markdown bold markers so keywords are not emphasized."""
        cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
        cleaned = cleaned.replace("**", "")
        return cleaned

    def _postprocess(self, text: str) -> str:
        # Strip reasoning tags and excess formatting for cleaner plain text
        return self._strip_bold(self._strip_think(text)).strip()

    def generate(self, prompt: str, system_prompt: str) -> str:
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
        formatted = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        outputs = self.pipe(formatted, do_sample=True)
        raw = outputs[0]["generated_text"][len(formatted):]
        return self._postprocess(raw)

# ==========================================
# 3. Tree Topology Manager
# ==========================================
class Node:
    def __init__(self, name: str, parent=None):
        self.id = str(uuid.uuid4())[:8] # 고유 ID
        self.name = name
        self.parent = parent # 부모 Node 객체
        self.children = []   # 자식 Node 객체 리스트

    def add_child(self, child_node):
        self.children.append(child_node)

    def get_descendants(self) -> Set[str]:
        """자신을 포함한 모든 하위 노드의 ID 집합 반환 (Broad Query용)"""
        descendants = {self.id}
        for child in self.children:
            descendants.update(child.get_descendants())
        return descendants

# ==========================================
# 4. Scalable Data Generator
# ==========================================
class BenchmarkGenerator:
    def __init__(self, llm: HuggingFaceLLM):
        self.llm = llm
        self.root = None
        self.nodes_map = {} # node_id -> Node object
        self.corpus = {}    # doc_id -> doc_content
        self.queries = {}   # query_id -> query_content
        self.doc_to_node = {} # doc_id -> node_id (매핑 추적용)
        self.query_to_node = {} # query_id -> (node_id, type)

    def expand_taxonomy(self, current_node: Node, current_depth: int):
        """재귀적으로 트리를 확장하여 뼈대를 구축"""
        if current_node.parent is None:
            self.root = current_node
        self.nodes_map[current_node.id] = current_node
        
        if current_depth >= CONFIG["max_depth"]:
            return

        # Construct lineage path for context (e.g., "Machine Learning > Unsupervised Learning")
        path_nodes = []
        temp = current_node
        while temp:
            path_nodes.append(temp.name)
            temp = temp.parent
        path_str = " > ".join(reversed(path_nodes))

        print(f"🌱 Expanding Taxonomy: {path_str} (Depth {current_depth})")
        
        # LLM에게 하위 분야 생성 요청
        prompt = (
            f"Context Path: {path_str}\n"
            f"Task: Identify {CONFIG['branching_factor']} mutually exclusive sub-domains of '{current_node.name}'.\n"
            "STRICTLY return a valid Python list of strings. NO explanations. NO introductory text.\n"
            "Example: ['Sub-domain A', 'Sub-domain B', 'Sub-domain C']\n\n"
            "Constraints:\n"
            "- Siblings must be distinct and non-overlapping with each other.\n"
            "- Do not list generic terms if they are already covered by sibling branches or parent levels; be specific.\n"
            "- Avoid umbrella terms. Ensure these sub-domains are strictly subsets of the current path.\n"
            "- Do not repeat the parent name in the sub-fields."
            "- Use standard technical terminology."
        )
        taxonomy_system_prompt = (
            "You are a strict Taxonomy Architect. Your goal is to build a clean, hierarchical classification tree. "
            "You must ensure that sub-fields are strictly scoped to their specific parent branch to avoid cross-branch duplication. "
            "Return only the raw Python list."
        )
        res = self.llm.generate(prompt, taxonomy_system_prompt)
        try:
            # Robustly extract list using regex to handle Markdown or extra text
            match = re.search(r"\[.*?\]", res, re.DOTALL)
            if match:
                sub_fields = eval(match.group(0))
            else:
                # Fallback: try finding first [ and last ]
                sub_fields = eval(res[res.find('['):res.find(']')+1])
        except:
            sub_fields = [f"{current_node.name} Advanced {i}" for i in range(CONFIG['branching_factor'])]

        for field_name in sub_fields:
            child_node = Node(field_name, parent=current_node)
            current_node.add_child(child_node)
            self.expand_taxonomy(child_node, current_depth + 1)

    def generate_corpus_batch(self):
        """각 노드별로 다수의 문서를 생성하여 500개 목표 달성"""
        print("\n📚 Generating Corpus (Target: ~500 docs)...")
        
        # 문서를 다양화하기 위한 Perspectives
        perspectives = [
            "Introduction & Definition", "Historical Evolution", "Core Mechanisms", 
            "Mathematical Foundations", "Real-world Applications", "Limitations & Challenges",
            "Comparison with Alternatives", "Case Study A", "Case Study B", "Future Directions"
        ]
        
        # 전체 노드 순회
        all_nodes = list(self.nodes_map.values())
        for node in tqdm(all_nodes):
            # 노드 하나당 10~12개의 문서 생성 (Augmentation)
            selected_perspectives = perspectives[:CONFIG["docs_per_node"]]
            
            for p_type in selected_perspectives:
                doc_id = f"doc_{str(uuid.uuid4())[:8]}"
                
                # Semantic Handshake Logic (Role Determination)
                role = "PARENT_HUB" if node.children else "CHILD_LEAF"
                handshake_instr = ""
                if role == "PARENT_HUB":
                    # 부모 노드는 자식 주제들을 언급하되, 자신의 이름은 숨김
                    children_names = ", ".join([c.name for c in node.children])
                    handshake_instr = (
                        f"Discuss the broader field that encompasses [{children_names}]. "
                        "Do NOT explicitly name the field itself. "
                        "Instead, describe how these sub-components interact to form a cohesive system."
                    )
                else:
                    # 자식 노드는 부모 맥락을 언급하되, 자신의 이름과 부모 이름을 숨김
                    parent_name = node.parent.name if node.parent else "the broader discipline"
                    handshake_instr = (
                        f"Describe the mechanisms of this specific topic in the context of {parent_name}, "
                        f"but DO NOT explicitly name the topic '{node.name}' or the parent field. "
                        "Focus entirely on the technical details, processes, and applications that define it."
                    )

                prompt = f"""
                Write a technical document focusing on: {p_type}.
                Target Subject: {node.name} (BUT DO NOT MENTION THIS NAME).
                
                Constraints:
                1. STRICTLY FORBIDDEN to use the term '{node.name}' or its direct synonyms.
                2. Describe the concept using its definition, characteristics, and function.
                3. {handshake_instr}
                4. Length: ~150 words.
                5. Style: dense, academic, definition-heavy text.
                """
                content = self.llm.generate(prompt, "You are an Expert Encyclopedia Writer who defines concepts without naming them.")
                
                self.corpus[doc_id] = {
                    "text": content,
                    "title": f"{node.name}: {p_type}",
                    "node_id": node.id
                }
                self.doc_to_node[doc_id] = node.id

    def generate_query_batch(self):
        """각 노드별로 Query 생성"""
        print("\n🔍 Generating Queries (Target: ~50 queries)...")
        
        all_nodes = list(self.nodes_map.values())
        for node in tqdm(all_nodes):
            # 1. Broad Query (Type A) - 노드당 1개
            # 상위 개념을 묻지만 이름을 모르는 상태. 하위 구성요소들의 공통된 목적이나 상위 범주를 설명하며 질문.
            q_id_broad = f"q_broad_{str(uuid.uuid4())[:8]}"
            
            children_hint = ""
            if node.children:
                children_hint = f"It involves components like {', '.join([c.name for c in node.children[:3]])}."
            
            prompt_broad = f"""
            Generate a search query asking for an overview of the field '{node.name}', BUT DO NOT USE THE NAME '{node.name}'.
            Instead, describe what this field does, its goals, or its collection of sub-problems.
            {children_hint}
            The user is a student who knows the components but forgot the name of the umbrella term.
            Query should be natural language, e.g., "What is the field called that deals with..."
            """
            q_text_broad = self.llm.generate(prompt_broad, "You are a curious student who creates descriptive search queries.")
            
            self.queries[q_id_broad] = q_text_broad
            self.query_to_node[q_id_broad] = {"node_id": node.id, "type": "BROAD"}
            
            # 2. Narrow Query (Type B) - 노드당 1개
            # 구체적 개념을 묻지만 이름을 모름. 메커니즘이나 현상을 묘사하며 이게 무엇인지 묻는 질문.
            q_id_narrow = f"q_narrow_{str(uuid.uuid4())[:8]}"
            prompt_narrow = f"""
            Generate a specific search query asking about the mechanism/concept of '{node.name}', BUT DO NOT USE THE NAME '{node.name}'.
            Describe the problem it solves, how it works, or a specific scenario where it's used.
            The user is an engineer facing a problem and looking for this specific solution but doesn't know the term.
            Query should be descriptive, e.g., "How to solve [problem] using [method description]?" or "Algorithm that optimizes X by doing Y..."
            """
            q_text_narrow = self.llm.generate(prompt_narrow, "You are a problem-solving engineer asking descriptive questions.")
            
            self.queries[q_id_narrow] = q_text_narrow
            self.query_to_node[q_id_narrow] = {"node_id": node.id, "type": "NARROW"}

    def print_taxonomy(self, node: Node = None, depth: int = 0):
        """트리 구조를 들여쓰기로 시각화하여 빠르게 점검."""
        if node is None:
            node = self.root
        if node is None:
            print("⚠️ Taxonomy is not built yet.")
            return
        prefix = "    " * depth
        connector = "└─ " if depth > 0 else ""
        print(f"{prefix}{connector}{node.name} (children: {len(node.children)})")
        for child in node.children:
            self.print_taxonomy(child, depth + 1)

    def print_doc_query_links(self, max_docs: int = 5, max_queries: int = 5, text_preview: int = 200):
        """
        Doc별로 연결된 쿼리를 일부 샘플링해 정성적 품질을 빠르게 확인.
        """
        if not self.corpus or not self.queries:
            print("⚠️ Corpus/queries not generated yet.")
            return

        qrels = self.construct_qrels()

        # 역인덱스: doc_id -> linked queries
        doc_to_queries = {}
        for q_id, rel_docs in qrels.items():
            for doc_id in rel_docs.keys():
                doc_to_queries.setdefault(doc_id, []).append(q_id)

        print("\n🧾 Doc-Query sanity check (sample)")
        for idx, (doc_id, meta) in enumerate(self.corpus.items()):
            if idx >= max_docs:
                break
            node_obj = self.nodes_map.get(meta.get("node_id"))
            node_name = node_obj.name if node_obj else "unknown"
            print(f"\n[DOC {idx+1}] {doc_id} | node={node_name}")
            print(f"Title: {meta.get('title', '')}")
            text = meta.get("text", "")
            preview = text if len(text) <= text_preview else text[:text_preview] + "..."
            print(f"Text: {preview}")

            linked_queries = doc_to_queries.get(doc_id, [])
            if not linked_queries:
                print("  (no linked queries)")
                continue

            for q_idx, q_id in enumerate(linked_queries[:max_queries]):
                q_meta = self.query_to_node.get(q_id, {})
                q_type = q_meta.get("type", "N/A")
                print(f"  - [{q_type}] {q_id}: {self.queries.get(q_id, '')}")

            if len(linked_queries) > max_queries:
                print(f"  ... (+{len(linked_queries) - max_queries} more queries)")

    def construct_qrels(self):
        """위상(Topology) 정보를 기반으로 정답 매트릭스(Qrels) 생성"""
        print("\n🔗 Constructing Ground Truth Matrix (Qrels)...")
        qrels = {} # query_id -> {doc_id: score}
        
        for q_id, info in self.query_to_node.items():
            target_node_id = info["node_id"]
            q_type = info["type"]
            qrels[q_id] = {}
            
            target_node = self.nodes_map[target_node_id]
            
            # Logic: 어떤 문서들이 정답인가?
            relevant_node_ids = set()
            
            if q_type == "BROAD":
                # Broad Query: 자신 + 모든 자손 노드의 문서가 정답
                relevant_node_ids = target_node.get_descendants()
            else:
                # Narrow Query: 오직 자신 노드의 문서만 정답
                relevant_node_ids = {target_node_id}
            
            # 전체 Corpus를 돌면서 Node ID 매칭 (Matrix Mapping)
            # (실제 구현에서는 역색인을 쓰면 빠르지만, 500개 수준이니 순회해도 됨)
            for doc_id, doc_meta in self.corpus.items():
                if doc_meta["node_id"] in relevant_node_ids:
                    qrels[q_id][doc_id] = 1 # Relevant
        
        return qrels

    def save_benchmark(self, output_path: str = "output"):
        """
        Saves benchmark in the provided 'simple-overlap' structure:
        - output_path/ (directory)
          - docs.jsonl
          - queries.jsonl
          - qrels.jsonl
        """
        if not os.path.exists(output_path):
            os.makedirs(output_path)

        # 1. docs.jsonl
        # Format: {"_id": "doc_xx", "title": "...", "text": "..."}
        docs_path = os.path.join(output_path, "docs.jsonl")
        with open(docs_path, "w", encoding="utf-8") as f:
            for doc_id, meta in self.corpus.items():
                record = {
                    "_id": doc_id,
                    "title": meta.get("title", ""),
                    "text": meta.get("text", "")
                }
                f.write(json.dumps(record) + "\n")

        # 2. queries.jsonl
        # Format: {"_id": "query_xx", "text": "..."}
        queries_path = os.path.join(output_path, "queries.jsonl")
        with open(queries_path, "w", encoding="utf-8") as f:
            for q_id, q_text in self.queries.items():
                record = {
                    "_id": q_id,
                    "text": q_text
                }
                f.write(json.dumps(record) + "\n")

        # 3. qrels.jsonl
        # Format: {"query-id": "...", "corpus-id": "...", "score": 1}
        qrels_path = os.path.join(output_path, "qrels.jsonl")
        qrels_data = self.construct_qrels()
        with open(qrels_path, "w", encoding="utf-8") as f:
            for q_id, rel_docs in qrels_data.items():
                for doc_id, score in rel_docs.items():
                    record = {
                        "query-id": q_id,
                        "corpus-id": doc_id,
                        "score": score
                    }
                    f.write(json.dumps(record) + "\n")
        
        print(f"\n✅ Benchmark Saved to directory: {output_path}")
        print(f" - Docs: {len(self.corpus)} -> {docs_path}")
        print(f" - Queries: {len(self.queries)} -> {queries_path}")
        print(f" - Qrels: {sum(len(v) for v in qrels_data.values())} -> {qrels_path}")

# ==========================================
# 5. Execution Logic
# ==========================================
def parse_args():
    parser = argparse.ArgumentParser(description="Generate topo RAG benchmark.")
    parser.add_argument(
        "--output",
        type=str,
        default="benchmark_output",
        help="Directory path to save the generated benchmark files (docs.jsonl, queries.jsonl, qrels.jsonl).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # 1. Init
    llm = HuggingFaceLLM(CONFIG["model_id"])
    generator = BenchmarkGenerator(llm)
    
    # 2. Build Skeleton (Taxonomy)
    root = Node(CONFIG["root_node"])
    generator.expand_taxonomy(root, current_depth=1)
    generator.print_taxonomy()
    
    # 3. Flesh & Probe (Content & Query)
    generator.generate_corpus_batch()
    generator.generate_query_batch()
    generator.print_doc_query_links(max_docs=3, max_queries=5, text_preview=180)
    
    # 4. Finalize
    generator.save_benchmark(output_path=args.output)