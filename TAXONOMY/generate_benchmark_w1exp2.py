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
    "max_depth": 3,           # 트리 깊이 (루트 -> 자식 -> 손자)
    "branching_factor": 3,    # 노드당 하위 분야 개수
    "docs_per_node": 5,      # 노드당 생성할 문서 수 (500개 달성용)
    "queries_per_node": 20,    # 노드당 생성할 쿼리 수 (약 60~80개 예상)
    "model_id": "Qwen/Qwen3-4B", # Colab용 경량 모델
    # "model_id": "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "batch_size": 8           # Default batch size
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
        Remove <think>...</think>, stray think tags, and conversational reasoning blocks 
        (e.g., "Okay, let's...", "The user wants...") so only the final output remains.
        """
        # 1. Explicit tags
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"</?think>", "", text, flags=re.IGNORECASE)
        
        # 2. Explicit structured labels (Query/Explanation)
        if "Search Query:" in text:
            text = text.split("Search Query:")[-1]
        elif "Query:" in text and "\n" in text:
            # Only split on "Query:" if it looks like a header (followed by text)
            parts = text.split("Query:")
            if len(parts) > 1:
                text = parts[-1]
                
        if "Explanation:" in text:
            text = text.split("Explanation:")[0]
        if "Rationale:" in text:
            text = text.split("Rationale:")[0]
            
        # 3. Conversational/Reasoning Preamble Removal
        # Detects patterns like "Okay, let's...", "3\nOkay...", "The user wants..." followed by double newlines.
        # We loop to remove multiple preamble blocks if present.
        conversation_starters = r"(?:Okay|Let's|The user|First|To write|Here|Sure|Alright|I need to)"
        pattern = rf"^\s*\d*\s*{conversation_starters}.+?(\n\s*\n)"
        
        while re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE):
            text = re.sub(pattern, "", text, count=1, flags=re.DOTALL | re.IGNORECASE)
        
        # 4. Fallback: If there's a clear double newline separator, take the last block
        # This is risky but effective for models that output "Reasoning\n\nAnswer"
        # Only apply if the text is long and looks like it has a preamble
        if "\n\n" in text and len(text) > 300:
             # Heuristic: If the first block contains "user" or "write", discard it
             first_block = text.split("\n\n")[0].lower()
             if "user" in first_block or "write" in first_block or "constraint" in first_block:
                 text = "\n\n".join(text.split("\n\n")[1:])

        return text.strip()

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

    def generate_batch(self, prompts: List[str], system_prompts: List[str], batch_size: int = 8) -> List[str]:
        """
        Perform batch inference for speedup.
        """
        formatted_inputs = []
        for p, sp in zip(prompts, system_prompts):
            messages = [{"role": "system", "content": sp}, {"role": "user", "content": p}]
            formatted = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            formatted_inputs.append(formatted)
        
        # Pipeline handles batching if a list is provided.
        # Note: We must ensure batch_size is passed to the pipe call or configured elsewhere.
        outputs = self.pipe(formatted_inputs, batch_size=batch_size, do_sample=True)
        
        results = []
        for i, output in enumerate(outputs):
            # output is a list of generated sequences (default 1)
            raw = output[0]["generated_text"][len(formatted_inputs[i]):]
            results.append(self._postprocess(raw))
        return results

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
        
        # # LLM에게 하위 분야 생성 요청
        # prompt = (
        #     f"Context Path: {path_str}\n"
        #     f"Task: Decompose '{current_node.name}' into {CONFIG['branching_factor']} distinct sub-domains.\n"
        #     "STRICTLY return a valid Python list of strings. NO explanations.\n"
        #     "Example: ['Convex Optimization', 'Non-convex Optimization', 'Combinatorial Optimization']\n\n"
        #     "Constraints:\n"
        #     "- High Granularity: Use precise technical terminology.\n"
        #     "- Avoid umbrella terms. Ensure these sub-domains are strictly subsets of the current path.\n"
        #     "- Mutually Exclusive: Concepts must not overlap.\n"
        #     "- No Leakage: Do not include the parent node's name in the child terms.\n"
        # )
        # taxonomy_system_prompt = (
        #     "You are a Senior Ontology Engineer responsible for creating a rigorous scientific taxonomy. "
        #     "Your goal is to decompose the given field into strictly orthogonal (mutually exclusive) sub-domains. "
        #     "Avoid generic terms like 'Basics' or 'Applications' unless qualified. "
        #     "Ensure each sub-domain represents a distinct theoretical branch or methodology."
        # )

        # Taxonomy System Prompt: 단순 분류가가 아니라 '엄격한 분류학자' 페르소나 부여
        taxonomy_system_prompt = (
            "You are a Lead Taxonomy Architect for a high-precision scientific knowledge graph. "
            "Your critical directive is to enforce 'Sibling Consistency'. "
            "All generated sub-domains must sit at the EXACT SAME level of abstraction and typically represent "
            "competing or orthogonal paradigms within the parent field."
        )

        # Prompt: 분류 기준(Basis of Division)을 명확히 하고, 제약 조건을 구체화
        prompt = (
            f"Context Path: {path_str}\n"
            f"Target Node: '{current_node.name}'\n\n"
            
            f"Task: Dissect '{current_node.name}' into exactly {CONFIG['branching_factor']} distinct sub-categories.\n"
            "The sub-categories must represent the primary theoretical branches or mechanisms that constitute the parent field.\n\n"
            
            "STRICT Constraints for Valid Taxonomy:\n"
            "1. **Abstraction Alignment**: All items must be peers. Do NOT mix 'Applications' (e.g., Medical Imaging) with 'Methods' (e.g., CNN) or 'Paradigms' (e.g., Supervised Learning).\n"
            "2. **Orthogonality**: Concepts must be mutually exclusive. If a document belongs to A, it should clearly NOT belong to B.\n"
            "3. **No Morphological Leakage**: Do NOT repeat the parent node's name or simple variations (e.g., if parent is 'Optimization', avoid 'Linear Optimization', 'Non-linear Optimization' -> use 'Linear Programming', 'Convex Analysis' instead).\n"
            "4. **Technical Precision**: Use standard academic terminology found in top-tier conference proceedings (NeurIPS/ICML).\n"
            "5. **Avoid Generics**: Ban terms like 'General', 'Basics', 'Overview', 'Advanced', 'Future Trends'.\n\n"
            
            "Output Format: A single Python list of strings. NO explanatory text.\n"
            f"Example if parent is 'Machine Learning': ['Supervised Learning', 'Unsupervised Learning', 'Reinforcement Learning']\n"
            "Generate the list now:"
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
        """각 노드별로 다수의 문서를 생성하여 500개 목표 달성 (Batched Inference)"""
        print("\n📚 Generating Corpus (Target: ~500 docs)...")
        
        # 문서를 다양화하기 위한 Perspectives
        perspectives = [
            "Introduction & Definition", "Historical Evolution", "Core Mechanisms", 
            "Mathematical Foundations", "Real-world Applications", "Limitations & Challenges",
            "Comparison with Alternatives", "Case Study A", "Case Study B", "Future Directions"
        ]
        
        # 1. Prepare Prompts
        tasks = []
        all_nodes = list(self.nodes_map.values())
        print("  - Preparing prompts...")
        
        for node in all_nodes:
            # 노드 하나당 10~12개의 문서 생성 (Augmentation)
            selected_perspectives = perspectives[:CONFIG["docs_per_node"]]
            
            for p_type in selected_perspectives:
                doc_id = f"doc_{str(uuid.uuid4())[:8]}"
                
                # Semantic Handshake Logic (Role Determination)
                role = "PARENT_HUB" if node.children else "CHILD_LEAF"
                if role == "PARENT_HUB":
                    # [전략] Parent는 '숲'을 보여주되 '나무'의 디테일은 숨겨야 함.
                    # Narrow Query(구체적 해결책 요구)에 대해 '유사도'는 높지만 '정답'은 아닌 상태(High Similarity, Low Entailment)를 유도.
                    children_names = ", ".join([c.name for c in node.children])
                    handshake_instr = (
                        f"Role: You are writing a 'Survey & Taxonomy' abstract for the field encompassing [{children_names}].\n"
                        f"Goal: Explain the common challenges and design space of this high-level field.\n"
                        f"Constraint: Mention the sub-components [{children_names}] as potential solutions, "
                        "but DO NOT describe their internal implementation details deeply. "
                        "Focus on the relationships and trade-offs between them."
                    )
                else:
                    # [전략] Child는 Parent의 문제를 해결하는 'Specific Solver'임.
                    # Broad Query(총론 요구)에 대해 너무 지엽적인 정보만 제공하여 감점 요인이 되도록 유도.
                    parent_name = node.parent.name if node.parent else "the broader discipline"
                    handshake_instr = (
                        f"Role: You are writing a 'Technical Specification' for a specific module within {parent_name}.\n"
                        f"Goal: Describe exactly HOW this concept solves a limitation of {parent_name} using its unique mechanism.\n"
                        f"Constraint: Acknowledge the parent field '{parent_name}' as the context, but focus 90% of the text on the internal logic/math of this specific concept."
                    )

                prompt = f"""
                Write a rigorous technical abstract based on the following specifications.

                Target Concept: {node.name} (THIS TERM IS REDACTED/FORBIDDEN).

                Directives:
                1. **Redaction Protocol**: NEVER use the term '{node.name}' or its morphological roots. Use abstract references like "this method," "the framework," or "the proposed architecture."
                2. **Structural Role**:
                {handshake_instr}
                3. **Content Density**: Focus on input-output behavior, optimization objectives, and mathematical intuition. Avoid marketing fluff.
                4. **Differentiation**: Clearly distinguish this concept from its siblings or alternative approaches without naming them explicitly (e.g., "unlike stochastic methods, this approach...").

                Length: ~150-250 words.
                """
                
                tasks.append({
                    "doc_id": doc_id,
                    "node": node,
                    "p_type": p_type,
                    "prompt": prompt,
                    "sys_prompt": "You are a Technical Reviewer writing high-density abstracts. You describe systems by their input-output behavior and internal dynamics."
                })

        # 2. Execute Batch Inference
        print(f"  - Inference on {len(tasks)} items...")
        batch_size = CONFIG["batch_size"]
        
        # Process in chunks to show progress
        for i in tqdm(range(0, len(tasks), batch_size)):
            batch_tasks = tasks[i : i + batch_size]
            prompts = [t["prompt"] for t in batch_tasks]
            sys_prompts = [t["sys_prompt"] for t in batch_tasks]
            
            results = self.llm.generate_batch(prompts, sys_prompts, batch_size=batch_size)
            
            for task, content in zip(batch_tasks, results):
                # Extra cleaning for docs: If double newline exists, and first part looks like meta-talk
                if "\n\n" in content:
                    parts = content.split("\n\n")
                    # If the last part is substantial, prefer it.
                    # Qwen often puts the final answer in the last paragraph after reasoning.
                    if len(parts[-1]) > 100: 
                         content = parts[-1]
                
                self.corpus[task["doc_id"]] = {
                    "text": content.strip(),
                    "title": f"{task['node'].name}: {task['p_type']}",
                    "node_id": task['node'].id
                }
                self.doc_to_node[task["doc_id"]] = task['node'].id

    def generate_query_batch(self):
        """각 노드별로 Query 생성 (Batched Inference)"""
        print("\n🔍 Generating Queries (Target: ~50 queries)...")
        
        tasks = []
        all_nodes = list(self.nodes_map.values())
        print("  - Preparing query prompts...")

        for node in all_nodes:
            # 1. Broad Query (Type A) - 노드당 1개
            # 상위 개념을 묻지만 이름을 모르는 상태. 하위 구성요소들의 공통된 목적이나 상위 범주를 설명하며 질문.
            q_id_broad = f"q_broad_{str(uuid.uuid4())[:8]}"

            sys_prompt_broad = "You are a Chief Architect asking for a technology survey."
            children_hint = f"It encompasses sub-modules like {', '.join([c.name for c in node.children[:3]])}." if node.children else ""

            prompt_broad = f"""
            Generate a complex search query where a user wants to understand the **entire landscape** or **trade-off space** of the field '{node.name}'.
            The user is NOT looking for a specific algorithm, but rather a comparative analysis or a structural overview.

            Context: {children_hint}

            Directives:
            1. **Focus**: Ask for "taxonomies," "comparative frameworks," or "design paradigms" covering the sub-modules.
            2. **Ambiguity**: The user knows the goal (e.g., "efficient sequence modeling") but not the specific family name.
            3. **Style**: High-level intent. Example: "Comparison of variance-reduction techniques in policy gradient methods" (Requires the Parent Node to answer fully).
            4. **Constraint**: Do NOT use the name '{node.name}'.

            Output only the query string.
            """
            tasks.append({
                "q_id": q_id_broad,
                "node_id": node.id,
                "type": "BROAD",
                "prompt": prompt_broad,
                "sys_prompt": sys_prompt_broad
            })
            
            # 2. Narrow Query (Type B) - 노드당 1개
            # 구체적 개념을 묻지만 이름을 모름. 메커니즘이나 현상을 묘사하며 이게 무엇인지 묻는 질문.
            q_id_narrow = f"q_narrow_{str(uuid.uuid4())[:8]}"
            
            sys_prompt_narrow = "You are a Senior Engineer facing a specific bottleneck."

            prompt_narrow = f"""
            Generate a highly specific search query where a user needs the concept '{node.name}' to **solve a precise technical failure** or **optimize a specific metric**.

            Directives:
            1. **Symptom-Cure Structure**: Describe a symptom (which might be discussed in the Parent Node) and ask for the specific mechanism (Child Node) that fixes it.
            - *Example:* "How to solve vanishing gradients in long sequences using gating mechanisms?" 
                (Note: "Vanishing gradients" appears in Parent docs, but "Gating mechanisms" points to the Child/LSTM).
            2. **Granularity**: The query must be too specific for a general survey paper to answer efficiently.
            3. **Style**: "Algorithm to [ACTION] using [MECHANISM]..." or "Handling [EDGE CASE] in [CONTEXT]..."
            4. **Constraint**: Do NOT use the name '{node.name}'.

            Output only the query string.
            """
            tasks.append({
                "q_id": q_id_narrow,
                "node_id": node.id,
                "type": "NARROW",
                "prompt": prompt_narrow,
                "sys_prompt": sys_prompt_narrow
            })

        # 2. Execute Batch Inference
        print(f"  - Inference on {len(tasks)} queries...")
        batch_size = CONFIG["batch_size"]
        for i in tqdm(range(0, len(tasks), batch_size)):
            batch_tasks = tasks[i : i + batch_size]
            prompts = [t["prompt"] for t in batch_tasks]
            sys_prompts = [t["sys_prompt"] for t in batch_tasks]
            
            results = self.llm.generate_batch(prompts, sys_prompts, batch_size=batch_size)
            
            for task, q_text in zip(batch_tasks, results):
                # Extra cleaning for queries: Extract text in quotes if typical pattern found
                # (e.g. Search Query: "How to...")
                quote_match = re.search(r'"([^"]+)"', q_text)
                if quote_match:
                    q_text = quote_match.group(1)
                
                self.queries[task["q_id"]] = q_text
                self.query_to_node[task["q_id"]] = {"node_id": task["node_id"], "type": task["type"]}

    def print_taxonomy(self, node: Node = None, depth: int = 0, file=None):
        """트리 구조를 들여쓰기로 시각화하여 빠르게 점검. file 인자가 있으면 파일에 출력."""
        if node is None:
            node = self.root
        if node is None:
            msg = "⚠️ Taxonomy is not built yet."
            print(msg)
            if file:
                file.write(msg + "\n")
            return

        prefix = "    " * depth
        connector = "└─ " if depth > 0 else ""
        line = f"{prefix}{connector}{node.name} (children: {len(node.children)})"
        
        print(line)
        if file:
            file.write(line + "\n")
            
        for child in node.children:
            self.print_taxonomy(child, depth + 1, file=file)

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
        # Format: {"query-id": "...", "corpus-id": "...", "corpus-title": "...", "score": 1}
        qrels_path = os.path.join(output_path, "qrels.jsonl")
        qrels_data = self.construct_qrels()
        with open(qrels_path, "w", encoding="utf-8") as f:
            for q_id, rel_docs in qrels_data.items():
                for doc_id, score in rel_docs.items():
                    record = {
                        "query-id": q_id,
                        "corpus-id": doc_id,
                        "corpus-title": self.corpus[doc_id].get("title", ""),
                        "score": score
                    }
                    f.write(json.dumps(record) + "\n")
        
        print(f"\n✅ Benchmark Saved to directory: {output_path}")
        print(f" - Docs: {len(self.corpus)} -> {docs_path}")
        print(f" - Queries: {len(self.queries)} -> {queries_path}")
        print(f" - Qrels: {sum(len(v) for v in qrels_data.values())} -> {qrels_path}")
        
        # 4. taxonomy.txt
        taxonomy_path = os.path.join(output_path, "taxonomy.txt")
        with open(taxonomy_path, "w", encoding="utf-8") as f:
            self.print_taxonomy(file=f)
        print(f" - Taxonomy: -> {taxonomy_path}")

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
    parser.add_argument(
        "--root_node",
        type=str,
        default="Deep Learning",
        help="Root node name for the taxonomy tree.",
    )
    parser.add_argument(
        "--max_depth",
        type=int,
        default=3,
        help="Maximum depth of the taxonomy tree.",
    )
    parser.add_argument(
        "--branch",
        type=int,
        default=3,
        help="Number of sub-domains per node.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for LLM inference.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Override CONFIG with args
    CONFIG["root_node"] = args.root_node
    CONFIG["max_depth"] = args.max_depth
    CONFIG["branching_factor"] = args.branch
    CONFIG["batch_size"] = args.batch_size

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
