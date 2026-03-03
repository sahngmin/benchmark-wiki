import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import json
import uuid
import re
import os
from typing import List, Dict, Set
from tqdm import tqdm # 진행 상황 시각화
import random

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
            "Comparison with Alternatives", "Future Directions"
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
                
                # Role Determination based on Topology
                if node.children:
                    # [Parent Node] -> Broad Context & Taxonomy (Encyclopedia)
                    children_keywords = ", ".join([c.name for c in node.children])
                    
                    prompt = f"""
                    Topic: {node.name}
                    Sub-concepts to Mention: {children_keywords}
                    Focus Perspective: {p_type}

                    Role: You are an authoritative writer for a **foundational textbook** or a **high-level policy whitepaper** on this subject.

                    Task: Write a comprehensive overview section.
                    1. **Keyword Injection:** You MUST explicitly mention the sub-concepts ({children_keywords}) as key pillars or components of this field.
                    2. **Structural Focus:** Explain how these sub-concepts fit together to form the broader ecosystem of '{node.name}'. Focus on classification, history, and scope.
                    3. **Depth Barrier (Crucial):** Define *WHAT* these things are, but do NOT explain *HOW* to implement, diagnose, or execute them in practice. Keep it descriptive, not prescriptive.
                    4. **Utility Trap:** The text should be authoritative and dense with terminology, making it rank high for general queries, but it must lack the actionable details required for solving specific problems.

                    Style: Academic, Formal, and Comprehensive. (~250 words)
                    """
                    sys_prompt = "You are an Encyclopedia Editor focused on taxonomy and definitions."
                    
                else:
                    # [Child/Leaf Node] -> Specific Execution & Detail (Manual)
                    parent_name = node.parent.name if node.parent else "the broader domain"
                    
                    prompt = f"""
                    Topic: {node.name}
                    Parent Context: {parent_name}
                    Focus Perspective: {p_type}

                    Role: You are writing a **technical manual**, **clinical protocol**, or **legal commentary** for practitioners.

                    Task: Write a detailed "Implementation/Execution" section.
                    1. **Context Anchoring:** Frequently reference the parent field '{parent_name}' to establish where this specific topic belongs (e.g., "Under the framework of {parent_name}, this protocol ensures...").
                    2. **Hyper-Specificity:** Dive immediately into the nitty-gritty details.
                       - If Medical: Dosage, specific symptoms, surgical steps.
                       - If Law: Article numbers, specific precedents, procedural deadlines.
                       - If Tech: Configuration parameters, code logic, specific constraints.
                    3. **Tunnel Vision:** Treat this specific topic as the only thing that matters. Do not discuss the broader landscape or compare with other siblings.
                    4. **Utility Trap:** The text should be perfect for a specialist performing a task, but too narrow and technical for a generalist asking about the broader field.

                    Style: Instructional, Precise, and Action-Oriented. (~250 words)
                    """
                    sys_prompt = "You are a Technical Manual Writer focused on execution details."

                tasks.append({
                    "doc_id": doc_id,
                    "node": node,
                    "p_type": p_type,
                    "prompt": prompt,
                    "sys_prompt": sys_prompt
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
            # 1. The "Implementation Decoy" (Target: Child, Distractor: Parent)
            # 조건: 부모 노드가 존재해야 함 (Root 제외)
            if node.parent:
                q_id_decoy = f"q_decoy_{str(uuid.uuid4())[:8]}"
                sys_prompt_decoy = "You are an expert user trying to solve a specific problem."
                
                prompt_decoy_actionable = f"""
                Goal: Generate a search query where the user wants to **perform a specific action** related to '{node.name}' (Child), but uses the **formal terminology** of '{node.parent.name}' (Parent).

                Strategy for Ambiguity:
                1. **The Mask (Parent Keywords):** Start the query sounding like a high-level academic or theoretical question using terms from '{node.parent.name}'.
                2. **The Intent (Child Action):** End with a specific request for actionable data that only the Child document has.
                   - *Medical Ex:* Start with "Pathophysiology of {node.parent.name}..." but ask for "dosage of {node.name} for pediatric patients".
                   - *Law Ex:* Start with "Constitutional basis of {node.parent.name}..." but ask for "filing deadline for {node.name} forms".
                3. **The Trap:** The high-level terms attract the Parent document (High Similarity), but the user needs the specific number/step in the Child document (Utility).

                Output only the query string.
                """
                tasks.append({
                    "q_id": q_id_decoy,
                    "node_id": node.id,
                    "type": "IMPLEMENTATION_DECOY",
                    "prompt": prompt_decoy_actionable,
                    "sys_prompt": sys_prompt_decoy
                })

            # 2. The "Synecdoche Trap" (Target: Parent, Distractor: Child)
            # 조건: 자식 노드가 존재해야 함 (Leaf 제외)
            if node.children:
                child_node = random.choice(node.children)
                q_id_trap = f"q_trap_{str(uuid.uuid4())[:8]}"
                sys_prompt_trap = "You are a researcher looking for broad context."
                
                prompt_decoy_macro = f"""
                Goal: Generate a search query where the user is looking for a **broad comparison** or **structural overview** of the field '{node.name}' (Parent).

                Strategy for Ambiguity:
                1. **The Anchor (Child Keyword):** The user is obsessed with a specific sub-component '{child_node.name}' and mentions it repeatedly or prominently.
                2. **The Intent (Parent Context):** Despite naming the child, the question asks for its *relationship*, *history*, or *categorization* within the broader system.
                   - *Medical Ex:* "How does the mortality rate of {child_node.name} compare to other diseases in the {node.name} category?" (Child doc has rate, but not comparison).
                   - *Law Ex:* "Is {child_node.name} considered a felony or misdemeanor under the general principles of {node.name}?" (Child doc has penalty details, but Parent doc defines the classification system).
                3. **The Trap:** The specific keyword attracts the Child document (High Similarity), but the answer requires the broad context found in the Parent document.

                Output only the query string.
                """
                tasks.append({
                    "q_id": q_id_trap,
                    "node_id": node.id,
                    "type": "SYNECDOCHE_TRAP",
                    "prompt": prompt_decoy_macro,
                    "sys_prompt": sys_prompt_trap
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
            
            if q_type == "SYNECDOCHE_TRAP":
                 # Synecdoche Trap: 의도는 Broad Context(Parent)이므로, 해당 노드(Parent)의 문서가 정답
                 # (Distractor인 Child 문서는 오답)
                relevant_node_ids = {target_node_id}

            elif q_type == "IMPLEMENTATION_DECOY":
                # Implementation Decoy: 의도는 Specific Action(Child)이므로, 해당 노드(Child)의 문서가 정답
                # (Distractor인 Parent 문서는 오답)
                relevant_node_ids = {target_node_id}
            
            else:
                 # Default fallback if any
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
