import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import uuid
import re
import os
import json
import random


# ==========================================
# 1. Configuration & Persona
# ==========================================
CONFIG = {
    "root_node": "Deep Learning",
    "max_depth": 3,           # 트리 깊이 (루트 -> 자식 -> 손자)
    "branching_factor": 3,    # 노드당 하위 분야 개수
    "model_id": "Qwen/Qwen3-4B", # Colab용 경량 모델
    # "model_id": "Qwen/Qwen3-30B-A3B-Instruct-2507",
}

# ASPECTS Design for Maximize Topological Distance
# Strategy: Focus on 'Intrinsic' properties rather than 'Relational' ones.
# Avoid: 'Comparisons', 'Connections', 'Broad History' (which overlaps with parent).
# Prefer: 'Specific Constraints', 'Internal Logic', 'Unique Failure Modes'.
# NOTE: We generate 3 sentences per node, so we keep 3 orthogonal aspects.
ASPECTS = [
    "Rigorous Mathematical/Theoretical Definition (Axioms & Formulas)", 
    "Distinct Internal Mechanism (Step-by-step operation, strictly internal)", 
    "Exclusive Constraints & Boundary Conditions (Where this breaks)",
]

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


# ==========================================
# 3. Tree Topology Manager
# ==========================================
class Node:
    def __init__(self, name: str, parent=None):
        self.id = str(uuid.uuid4())[:8] # 고유 ID
        self.name = name
        self.parent = parent # 부모 Node 객체
        self.children = []   # 자식 Node 객체 리스트
        self.description = [] # 노드 본연의 설명 (5문장)

    def add_child(self, child_node):
        self.children.append(child_node)


# ==========================================
# 4. Scalable Data Generator
# ==========================================
class BenchmarkGenerator:
    def __init__(self, llm: HuggingFaceLLM):
        self.llm = llm
        self.root = None
        self.nodes_map = {} # node_id -> Node object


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
            "Your critical directive is to enforce 'Sibling Consistency' and 'Semantic Divergence'. "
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
            "4. **Maximum Vocabulary Divergence**: Sub-categories should utilize distinct technical vocabularies. Avoid splitting purely by modifiers. Prefer splits that introduce new nouns and verbs.\n"
            "5. **Technical Precision**: Use standard academic terminology found in top-tier conference proceedings (NeurIPS/ICML).\n"
            "6. **Avoid Generics**: Ban terms like 'General', 'Basics', 'Overview', 'Advanced', 'Future Trends'.\n\n"
            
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

    def generate_definitions(self, node: Node = None):
        """
        트리를 순회하며 각 노드에 대해 자식 노드와의 개념 중첩을 피하는 3문장의 설명을 생성.
        """
        if node is None:
            node = self.root
        
        # 1. 자식 노드 이름 수집 (제외 대상)
        child_names = [child.name for child in node.children]
        
        # 2. 부모 문맥 경로 & 형제 노드 수집
        path_nodes = []
        temp = node
        while temp:
            path_nodes.append(temp.name)
            temp = temp.parent
        path_str = " > ".join(reversed(path_nodes))
        
        # Collect siblings (children of the same parent, excluding self)
        siblings = []
        if node.parent:
            siblings = [child.name for child in node.parent.children if child.name != node.name]
        
        print(f"📝 Generating Description for: {node.name}")
        print(f"   - Avoiding Children: {child_names}")
        print(f"   - Avoiding Siblings: {siblings}")

        # Use all discriminative aspects to ensure structural consistency but semantic distinctness
        selected_aspects = ASPECTS 
        aspects_list_str = "\n".join([f"{i+1}. {aspect}" for i, aspect in enumerate(selected_aspects)])

        # 3. 프롬프트 작성 (Hybrid: Strict Perspectives + Simple Format)
        system_prompt = (
            "You are a Specialist in Technical Distinctions. "
            "Your goal is to write definitions so specific that they CANNOT apply to any sibling or parent concepts. "
            "Maximize the 'Information Entropy' of the text by using high-density technical jargon unique to this specific node. "
            "AVOID generic academic fillers like 'comprehensive', 'various', 'key aspect', or 'in the field of'. "
            "Sentences must remain natural and fluent; avoid unnatural repetition of the concept name purely for keyword matching."
        )
        
        avoid_instruction = ""
        constraints = []
        
        if child_names:
            constraints.append(f"Do NOT explain these specific sub-topics (Children): {child_names}. Focus on the general parent concept.")
            
        if siblings:
            constraints.append(f"Do NOT confuse with or explain these related concepts (Siblings): {siblings}. Focus strictly on '{node.name}'s unique identity.")
            
        if constraints:
            avoid_instruction = "SCOPE CONSTRAINTS:\n" + "\n".join([f"- {c}" for c in constraints])
        else:
            avoid_instruction = "Focus strictly on this specific topic."

        prompt = (
            f"Target Concept: '{node.name}'\n"
            f"Parent Context: {path_str} (Reference ONLY. DO NOT mention these parent terms in the output.)\n\n"
            
            f"{avoid_instruction}\n\n"
            
            "CRITICAL WRITING RULES (To maximize semantic distance):\n"
            "1. **Ban Generic Terms**: Do NOT use broad terms like 'system', 'method', 'technique', 'approach', 'data', 'algorithm' unless modified by a specific technical adjective (e.g., 'Stochastic Gradient Descent' is okay, 'Optimization method' is BAD).\n"
            "2. **Unique Vocabulary**: Use nouns and verbs that are EXCLUSIVE to '{node.name}'. If a word fits a sibling node, find a more specific synonym.\n"
            "3. **No Bridging**: Do NOT explain how this concept fits into the broader field of {path_nodes[-1] if path_nodes else 'the root'}. Treat it as an isolated mathematical/theoretical entity.\n"
            "4. **Clear Subjects without Keyword Stuffing**: Prefer explicit, self-contained noun phrases over vague pronouns like 'It', 'This', or 'They', but avoid repeating the concept name more than once per sentence.\n\n"
            
            "Task: Generate exactly 3 sentences based on these aspects:\n"
            f"{aspects_list_str}\n\n"
            "Content Requirements:\n"
            "1. Sentence 1 must address Perspective 1, Sentence 2 -> Perspective 2, Sentence 3 -> Perspective 3.\n"
            "2. **Self-Containment**: Each sentence must be fully understandable on its own without reading the previous ones.\n"
            "3. **Subject Clarity**: Make it clear in each sentence that you are talking about the target concept, either by name or by a precise, unambiguous noun phrase.\n"
            "4. Do NOT explicitly mention the perspective name (e.g., avoid 'From a historical perspective...'). Just state the fact directly.\n"
            "5. Tone must be purely informational, academic, and objective.\n\n"
            "Output Requirements:\n"
            "- Output exactly 3 lines.\n"
            "- One sentence per line. (Do NOT write a paragraph)\n"
            "Generate:\n"
        )

        res = self.llm.generate(prompt, system_prompt)
        
        # 4. 결과 파싱 (Line-based Parsing + Sentence Splitting Fallback)
        # 1차 시도: 줄바꿈 기준 분리
        raw_lines = [line.strip() for line in res.strip().split('\n') if line.strip()]
        
        clean_lines = []
        for line in raw_lines:
            # Remove leading numbers/bullets (e.g., "1. ", "- ")
            cleaned = re.sub(r"^[\d\-\.\)\s]+", "", line)
            clean_lines.append(cleaned)
            
        # 2차 시도: 만약 줄바꿈이 안 되어 있어서 문장 수가 부족하다면, 마침표 기준으로 분리 시도
        if len(clean_lines) < 3 and len(clean_lines) > 0:
            # 한 줄에 몰아 썼을 가능성이 높음 -> 문장 단위 분리
            text_blob = " ".join(clean_lines)
            # ". " 뒤에 대문자가 오는 패턴 등으로 문장 분리 (단순 split보다 정교하게)
            # 여기서는 간단히 ". "로 분리하되, 약어 등 예외는 무시 (완벽하진 않으나 Fallback용)
            split_sentences = re.split(r'(?<=[.!?])\s+', text_blob)
            clean_lines = [s.strip() for s in split_sentences if len(s.strip()) > 10]

        # 정확히 3문장이 안 나오면 보정
        if len(clean_lines) >= 3:
            sentences = clean_lines[:3]
        else:
            # 부족하면 있는 문장만 사용 (인위적 반복은 피함)
            sentences = clean_lines

        node.description = sentences
            
        # 5. 재귀 호출 (자식 노드 처리)
        for child in node.children:
            self.generate_definitions(child)

    def save_benchmark(self, output_dir: str):
        """생성된 Taxonomy와 문서를 저장"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        # 1. Taxonomy 저장 (taxonomy.txt)
        tax_path = os.path.join(output_dir, "taxonomy.txt")
        with open(tax_path, "w", encoding="utf-8") as f:
            self.print_taxonomy(self.root, file=f)
        print(f"💾 Saved Taxonomy to {tax_path}")
        
        # 2. Descriptions 저장 (docs.json)
        # 평탄화하여 저장 (Depth 정보 포함)
        docs = []
        # queue item: (node, depth)
        queue = [(self.root, 0)]
        while queue:
            curr, depth = queue.pop(0)
            if curr:
                parent_id = curr.parent.id if curr.parent else None
                docs.append({
                    "id": curr.id,
                    "title": curr.name,
                    "depth": depth,
                    "parent_id": parent_id,
                    "sentences": curr.description
                })
                # 자식들도 depth+1로 큐에 추가
                for child in curr.children:
                    queue.append((child, depth + 1))
                
        docs_path = os.path.join(output_dir, "docs.json")
        with open(docs_path, "w", encoding="utf-8") as f:
            json.dump(docs, f, indent=2, ensure_ascii=False)
        print(f"💾 Saved {len(docs)} node descriptions to {docs_path}")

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

# ==========================================
# 5. Execution Logic
# ==========================================
def parse_args():
    parser = argparse.ArgumentParser(description="Generate topo RAG benchmark.")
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
        "--output_dir",
        type=str,
        default="benchmark_output",
        help="Directory to save the generated output.",
    )
    return parser.parse_args()



if __name__ == "__main__":
    args = parse_args()

    # Override CONFIG with args
    CONFIG["root_node"] = args.root_node
    CONFIG["max_depth"] = args.max_depth
    CONFIG["branching_factor"] = args.branch

    # 1. Init
    llm = HuggingFaceLLM(CONFIG["model_id"])
    generator = BenchmarkGenerator(llm)
    
    # 2. Build Skeleton (Taxonomy)
    root = Node(CONFIG["root_node"])
    generator.expand_taxonomy(root, current_depth=1)
    
    # 3. Generate Descriptions (Content)
    print("\n🚀 Starting Content Generation (Avoiding Children Overlap)...")
    generator.generate_definitions(root)
    
    # 4. Save Results
    print(f"\n💾 Saving results to {args.output_dir}...")
    generator.save_benchmark(args.output_dir)
    generator.print_taxonomy()

