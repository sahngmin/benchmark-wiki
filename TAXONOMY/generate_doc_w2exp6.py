import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import uuid
import re
import os
import json
import random

# ==========================================
# 1. Configuration
# ==========================================
CONFIG = {
    "root_node": "Deep Learning",
    "max_depth": 2,
    "branching_factor": 2,
    "model_id": "Qwen/Qwen3-4B",
    # "model_id": "Qwen/Qwen3-30B-A3B-Instruct-2507",
}

# ==========================================
# 2. LLM Wrapper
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
            max_new_tokens=4096,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=self.tokenizer.eos_token_id
        )

    def _strip_think(self, text: str) -> str:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"</?think>", "", text, flags=re.IGNORECASE)
        # Remove conversational fillers
        conversation_starters = r"(?:Okay|Let's|The user|First|To write|Here|Sure|Alright|I need to)"
        pattern = rf"^\s*\d*\s*{conversation_starters}.+?(\n\s*\n)"
        while re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE):
            text = re.sub(pattern, "", text, count=1, flags=re.DOTALL | re.IGNORECASE)
        return text.strip()

    def _strip_bold(self, text: str) -> str:
        cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
        return cleaned.replace("**", "")

    def generate(self, prompt: str, system_prompt: str) -> str:
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
        formatted = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        outputs = self.pipe(formatted, do_sample=True)
        return self._strip_bold(self._strip_think(outputs[0]["generated_text"][len(formatted):])).strip()

# ==========================================
# 3. Tree Topology
# ==========================================
class Node:
    def __init__(self, name: str, parent=None):
        self.id = str(uuid.uuid4())[:8]
        self.name = name
        self.parent = parent
        self.children = []
        self.description = []

    def add_child(self, child_node):
        self.children.append(child_node)

# ==========================================
# 4. Scalable Data Generator (Depth-Aware)
# ==========================================
class BenchmarkGenerator:
    def __init__(self, llm: HuggingFaceLLM):
        self.llm = llm
        self.root = None
        self.nodes_map = {}

    def expand_taxonomy(self, current_node: Node, current_depth: int):
        if current_node.parent is None:
            self.root = current_node
        self.nodes_map[current_node.id] = current_node
        
        if current_depth >= CONFIG["max_depth"]:
            return

        path_nodes = []
        temp = current_node
        while temp:
            path_nodes.append(temp.name)
            temp = temp.parent
        path_str = " > ".join(reversed(path_nodes))

        print(f"🌱 Expanding Taxonomy: {path_str} (Depth {current_depth})")

        taxonomy_system_prompt = (
            "You are a Lead Taxonomy Architect. "
            "Create distinct, orthogonal sub-categories that represent the primary branches of the parent field. "
            "Use standard academic terminology."
        )

        prompt = (
            f"Context: {path_str}\n"
            f"Target: '{current_node.name}'\n"
            f"Task: Dissect '{current_node.name}' into exactly {CONFIG['branching_factor']} distinct sub-categories.\n"
            "Constraints:\n"
            "1. Mutually exclusive concepts.\n"
            "2. No repetition of parent name.\n"
            "3. Output ONLY a Python list of strings.\n"
            f"Example: ['Concept A', 'Concept B']\n"
            "Generate:"
        )
        res = self.llm.generate(prompt, taxonomy_system_prompt)
        try:
            match = re.search(r"\[.*?\]", res, re.DOTALL)
            sub_fields = eval(match.group(0)) if match else eval(res)
        except:
            sub_fields = [f"{current_node.name} Type {i+1}" for i in range(CONFIG['branching_factor'])]

        for field_name in sub_fields:
            child_node = Node(field_name, parent=current_node)
            current_node.add_child(child_node)
            self.expand_taxonomy(child_node, current_depth + 1)

    def generate_definitions(self, node: Node = None):
        """
        Generates descriptions using 'Sibling-Aware Mutual Exclusivity'.
        Removes hard-coding, enforces strict semantic boundaries against siblings.
        """
        if node is None:
            node = self.root
        
        # 1. Topology Context Calculation
        depth = 0
        temp = node
        path_nodes = []
        while temp:
            path_nodes.append(temp.name)
            temp = temp.parent
            if temp: depth += 1
        path_str = " > ".join(reversed(path_nodes))
        
        parent_name = node.parent.name if node.parent else "Scientific Knowledge"

        # 2. Sibling Awareness (The Key Logic)
        # 현재 노드의 형제들을 찾아서 '배제해야 할 대상'으로 정의합니다.
        siblings = []
        if node.parent:
            siblings = [n.name for n in node.parent.children if n.id != node.id]
        
        sibling_constraint = ""
        if siblings:
            sibling_str = ", ".join([f"'{s}'" for s in siblings])
            sibling_constraint = (
                f"CONTEXTUAL EXCLUSION: This concept co-exists with sibling fields: [{sibling_str}].\n"
                f"CRITICAL RULE: You must define '{node.name}' such that it is SEMANTICALLY DISJOINT from its siblings.\n"
                f"- Do NOT overlap with the core mechanisms or terminology typical of the siblings.\n"
                f"- Focus exclusively on the unique traits that make '{node.name}' distinct."
            )

        print(f"📝 Generating Description for: {node.name} (Depth {depth}) | Siblings: {len(siblings)}")

        # ==============================================================================
        # PROMPT ENGINEERING
        # ==============================================================================
        
        # 공통 제약 사항 (자연스러운 어조 유지)
        common_constraints = (
            "Write in a strictly objective, academic tone.\n"
            "Avoid meta-commentary (e.g., 'In this section', 'As mentioned').\n"
            "Do NOT use the format 'Parent -> Child'. Write natural sentences."
        )

        if depth == 0:
            # [Root: The Axioms]
            system_role = "You are a Foundational Theorist."
            task_instruction = (
                f"Define the universal axioms of '{node.name}'.\n"
                "Use broad, abstract terminology that encompasses all possible sub-fields."
            )

        elif depth < CONFIG["max_depth"]:
            # [Intermediate: The Bridge]
            system_role = "You are a Domain Architect."
            task_instruction = (
                f"Define '{node.name}' as a structural component of '{parent_name}'.\n"
                "1. Connect: Explain how '{node.name}' fulfills the theoretical goals of '{parent_name}'.\n"  # 수직 연결 강화
                "2. Distinguish: Define the specific scope that separates it from siblings.\n"
                "3. Goal: State the architectural output."
            )

        else:
            # [Leaf: The Implementation] - 여기가 핵심 수정 포인트
            system_role = "You are a Kernel Engineer."
            task_instruction = (
                f"Provide the low-level implementation details of '{node.name}'.\n"
                "CRITICAL INSTRUCTION FOR RETRIEVAL CONSISTENCY:\n"
                f"1. **The Anchor**: The first clause MUST explicitly state that '{node.name}' is an implementation of the '{parent_name}' mechanism. (This bridges the semantic gap).\n"
                f"2. **The Divergence**: Immediately after, use HIGHLY SPECIFIC jargon, math, or logic that is strictly unique to '{node.name}' and never found in sibling fields.\n" 
                "3. **The Limit**: Describe a technical constraint specific only to this implementation."
            )
        # ==============================================================================
        
        prompt = (
            f"Concept: {node.name}\n"
            f"Parent Field: {parent_name}\n\n"
            
            "EXCLUSION CONSTRAINTS:\n"
            f"{sibling_constraint}\n\n"
            
            "GENERAL CONSTRAINTS:\n"
            f"{common_constraints}\n\n"
            
            "TASK:\n"
            f"{task_instruction}\n\n"
            
            "Output exactly 3 natural but dense sentences:"
        )
        
        res = self.llm.generate(prompt, system_role)
        
        # 후처리 로직 (문장 분리)
        raw_lines = [line.strip() for line in res.strip().split('\n') if line.strip()]
        clean_lines = [re.sub(r"^[\d\-\.\)\s]+", "", line) for line in raw_lines]
        
        if len(clean_lines) < 3 and len(clean_lines) > 0:
             split_sentences = re.split(r'(?<=[.!?])\s+', " ".join(clean_lines))
             clean_lines = [s.strip() for s in split_sentences if len(s.strip()) > 10]

        node.description = clean_lines[:3] if len(clean_lines) >= 3 else clean_lines

        for child in node.children:
            self.generate_definitions(child)

    def save_benchmark(self, output_dir: str):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        tax_path = os.path.join(output_dir, "taxonomy.txt")
        with open(tax_path, "w", encoding="utf-8") as f:
            self.print_taxonomy(self.root, file=f)
            
        docs = []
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
                for child in curr.children:
                    queue.append((child, depth + 1))
                
        docs_path = os.path.join(output_dir, "docs.json")
        with open(docs_path, "w", encoding="utf-8") as f:
            json.dump(docs, f, indent=2, ensure_ascii=False)
        print(f"💾 Saved {len(docs)} nodes to {docs_path}")

    def print_taxonomy(self, node: Node = None, depth: int = 0, file=None):
        if node is None: node = self.root
        if not node: return
        line = f"{'    ' * depth}{'└─ ' if depth > 0 else ''}{node.name}"
        print(line)
        if file: file.write(line + "\n")
        for child in node.children:
            self.print_taxonomy(child, depth + 1, file=file)

# ==========================================
# 5. Execution
# ==========================================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_node", type=str, default="Deep Learning")
    parser.add_argument("--max_depth", type=int, default=2)
    parser.add_argument("--branch", type=int, default=2)
    parser.add_argument("--output_dir", type=str, default="w2exp6_benchmark")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    CONFIG["root_node"] = args.root_node
    CONFIG["max_depth"] = args.max_depth
    CONFIG["branching_factor"] = args.branch

    llm = HuggingFaceLLM(CONFIG["model_id"])
    generator = BenchmarkGenerator(llm)
    
    root = Node(CONFIG["root_node"])
    generator.expand_taxonomy(root, current_depth=0)
    
    print("\n🚀 Starting Depth-Adaptive Content Generation...")
    generator.generate_definitions(root)
    
    generator.save_benchmark(args.output_dir)
