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
        Generates descriptions using a Depth-Adaptive Strategy.
        """
        if node is None:
            node = self.root
        
        # Calculate Depth
        depth = 0
        temp = node
        path_nodes = []
        while temp:
            path_nodes.append(temp.name)
            temp = temp.parent
            if temp: depth += 1
        path_str = " > ".join(reversed(path_nodes))
        
        parent_name = node.parent.name if node.parent else "Scientific Knowledge"
        
        print(f"📝 Generating Description for: {node.name} (Depth {depth})")

        # ==============================================================================
        # STRATEGY SWITCH: Abstraction Level based on Depth
        # ==============================================================================
        
        if depth == 0:
            # ---------------------------------------------------------
            # LEVEL 0: ROOT (High Abstraction, Universal Principles)
            # ---------------------------------------------------------
            aspects = [
                "Fundamental Definition (Universal scope, not specific implementations)",
                "Core Theoretical Paradigm (The 'Why' and 'How' at a high level)",
                "Global Scope & Significance (Broad impact on science/math)"
            ]
            system_role = "You are a Distinguished Professor explaining the Grand Unified Theory of this field."
            
            constraints = [
                "DO NOT mention specific hyperparameters (e.g., '128 units', '0.01 learning rate').",
                "DO NOT mention specific algorithm names (e.g., 'ResNet', 'Adam') unless they represent a whole paradigm.",
                "DO NOT mention code-level implementation details.",
                "Focus on axioms, fundamental theorems, and universal properties.",
                "Use broad, encompassing terminology."
            ]
            
            anchoring_instruction = "" # Root doesn't need to anchor to a parent

        elif depth < CONFIG["max_depth"]:
            # ---------------------------------------------------------
            # LEVEL 1: INTERMEDIATE (Structural, Categorical)
            # ---------------------------------------------------------
            aspects = [
                "Taxonomic Positioning (How this fits within the Parent field)",
                "Primary Methodology/Approach (Structural logic)",
                "Key Distinction (What separates this from other branches)"
            ]
            system_role = "You are a Senior Editor of a Scientific Encyclopedia."
            
            constraints = [
                "DO NOT get bogged down in singular experiments or edge cases.",
                "Avoid overly specific numbers or arbitrary constants.",
                "Focus on the structural differences between this field and its siblings.",
                "Maintain a balance between theory and practice."
            ]
            
            anchoring_instruction = f"The first sentence MUST explicitly mention how '{node.name}' is a major branch of '{parent_name}'."

        else:
            # ---------------------------------------------------------
            # LEVEL 2+: LEAF (Specific, Concrete, Technical)
            # ---------------------------------------------------------
            aspects = [
                "Specific Implementation Mechanism (Step-by-step logic)",
                "Precise Mathematical/Logical Constraints (Formulas & Bounds)",
                "Edge Cases & Failure Modes (Where exactly this breaks)"
            ]
            system_role = "You are a Technical Engineer focusing on implementation details."
            
            constraints = [
                "Use PRECISE technical jargon unique to this sub-topic.",
                "You MAY use specific numbers, constants, or constraints (e.g., 'epsilon < 0.01').",
                "Differentiate clearly from sibling concepts.",
                "Avoid generic descriptions."
            ]
            
            anchoring_instruction = f"The first sentence MUST define '{node.name}' as a specific realization/instance of '{parent_name}'."

        # ==============================================================================
        
        aspects_str = "\n".join([f"{i+1}. {a}" for i, a in enumerate(aspects)])
        constraints_str = "\n".join([f"- {c}" for c in constraints])

        prompt = (
            f"Target Concept: '{node.name}'\n"
            f"Hierarchy Context: {path_str}\n"
            f"Depth Level: {depth} (0=Root, Higher=More Specific)\n\n"
            
            "CONSTRAINTS:\n"
            f"{constraints_str}\n\n"
            
            "ANCHORING RULE:\n"
            f"{anchoring_instruction}\n\n"
            
            "Task: Generate exactly 3 sentences corresponding to these aspects:\n"
            f"{aspects_str}\n\n"
            "Output (3 lines):"
        )
        
        system_prompt = (
            f"{system_role} "
            "Write with academic rigor. "
            "Ensure the level of abstraction matches the Depth Level provided."
        )

        res = self.llm.generate(prompt, system_prompt)
        
        # Parsing logic (Same as before)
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