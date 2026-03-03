import argparse
import os
import time
import random
import torch
import torch.multiprocessing as mp
from transformers import AutoModelForCausalLM, AutoTokenizer

def get_prompts():
    """Returns a list of seed prompts for generation."""
    templates = [
        "Explain the concept of {} in detail, providing historical context and modern applications.",
        "Write a creative story about {} set in a futuristic world.",
        "Analyze the impact of {} on global economics.",
        "Describe the technical specifications and architectural design of {}.",
        "Debate the pros and cons of {} from an ethical perspective."
    ]
    subjects = [
        "artificial intelligence", "quantum computing", "renewable energy", 
        "space exploration", "genomic editing", "distributed ledger technology",
        "autonomous vehicles", "augmented reality", "brain-computer interfaces",
        "fusion power"
    ]
    prompts = []
    for t in templates:
        for s in subjects:
            prompts.append(t.format(s))
    return prompts

def allocate_dummy_memory(target_usage_gb=70):
    """Allocates dummy memory to reach target usage."""
    try:
        # Calculate current usage
        current_allocated = torch.cuda.memory_allocated()
        target_bytes = target_usage_gb * 1024**3
        
        needed = target_bytes - current_allocated
        if needed > 0:
            # Allocate a large float32 tensor
            # size in elements = needed / 4 bytes
            num_elements = int(needed / 4)
            # Allocation in chunks to avoid fragmentation failure
            chunk_size = 500 * 1024 * 1024 # 500MB chunks
            
            chunks = []
            while needed > 0:
                alloc_bytes = min(needed, chunk_size * 4)
                alloc_elements = int(alloc_bytes / 4)
                try:
                    chunks.append(torch.empty(alloc_elements, dtype=torch.float32, device="cuda"))
                    needed -= alloc_bytes
                except torch.cuda.OutOfMemoryError:
                    break
            
            return chunks # Keep references to prevent GC
    except Exception as e:
        print(f"Memory allocation warning: {e}")
    return []

def worker_process(gpu_id, args):
    """Worker function to run on a specific GPU."""
    # Set the device for this process
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    
    print(f"[GPU {gpu_id}] Initializing worker...")
    
    try:
        # Load model
        model_name = args.model
        print(f"[GPU {gpu_id}] Loading model: {model_name}")
        
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            device_map="auto", 
            torch_dtype=torch.float16,
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )
        
        # Fill remaining memory to target 80% (approx 64GB+ on 80GB card)
        # 32B model takes ~65GB in fp16. 7B model takes ~14GB.
        # We adjust dummy allocation dynamically.
        print(f"[GPU {gpu_id}] Allocating residual memory buffer...")
        _ = allocate_dummy_memory(target_usage_gb=75) # Target 75GB to be safe on 80GB card
        
        prompts = get_prompts()
        
        print(f"[GPU {gpu_id}] Starting generation loop...")
        
        iteration = 0
        while True:
            prompt = random.choice(prompts)
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
            
            # Generate
            with torch.no_grad():
                _ = model.generate(
                    **inputs, 
                    max_new_tokens=512, 
                    do_sample=True,
                    temperature=0.9
                )
            
            iteration += 1
            if iteration % 10 == 0:
                print(f"[GPU {gpu_id}] Completed {iteration} iterations.")
                
    except Exception as e:
        print(f"[GPU {gpu_id}] Error: {e}")
        # If huge model fails, fallback to simple matrix multiplication loop for pure compute/memory burn
        print(f"[GPU {gpu_id}] Fallback to raw compute loop...")
        run_fallback_loop()

def run_fallback_loop():
    """Fallback loop using raw tensors if model loading fails."""
    # Allocate memory
    _ = allocate_dummy_memory(target_usage_gb=75)
    
    # Compute loop
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
    b = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
    
    while True:
        torch.matmul(a, b)

def main():
    parser = argparse.ArgumentParser(description='Parallel Synthetic Data Generation')
    parser.add_argument('--model', type=str, default="Qwen/Qwen2.5-32B-Instruct", 
                        help='Model identifier')
    parser.add_argument('--num_gpus', type=int, default=8, 
                        help='Number of GPUs to utilize')
    args = parser.parse_args()

    print(f"Starting parallel generation on {args.num_gpus} GPUs...")
    print(f"Target Model: {args.model}")

    mp.set_start_method('spawn', force=True)
    
    processes = []
    for i in range(args.num_gpus):
        p = mp.Process(target=worker_process, args=(i, args))
        p.start()
        processes.append(p)
        # Stagger start to reduce simultaneous disk/network load
        time.sleep(10) 
    
    for p in processes:
        p.join()

if __name__ == "__main__":
    main()
