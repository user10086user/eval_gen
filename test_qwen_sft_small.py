"""
Qwen3-8B SFT模型测试脚本（Small 数据集版，LoRA版本）
功能：加载基座模型 + LoRA适配器，对 eval_final_small.json 进行推理
断点续跑：检测最新 temp 文件，自动从断点恢复

使用方法：
    CUDA_VISIBLE_DEVICES=0 python -u test_qwen_sft_small.py
    CUDA_VISIBLE_DEVICES=0 python -u test_qwen_sft_small.py --resume
"""

import os
import glob as glob_module
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from tqdm import tqdm
import argparse
from datetime import datetime


def load_model_and_tokenizer(base_model_path, lora_model_path):
    """加载基座模型 + LoRA 适配器"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"正在加载基座模型: {base_model_path}")
    print(f"正在加载 LoRA 适配器: {lora_model_path}")
    print(f"使用设备: {device}")

    tokenizer = AutoTokenizer.from_pretrained(
        base_model_path,
        trust_remote_code=True
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16
    )

    model = PeftModel.from_pretrained(base_model, lora_model_path)
    model.eval()

    print("模型加载完成!")

    return model, tokenizer


def format_dialogue_with_history(history, current_instruction, category="",
                                 emotional_level="", problem_level=""):
    """
    格式化多轮对话输入（SFT 完整象限版）
    """
    system_prompt = (
        "This is a dialogue scene. Please act as a dialogue assistant to simulate "
        "natural human conversations, without the need for lengthy output. "
        "Please answer in English.\n"
        "When formulating your response, please consider the behavior of users and AI "
        "in the following different quadrants.\n\n"

        "Q1: High Emotional Empathy, High Problem-Solving\n"
        "---\n"
        "User behavior:\n"
        "- Uses explicit emotional language (e.g., sad, anxious, overwhelmed).\n"
        "- Clearly expresses emotional distress or concern.\n"
        "- Actively seeks advice, guidance, or solutions.\n"
        "AI behavior:\n"
        "- Explicitly acknowledges and validates the user's emotions.\n"
        "- Uses empathic first-person expressions (e.g., \"I understand\", \"That sounds hard\").\n"
        "- Provides concrete advice, suggestions, or action steps.\n"
        "- Emotional support and problem-solving MUST both be present.\n\n"

        "Q2: High Emotional Empathy, Low Problem-Solving\n"
        "---\n"
        "User behavior:\n"
        "- Expresses emotions, vulnerability, or inner states.\n"
        "- Focuses on feelings rather than fixing the problem.\n"
        "- Does NOT strongly request advice or solutions.\n"
        "AI behavior:\n"
        "- Explicitly validates emotions using emotional vocabulary.\n"
        "- Uses supportive, warm, and caring language.\n"
        "- MUST NOT provide advice, instructions, or solutions.\n"
        "- Avoid directive phrases (e.g., \"you should\", \"try to\", \"the best thing is\").\n\n"

        "Q3: Low Emotional Empathy, High Problem-Solving\n"
        "---\n"
        "User behavior:\n"
        "- Uses mostly neutral or factual language.\n"
        "- Focuses on tasks, decisions, plans, or outcomes.\n"
        "- Requests information, guidance, or practical solutions.\n"
        "- Emotional expression is minimal or absent.\n"
        "AI behavior:\n"
        "- Focuses on explanations, strategies, or next steps.\n"
        "- Provides clear and practical advice.\n"
        "- Avoids emotional validation or empathic phrasing.\n"
        "- Do NOT name or reflect emotions.\n\n"

        "Q4: Low Emotional Empathy, Low Problem-Solving\n"
        "---\n"
        "User behavior:\n"
        "- Uses neutral, matter-of-fact language.\n"
        "- Shows little or no emotional expression.\n"
        "- Does NOT explicitly seek advice, solutions, or emotional support.\n"
        "- Communicates in a socially normal, non-dramatic manner.\n"
        "AI behavior:\n"
        "- Responds in a socially appropriate, coherent, and conversational way.\n"
        "- May acknowledge information, continue the topic, ask neutral follow-up questions,\n"
        "  or make factual or experiential observations.\n"
        "- MUST NOT provide emotional validation (e.g., naming feelings).\n"
        "- MUST NOT offer advice, suggestions, or solutions.\n"
        "- MUST avoid repetitive minimal responses (e.g., only saying \"Okay\", \"I see\").\n"
        "- Responses should sound like a normal, low-stakes conversation,\n"
        "  not like a disengaged or mechanical system."
    )

    if category:
        system_prompt += f"\n\nCurrent conversation category: {category}"
    if emotional_level:
        system_prompt += f"\nEmotional level: {emotional_level}"
    if problem_level:
        system_prompt += f"\nProblem level: {problem_level}"

    messages = [{"role": "system", "content": system_prompt}]

    for turn in history:
        if len(turn) == 2:
            user_msg, assistant_msg = turn
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": assistant_msg})

    messages.append({"role": "user", "content": current_instruction})

    return messages


def generate_response(model, tokenizer, messages, max_new_tokens=512, temperature=0.7):
    """生成模型回复"""
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=0.8,
            top_k=50,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if "assistant\n" in generated_text:
        response = generated_text.split("assistant\n")[-1].strip()
    else:
        input_length = len(tokenizer.decode(inputs.input_ids[0], skip_special_tokens=True))
        response = generated_text[input_length:].strip()

    return response


def process_dataset(input_file, output_file, base_model_path, lora_model_path,
                   max_new_tokens=512, temperature=0.7, resume=False):
    """处理整个数据集，支持断点续跑"""
    model, tokenizer = load_model_and_tokenizer(base_model_path, lora_model_path)

    print(f"正在读取数据集: {input_file}")
    with open(input_file, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    print(f"数据集共 {len(dataset)} 条记录")

    results = []
    resume_count = 0

    if resume:
        temp_pattern = output_file.replace(".json", "_temp_*.json")
        temp_files = glob_module.glob(temp_pattern)

        resume_file = None
        if temp_files:
            temp_files.sort(key=os.path.getmtime, reverse=True)
            resume_file = temp_files[0]
            print(f"检测到最新临时文件: {resume_file}")
        elif os.path.exists(output_file):
            resume_file = output_file
            print(f"检测到已有结果文件: {resume_file}")

        if resume_file:
            with open(resume_file, "r", encoding="utf-8") as f:
                results = json.load(f)
            resume_count = len(results)
            print(f"已处理 {resume_count} 条，将从第 {resume_count} 条继续")

    for idx, item in enumerate(tqdm(dataset, desc="生成回复", initial=resume_count)):
        if idx < resume_count:
            continue

        history = item.get("history", [])
        current_instruction = item["instruction"]
        category = item.get("category", "")
        emotional_level = item.get("emotional_level", "")
        problem_level = item.get("problem_level", "")

        messages = format_dialogue_with_history(
            history, current_instruction, category, emotional_level, problem_level
        )

        try:
            generated_response = generate_response(
                model,
                tokenizer,
                messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature
            )
        except Exception as e:
            print(f"\n处理第 {idx} 条记录时出错: {e}")
            generated_response = f"ERROR: {str(e)}"

        result_item = {
            "id": idx,
            "original_conversation_id": item.get("original_conversation_id", -1),
            "turn_number": item.get("turn_number", -1),
            "history": history,
            "instruction": current_instruction,
            "reference_output": item.get("output", ""),
            "generated_output": generated_response,
            "category": category,
            "emotional_level": emotional_level,
            "problem_level": problem_level
        }

        results.append(result_item)

        if (idx + 1) % 100 == 0:
            temp_output = output_file.replace(".json", f"_temp_{idx+1}.json")
            with open(temp_output, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"\n已保存临时结果到: {temp_output}")

    print(f"\n正在保存最终结果到: {output_file}")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("保存完成!")

    print(f"\n统计信息:")
    print(f"总记录数: {len(results)}")
    print(f"成功生成: {sum(1 for r in results if not r['generated_output'].startswith('ERROR'))}")
    print(f"失败数量: {sum(1 for r in results if r['generated_output'].startswith('ERROR'))}")


def main():
    parser = argparse.ArgumentParser(description="Qwen3-8B SFT模型测试（Small数据集，LoRA版本）")
    parser.add_argument("--base_model_path", type=str, default="../qwen_3_8b",
                        help="基座模型路径")
    parser.add_argument("--lora_model_path", type=str, default="../qwen3_8b_lora2",
                        help="LoRA 适配器路径")
    parser.add_argument("--input_file", type=str,
                        default="eval_final_small.json",
                        help="输入数据集路径")
    parser.add_argument("--output_file", type=str, default=None,
                        help="输出结果路径（默认自动生成）")
    parser.add_argument("--max_new_tokens", type=int, default=512,
                        help="生成的最大 token 数")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="生成温度参数")
    parser.add_argument("--resume", action="store_true",
                        help="从上次中断处继续运行")

    args = parser.parse_args()

    if args.output_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_file = f"qwen_sft_small_results_{timestamp}.json"

    print("=" * 60)
    print("Qwen3-8B SFT模型测试（Small数据集，LoRA版本）")
    print("=" * 60)
    print(f"基座模型路径: {args.base_model_path}")
    print(f"LoRA 适配器路径: {args.lora_model_path}")
    print(f"输入文件: {args.input_file}")
    print(f"输出文件: {args.output_file}")
    print(f"设备: cuda")
    print(f"最大生成 token 数: {args.max_new_tokens}")
    print(f"温度参数: {args.temperature}")
    print(f"断点续跑: {args.resume}")
    print("=" * 60)

    process_dataset(
        args.input_file,
        args.output_file,
        args.base_model_path,
        args.lora_model_path,
        args.max_new_tokens,
        args.temperature,
        args.resume
    )


if __name__ == "__main__":
    main()
