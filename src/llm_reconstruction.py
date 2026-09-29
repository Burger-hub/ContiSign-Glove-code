"""Structured gloss-to-text prompt and deterministic decoding."""
import re

import torch


def build_prompt(glosses):
    keywords = "，".join(glosses)
    system_prompt = (
        "你是一个专业的手语翻译助手。请将给定的手语关键词序列重组为自然、通顺的中文口语句子。\n"
        "核心规则：\n"
        "1. **禁止英文**：无论如何，绝对不要输出任何英文字母！\n"
        "2. **忠实原意**：\n"
        "   - 输入里没有“不”，绝对不要输出“不”！\n"
        "   - 不要随意添加“我觉得”、“看起来”等主观词汇。\n"
        "3. **识别所属关系**：当【人称代词(我/你)】紧跟【称谓(妈妈/老师)】时，必须翻译为“我的/你的...”，绝不能翻译为“我是...”。\n"
        "4. **补全动词**：如果句子缺少谓语，请补充“是”、“在”或“觉得”。"
        "(例如：现在晚上 -> 现在是晚上)。\n"
        "5. **严禁加戏**：绝对不要添加输入中不存在的人称（如“你的”）、情感建议（如“不要灰心”）或额外子句。只翻译字面意思！\n"
        "6. **调整语序**：将倒装的手语顺序调整为正常语序 (SVO)。\n"
        "7. **直接输出**：不要重复输入词汇，不要包含 '->' 符号，直接输出最终句子。"
    )
    few_shot_examples = (
        "示例：\n"
        "输入：大家，去，参观\n输出：大家去参观。\n\n"
        "输入：我，发烧，不，舒服\n输出：我发烧了，不舒服。\n\n"
        "输入：翻译，吃，苹果\n输出：翻译在吃苹果。\n\n"
        "输入：大家，不，灰心\n输出：大家不要灰心。\n\n"
        "输入：问题，我，知道\n输出：我知道这个问题。\n\n"
        "输入：妈妈，漂亮，很\n输出：妈妈很漂亮。\n\n"
        "输入：我，兴趣，有，画画\n输出：我有兴趣画画。\n"
    )
    return system_prompt, f"{few_shot_examples}\n输入：{keywords}\n输出："


def reconstruct(glosses, config, model_path=None):
    if not glosses:
        return ""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = model_path or config["model_id"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, trust_remote_code=True, local_files_only=bool(config["local_files_only"])
    )
    kwargs = {"dtype": dtype, "trust_remote_code": True,
              "local_files_only": bool(config["local_files_only"])}
    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map="auto" if device.type == "cuda" else None, **kwargs
    )
    if device.type != "cuda":
        model.to(device)
    model.eval()
    system_prompt, user_prompt = build_prompt(glosses)
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt")
    first_device = next(model.parameters()).device
    inputs = {k: v.to(first_device) for k, v in inputs.items()}
    with torch.no_grad():
        output_ids = model.generate(
            **inputs, max_new_tokens=int(config["max_new_tokens"]),
            num_beams=int(config["num_beams"]), do_sample=bool(config["do_sample"]),
            repetition_penalty=float(config["repetition_penalty"]),
            pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id,
        )
    generated = [out[len(inp):] for inp, out in zip(inputs["input_ids"], output_ids)]
    response = tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
    response = response.strip()
    response = re.sub(r".*?->\s*", "", response)
    response = re.sub(r".*?：\s*", "", response)
    return response.split("\n")[0].strip()
