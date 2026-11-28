# paraphrase.py
import csv
import os
import requests
import pandas as pd
from config import *

def paraphrase_one(text, required_words, n):
    req_txt = "，".join(required_words)
    prompt = f"""
原句：{text}
句子里面必须包含这些词：{req_txt}
生成{n}条普通人日常口语说法，不能改变动作、房间、灯光模式，不能新增别的控制对象。
每行一条，只输出句子，不要编号、不要解释。
"""
    try:
        resp = requests.post(OLLAMA_URL, json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False
        }, timeout=30)
    except Exception as e:
        print(f"请求异常 {text} -> {e}")
        return []
    if resp.status_code != 200:
        return []
    raw = resp.json()["response"]
    lines = [x.strip() for x in raw.splitlines() if x.strip()]
    valid = []
    for l in lines:
        ok = all(w in l for w in required_words)
        if ok:
            valid.append(l)
    return valid

if __name__ == "__main__":
    df = pd.read_csv(TEMPLATE_CSV, encoding="utf-8")
    out_rows = []
    sample_id = 0
    for _, row in df.iterrows():
        base_text = row["text"]
        req_words = row["required_words"].split("|")
        variants = paraphrase_one(base_text, req_words, PARAPHRASE_PER_SENT)
        # 原句 + 变体
        for sent in [base_text] + variants:
            out_rows.append({
                "sample_id": sample_id,
                "text": sent,
                "action": row["action"],
                "room_mask": row["room_mask"],
                "mode_mask": row["mode_mask"],
                "act_text": row["act_text"],
                "room_desc": row["room_desc"],
                "mode_name": row["mode_name"]
            })
            sample_id += 1
    os.makedirs(os.path.dirname(PARAPHRASE_CSV), exist_ok=True)
    with open(PARAPHRASE_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "sample_id", "text", "action", "room_mask", "mode_mask",
            "act_text", "room_desc", "mode_name"
        ])
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"扩写完成，输出：{PARAPHRASE_CSV}，共 {len(out_rows)} 条")
