# -*- coding: utf-8 -*-
"""ASR 语音内容核验：转录每条 wav，与标签三头做槽位级比对。

用途
----
结构化核查只能确认"标签字段和文件对得上"；本脚本用 ASR 回读音频内容，
核验"音频实际说的命令"是否等于标签（念错字 / 漏词 / 串到别的动作或房间）。

局限
----
* ASR 自身会出错，被判 review 的条目必须人工抽听复核，不能直接当成错标；
* 只能核验语音内容，查不了音频损坏 / 绑定非法（那部分已由结构化核查覆盖）；
* 短句、口音、强噪声下 ASR 误报率会升高。

比对规则
--------
先做归一化（去标点/语气词、别名归一），再逐槽位判断 ASR 是否包含对应词：
  房间：主卧/客厅/餐厅/走廊/次卧（含别名 卧室/大屋/小屋）
  动作：开灯/关灯/调亮度/切模式
  参数：无参数/调亮/调暗/夜灯/日灯/暖光（含别名 夜光/日光/暖灯）

用法
----
  # 核验真人 pilot
  python pipeline/s1e_asr_audit.py --labels pipeline/build/real_pilot/labels.csv \
      --out pipeline/build/asr_real_pilot.csv --model tiny

  # 分层抽样核验合成集（每类组合抽 n 条）
  python pipeline/s1e_asr_audit.py --labels pipeline/build/s1_tts/labels.csv \
      --out pipeline/build/asr_synth_sample.csv --model base --sample-per-class 8
"""
import argparse
import collections
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import audio_io
import common
import slots

# 别名归一（与 text_gen 一致）
ALIAS = {
    "卧室": "主卧", "大屋": "主卧",
    "小屋": "次卧",
    "夜光": "夜灯", "日光": "日灯", "暖灯": "暖光",
}
FILLERS = ["呃", "那个", "吧", "哦", "啊", "呢", "呀", "现在", "请",
           "帮我", "麻烦", "一下", "灯光"]
PUNCT = re.compile(r"[，。！？、,.!?~～\s]")

# 动作 / 参数关键词组
ACT_KW = {
    0: ["打开", "开灯", "开一下", "开"],
    1: ["关闭", "关掉", "关上", "关"],
    2: ["调亮", "调暗", "亮一点", "暗一点", "亮些", "暗些"],
    3: ["调成", "切换", "变成", "设置成", "模式"],
}
PAR_KW = {
    1: ["调亮", "亮一点"],
    2: ["调暗", "暗一点"],
    3: ["夜灯"],
    4: ["日灯"],
    5: ["暖光"],
}
ROOM_LIST = list(slots.ROOM_TEXT_BY_ID)


def normalize(text):
    import zhconv
    t = zhconv.convert(text, "zh-cn")  # 繁体 -> 简体
    t = PUNCT.sub("", t)
    for a, b in ALIAS.items():
        t = t.replace(a, b)
    for f in FILLERS:
        t = t.replace(f, "")
    return t


def has_any(text, kws):
    return any(k in text for k in kws)


def cer(a, b):
    """简单字符级编辑距离率（归一化后）。"""
    if not a:
        return 1.0
    n, m = len(a), len(b)
    dp = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i-1][j] + 1, dp[i][j-1] + 1,
                           dp[i-1][j-1] + (a[i-1] != b[j-1]))
    return dp[n][m] / max(n, m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", default="whisper", choices=["whisper", "paraformer"])
    ap.add_argument("--model", default="base", choices=["tiny", "base", "small", "medium"])
    ap.add_argument("--sample-per-class", type=int, default=0,
                    help=">0 时按 (房间,动作,参数) 分层抽样每类 n 条；0=全量")
    ap.add_argument("--sample-frac", type=float, default=0.0,
                    help=">0 时按组合分层抽取该比例（0~1），配合 --seed")
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--language", default="zh")
    args = ap.parse_args()

    HOTWORD = "主卧 次卧 客厅 餐厅 走廊 开灯 关灯 调亮 调暗 夜灯 日灯 暖光"
    engine = {}
    if args.backend == "whisper":
        import whisper
        print(f"[ASR] 加载 whisper {args.model} ...", flush=True)
        engine["m"] = whisper.load_model(args.model)
    else:
        from funasr import AutoModel
        print("[ASR] 加载 paraformer-zh ...", flush=True)
        engine["m"] = AutoModel(
            model="paraformer-zh", vad_model="fsmn-vad",
            vad_kwargs={"max_single_segment_time": 60000}, disable_update=True,
        )

    def transcribe(apath, x, sr):
        if args.backend == "whisper":
            res = engine["m"].transcribe(
                x, language=args.language, fp16=False,
                initial_prompt="室内灯光控制指令：主卧、次卧、客厅、餐厅、走廊、开灯、关灯、调亮、调暗、夜灯、日灯、暖光。")
            return (res.get("text") or "").strip()
        res = engine["m"].generate(input=apath, batch_size_s=300, hotword=HOTWORD)
        return (res[0].get("text") or "").strip()

    labels_dir = os.path.dirname(os.path.abspath(args.labels))
    rows = common.read_csv(args.labels)

    if args.sample_per_class > 0 or args.sample_frac > 0:
        buckets = collections.defaultdict(list)
        for r in rows:
            buckets[(r["room_id"], r["action_id"], r["param_id"])].append(r)
        rng = np.random.default_rng(args.seed)
        picked = []
        for lst in buckets.values():
            if args.sample_per_class > 0:
                picked.extend(lst[:args.sample_per_class])
            else:
                k = max(1, int(round(len(lst) * args.sample_frac)))
                idx = rng.choice(len(lst), size=min(k, len(lst)), replace=False)
                picked.extend(lst[i] for i in idx)
        rows = picked

    if args.limit > 0:
        rows = rows[:args.limit]

    results = []
    n_pass = n_review = 0
    for i, r in enumerate(rows, 1):
        rid, aid, pid = int(r["room_id"]), int(r["action_id"]), int(r["param_id"])
        apath = r["audio_path"].replace("/", os.sep)
        apath = apath if os.path.isabs(apath) else os.path.join(labels_dir, apath)
        try:
            x, sr = audio_io.read_wav(apath)
            if int(sr) != 16000:
                x = audio_io.resample_antialias(x, sr, 16000)
            x = np.clip(x, -1.0, 1.0).astype(np.float32)
            asr = transcribe(apath, x, sr)
        except Exception as exc:
            asr = f"[ERR] {exc}"

        norm_label = normalize(r["text"])
        norm_asr = normalize(asr)
        room_hit = ROOM_LIST[rid] in norm_asr
        act_hit = has_any(norm_asr, ACT_KW[aid])
        # 无参数：ASR 不应出现亮度/模式词
        if pid == 0:
            par_hit = not (has_any(norm_asr, PAR_KW[1]) or has_any(norm_asr, PAR_KW[2])
                           or has_any(norm_asr, PAR_KW[3]) or has_any(norm_asr, PAR_KW[4])
                           or has_any(norm_asr, PAR_KW[5]))
        else:
            par_hit = has_any(norm_asr, PAR_KW[pid])

        verdict = "pass" if (room_hit and act_hit and par_hit) else "review"
        n_pass += verdict == "pass"
        n_review += verdict == "review"
        note = []
        if not room_hit: note.append("房间未命中")
        if not act_hit: note.append("动作未命中")
        if not par_hit: note.append("参数未命中")

        results.append({
            "audio_path": r["audio_path"],
            "text": r["text"],
            "room": slots.ROOM_TEXT_BY_ID[rid],
            "action": slots.ACTION_TEXT_BY_ID[aid],
            "param": slots.PARAM_TEXT_BY_ID[pid],
            "asr_text": asr,
            "room_hit": int(room_hit),
            "act_hit": int(act_hit),
            "par_hit": int(par_hit),
            "cer": f"{cer(norm_label, norm_asr):.3f}",
            "verdict": verdict,
            "note": ";".join(note),
        })
        if i % 20 == 0 or i == len(rows):
            print(f"  进度 {i}/{len(rows)}  pass={n_pass} review={n_review}", flush=True)

    common.write_csv(args.out, results)
    print("=" * 64)
    print(f"完成 {len(results)} 条：pass {n_pass} ({n_pass/len(results):.3f}) | "
          f"review {n_review} ({n_review/len(results):.3f})")
    print(f"复核清单: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
