"""真实麦克风录音的阈值标定 / 准确率统计。

读 dump 目录里的 utt_*.json（含三头完整概率 + 录音时写入的标准答案），
按标签对答案（不靠文件名序号），算准确率、混淆明细、置信度分布，再扫阈值。

录音时用了 --no-infer 的情况（json 里 probs 为 null）：
先用 s6 离线推理出一份 pred json，再把它的路径作为第三个参数传进来，
概率就从 pred json 取、真值仍来自录音脚本。

用法：
  # 录音时带了推理
  python pipeline/build/calib_real.py pipeline/build/mic_dump pipeline/build/mic_calib_script.txt

  # 录音时 --no-infer，改用 s6 的离线结果
  python pipeline/s6_infer.py pipeline/build/mic_dump2_new --format json \
      --out pipeline/build/mic_dump2_new_pred.json --backend torch
  python pipeline/build/calib_real.py pipeline/build/mic_dump2_new \
      pipeline/build/mic_calib_script.txt pipeline/build/mic_dump2_new_pred.json
"""
import json
import os
import sys
import collections

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import slots  # noqa: E402

INVALID = (slots.INVALID_ROOM, slots.INVALID_ACTION, slots.INVALID_PARAM)
TEXT_BY_ID = (
    slots.ROOM_TEXT_BY_ID, slots.ACTION_TEXT_BY_ID, slots.PARAM_TEXT_BY_ID,
)


def slot_text(head, idx):
    table = TEXT_BY_ID[head]
    return table[idx] if 0 <= idx < len(table) else "<无效>"


# 脚本里写的是中文，模型标签是 code，这里建中文 -> id 的反查表
ID_BY_TEXT = (
    {text: i for i, (_, text) in enumerate(slots.ROOMS)},
    {text: i for i, (_, text) in enumerate(slots.ACTIONS)},
    {text: i for i, (_, text) in enumerate(slots.PARAMS)},
)


def read_truth(script_path):
    """{句子: (room_id, action_id, param_id)}，干扰句映射到 INVALID。"""
    truth = {}
    with open(script_path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.rstrip("\n")
            if not ln.strip() or ln.strip().startswith("#"):
                continue
            parts = ln.split("\t")
            parts += ["-"] * (4 - len(parts))
            text = parts[0].strip()

            def idx(text_val, head, invalid):
                return invalid if text_val == "-" else ID_BY_TEXT[head].get(text_val, invalid)

            truth[text] = (
                idx(parts[1], 0, slots.INVALID_ROOM),
                idx(parts[2], 1, slots.INVALID_ACTION),
                idx(parts[3], 2, slots.INVALID_PARAM),
            )
    return truth


def load_items(dump_dir, truth):
    items, skipped = [], 0
    for name in sorted(os.listdir(dump_dir)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(dump_dir, name), encoding="utf-8") as f:
            rec = json.load(f)
        label, probs = rec.get("label"), rec.get("probs")
        if not label or not probs or label not in truth:
            skipped += 1
            continue
        items.append({
            "file": name,
            "label": label,
            "gt": truth[label],
            "probs": [np.asarray(p, dtype=np.float32) for p in probs],
            "pred": (rec.get("room"), rec.get("action"), rec.get("param")),
        })
    return items, skipped


def load_items_from_pred(pred_path, dump_dir, truth):
    """从 s6 离线推理的 pred json 取概率，真值仍用录音 json 里的 label。

    dump 里的 json 只提供「这句念的是什么」，录音时若是 --no-infer，
    probs 全是 null，所以概率一律从 pred json 取，两边按文件名主干对齐。
    """
    with open(pred_path, encoding="utf-8") as f:
        doc = json.load(f)
    records = doc.get("results") or doc.get("records") or []

    labels = {}
    for name in sorted(os.listdir(dump_dir)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(dump_dir, name), encoding="utf-8") as f:
            rec = json.load(f)
        if rec.get("label"):
            labels[os.path.splitext(name)[0]] = rec["label"]

    items, skipped = [], 0
    for rec in records:
        stem = os.path.splitext(os.path.basename(rec.get("audio", "")))[0]
        label, probs = labels.get(stem), rec.get("probs")
        if not label or not probs or label not in truth:
            skipped += 1
            continue
        items.append({
            "file": stem,
            "label": label,
            "gt": truth[label],
            "probs": [np.asarray(p, dtype=np.float32) for p in probs],
            "pred": (
                (rec.get("room") or {}).get("text"),
                (rec.get("action") or {}).get("text"),
                (rec.get("param") or {}).get("text"),
            ),
        })
    return items, skipped


def main():
    dump_dir = sys.argv[1] if len(sys.argv) > 1 else "pipeline/build/mic_dump"
    script = sys.argv[2] if len(sys.argv) > 2 else "pipeline/build/mic_calib_script.txt"
    pred_json = sys.argv[3] if len(sys.argv) > 3 else ""
    truth = read_truth(script)
    if pred_json:
        items, skipped = load_items_from_pred(pred_json, dump_dir, truth)
        print(f"概率来源: {pred_json}")
    else:
        items, skipped = load_items(dump_dir, truth)

    print(f"可用样本 {len(items)} 条（跳过无标签或标签不在脚本里的 {skipped} 条）")
    if not items:
        print("没有可用样本：录音必须带 --script，标签才会写进 json")
        return 1

    print("\n逐句明细（√ = 三头全对）")
    for it in items:
        pred = [it["probs"][h].argmax() for h in range(3)]
        ok = pred == list(it["gt"])
        print(f"  {'√' if ok else '×'} {it['label']:<14} "
              f"预测 {it['pred'][0] or '?'}/{it['pred'][1] or '?'}/{it['pred'][2] or '?'}"
              f"   真值 {slot_text(0, it['gt'][0])}/"
              f"{slot_text(1, it['gt'][1])}/"
              f"{slot_text(2, it['gt'][2])}")

    n = len(items)
    print("\n准确率")
    for h, name in enumerate(("房间", "操作", "参数")):
        ok = sum(1 for it in items if it["probs"][h].argmax() == it["gt"][h])
        print(f"  {name} argmax {ok}/{n} = {ok / n:.3f}")
    joint = sum(1 for it in items
                if all(it["probs"][h].argmax() == it["gt"][h] for h in range(3)))
    print(f"  三头联合 {joint}/{n} = {joint / n:.3f}")

    # 分组统计：房间头是最容易在真实域塌的一头，按房间拆开才能看出是
    # 「某个房间整体不行」还是「均匀噪声」——两组结论对应的修法完全不同。
    print("\n按房间分组（房间头 argmax，不含干扰句）")
    by_room = collections.defaultdict(list)
    for it in items:
        if int(it["gt"][0]) != INVALID[0]:
            by_room[int(it["gt"][0])].append(it)
    for rid in sorted(by_room):
        grp = by_room[rid]
        hit = sum(1 for it in grp if it["probs"][0].argmax() == it["gt"][0])
        joint_g = sum(1 for it in grp
                      if all(it["probs"][h].argmax() == it["gt"][h] for h in range(3)))
        name = slots.ROOM_TEXT_BY_ID[rid] if rid < len(slots.ROOM_TEXT_BY_ID) else f"#{rid}"
        print(f"  {name:<4} {hit:>3}/{len(grp):<3} = {hit / len(grp):.3f}"
              f"   三头全对 {joint_g}/{len(grp)}")
    print("\n按操作分组（操作头 argmax，不含干扰句）")
    by_act = collections.defaultdict(list)
    for it in items:
        if int(it["gt"][1]) != INVALID[1]:
            by_act[int(it["gt"][1])].append(it)
    for aid in sorted(by_act):
        grp = by_act[aid]
        hit = sum(1 for it in grp if it["probs"][1].argmax() == it["gt"][1])
        name = slots.ACTION_TEXT_BY_ID[aid] if aid < len(slots.ACTION_TEXT_BY_ID) else f"#{aid}"
        print(f"  {name:<6} {hit:>3}/{len(grp):<3} = {hit / len(grp):.3f}")

    correct_conf, wrong_conf = [], []
    for it in items:
        c = min(float(it["probs"][h][it["gt"][h]]) for h in range(3))
        ok = all(it["probs"][h].argmax() == it["gt"][h] for h in range(3))
        (correct_conf if ok else wrong_conf).append(c)

    def summarise(vals, tag):
        if not vals:
            print(f"  {tag}: 无样本")
            return
        a = np.asarray(vals)
        print(f"  {tag}: 均值 {a.mean():.3f} | 中位 {np.median(a):.3f} | "
              f"P10 {np.percentile(a, 10):.3f} | 最大 {a.max():.3f}")

    print("\n真值槽位上的置信度：")
    summarise(correct_conf, "判对句子")
    summarise(wrong_conf, "判错句子")

    print("\n阈值扫描（三头同阈值 t）")
    print("     t   接受   接受中正确   接受正确率")
    rows = []
    for t in np.arange(0.25, 0.651, 0.01):
        accepted = correct = 0
        for it in items:
            if min(float(it["probs"][h].max()) for h in range(3)) < t:
                continue
            if any(it["probs"][h].argmax() == INVALID[h] for h in range(3)):
                continue
            accepted += 1
            correct += int(all(it["probs"][h].argmax() == it["gt"][h] for h in range(3)))
        if accepted == 0:
            continue
        rows.append({"t": float(t), "accepted": accepted,
                     "correct": correct, "precision": correct / accepted})
        if abs(float(t) * 100 - round(float(t) * 100)) < 1e-9 and (
                abs(float(t) * 20 - round(float(t) * 20)) < 1e-9
                or abs(float(t) - 0.55) < 0.005):
            print(f"  {t:.2f}  {accepted:4d}  {correct:8d}  {correct / accepted:10.3f}")

    # 选点规则：精度优先，同精度取接受数最多，且至少接受半数样本。
    # 老实现是「precision>=0.95 里接受最多」，一旦没有阈值能到 0.95 就退化成
    # 第一个 t（0.25），等于建议把 OOD 和错误全放进来，会误导现场配置。
    floor = max(0.5, 0.6 * n)
    safe = [r for r in rows if r["accepted"] >= floor]
    pool = safe or rows
    if pool:
        best = max(pool, key=lambda r: (round(r["precision"], 3), r["accepted"]))
        print(f"\n建议阈值 {best['t']:.2f}：接受 {best['accepted']}/{n}，"
              f"接受中正确 {best['correct']}（正确率 {best['precision']:.3f}）")
        best_prec = max(r["precision"] for r in rows)
        if best_prec >= 0.999 and best["precision"] < 0.999:
            head = next(r for r in rows if r["precision"] >= 0.999)
            print(f"  若要 100% 精度，需把阈值提到 {head['t']:.2f}，"
                  f"代价是只接受 {head['accepted']}/{n} 条")
    return 0


if __name__ == "__main__":
    sys.exit(main())
