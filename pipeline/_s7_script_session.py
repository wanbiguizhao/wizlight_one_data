import sys


def capture_once(source, threshold_db, max_sec=4.0, end_silence_ms=700.0,
                 pre_roll_ms=250.0, start_timeout_sec=15.0):
    """按键触发的一次性录音：等起音 -> 收到自然停顿 -> 返回整句。

    与连续 VAD 的区别：起止都由这一次按键圈定，句中的短暂停顿不会把一句话
    切成两段，脚本标签也就不会错位。
    """
    import collections
    import queue as _q
    import time as _t

    import numpy as _np
    from s7_mic_infer import db_fs

    block_size = int(getattr(source, "block", 0) or 0)
    block_sec = (block_size / float(source.sr)) if block_size > 0 else 0.1
    pre = collections.deque(maxlen=max(1, int(round(pre_roll_ms / 1000.0 / block_sec))))

    # 按回车之前麦克风一直在采集，队列里积压的是上一句的尾巴和环境音。
    # 必须清空整个积压（只保留最后 pre_roll 长度的块当预卷），否则积压块会
    # 被瞬间连续读出：既可能把上一句当成这一句的起点，也会让「块数 × 块长」
    # 在毫秒内就凑够静音时长，表现为一按回车就结束。
    for _ in range(100):
        try:
            pre.append(source.read(timeout=0.01))
        except _q.Empty:
            break

    seg = []
    started = False
    t_wait = _t.monotonic()
    t_speech = None
    t_last_voice = None
    last_voice = -1

    while True:
        try:
            block = source.read(timeout=0.5)
        except _q.Empty:
            if not started and _t.monotonic() - t_wait > start_timeout_sec:
                return _np.zeros(0, dtype=_np.float32)
            if started and _t.monotonic() - t_last_voice >= end_silence_ms / 1000.0:
                break
            continue

        db = db_fs(block)
        if not started:
            pre.append(block)
            if db > threshold_db:
                started = True
                seg = list(pre)
                t_speech = _t.monotonic()
                t_last_voice = t_speech
                last_voice = len(seg) - 1
            elif _t.monotonic() - t_wait > start_timeout_sec:
                return _np.zeros(0, dtype=_np.float32)
            continue

        seg.append(block)
        if db > threshold_db:
            t_last_voice = _t.monotonic()
            last_voice = len(seg) - 1
        # 判停用真实经过的时间，而不是「静音块数 × 名义块长」：
        # 队列有积压时块会被瞬间读空，按块数会误判成已经静音很久。
        if _t.monotonic() - t_last_voice >= end_silence_ms / 1000.0:
            break
        if _t.monotonic() - t_speech > max_sec:
            break

    if last_voice < 0:
        return _np.zeros(0, dtype=_np.float32)
    x = _np.concatenate(seg[:last_voice + 1]).astype(_np.float32, copy=False)
    return x - float(x.mean())


def run_script_session(args, backend, desc, source, thresholds, script, max_ms):
    """脚本标定录音：一句一次按键，录完立刻推理并落盘，标签不会错位。"""
    import json
    import time as _t

    import numpy as _np
    from s7_mic_infer import (
        clock, db_fs, dump_utterance, format_result, infer_utterance,
        jsonl_record, normalize_utterance, measure_gain,
    )

    noise_target = args.vad_floor
    _, noise_db = measure_gain(source, seconds=0.6)
    thr = max(noise_db + 12.0, noise_target)
    no_infer = bool(getattr(args, "no_infer", False))

    log = open(args.jsonl, "a", encoding="utf-8", newline="\n") if args.jsonl else None
    count = ok = rejected = failed = 0
    confs, latencies = [], []
    out_dir = args.dump_dir
    print(f"[脚本] {len(script)} 句 | 噪声底 {noise_db:.1f} dBFS | "
          f"触发阈值 {thr:.1f} dBFS | 落盘 {out_dir}")

    try:
        for i, label in enumerate(script, 1):
            print(f"\n▶ 第 {i}/{len(script)} 句，请说：「{label}」", flush=True)
            try:
                input("  按回车开始录音（说完停顿一下会自动结束）...")
            except EOFError:
                break

            audio = capture_once(
                source, thr, max_sec=min(4.0, max_ms / 1000.0 + 0.3),
                end_silence_ms=args.end_silence_ms,
            )
            if audio.size < int(0.3 * source.sr):
                print("  [跳过] 没听到语音，这一句重录即可", flush=True)
                continue

            audio = normalize_utterance(audio, args.normalize_peak)

            if no_infer:
                count += 1
                res = {"reason": "no_infer", "audio": f"script:{i}"}
                if out_dir:
                    dump_utterance(out_dir, audio, source.sr, res, i, label)
                print(f"  [仅录音] 已保存第 {i} 句「{label}」", flush=True)
                if log:
                    log.write(json.dumps(
                        {"index": i, "audio": f"script:{i}",
                         "label": label, "reason": "no_infer"},
                        ensure_ascii=False,
                    ) + "\n")
                    log.flush()
                continue

            t0 = _t.perf_counter()
            try:
                res = infer_utterance(backend, audio, source.sr, thresholds, args.topk)
            except Exception as exc:
                failed += 1
                print(f"  推理失败: {exc}", flush=True)
                continue
            latency = (_t.perf_counter() - t0) * 1000.0
            latencies.append(latency)
            confs.append(float(res.get("confidence") or 0.0))
            count += 1
            res["audio"] = f"script:{i}"
            res["label"] = label
            if out_dir:
                dump_utterance(out_dir, audio, source.sr, res, i, label)
            print("  " + format_result(res, i, latency,
                                       show_topk=args.show_topk), flush=True)
            if res["valid"]:
                ok += 1
            else:
                rejected += 1
            if log:
                log.write(json.dumps(jsonl_record(
                    res, i, latency, "script",
                    {"sr": source.sr, "backend_desc": desc},
                ), ensure_ascii=False) + "\n")
                log.flush()
    except KeyboardInterrupt:
        print("\n[中断] 用户停止", flush=True)
    finally:
        if log:
            log.close()

    if no_infer:
        print("-" * 78)
        print(f"本次仅录音：{count} 句已保存到 {out_dir}")
    elif confs:
        print("-" * 78)
        print(f"本次: 结果 {count} 句 | 可执行 {ok} | 拒绝 {rejected} | 失败 {failed}")
        print(f"置信度: 平均 {sum(confs) / len(confs):.3f} | 最高 {max(confs):.3f} "
              f"| 最低 {min(confs):.3f}")
    return 0 if failed == 0 else 1
