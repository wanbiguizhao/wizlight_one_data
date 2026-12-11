import sys


def capture_once(source, threshold_db, max_sec=4.0, end_silence_ms=700.0,
                 pre_roll_ms=250.0, start_timeout_sec=60.0,
                 min_active_sec=0.25, onset_blocks=2):
    """按键触发的一次性录音：等起音 -> 收到自然停顿 -> 返回整句。

    与连续 VAD 的区别：起止都由这一次按键圈定，句中的短暂停顿不会把一句话
    切成两段，脚本标签也就不会错位。

    几个容易踩的坑：
    * 按回车前采集队列一直在积压，必须整段清空，否则旧音频会被当成这一句；
    * 判停不能用「块数 × 名义块长」——积压块是瞬间读出的，会误判成静音很久；
    * 单块咔哒/噪声不能直接起句，过短的段要回到等待状态，而不是结束整句；
    * 起音超时不能太短，否则还没开口就被静默跳过。
    """
    import collections
    import queue as _q
    import time as _t

    import numpy as _np
    from s7_mic_infer import db_fs

    block_size = int(getattr(source, "block", 0) or 0)
    block_sec = (block_size / float(source.sr)) if block_size > 0 else 0.1
    pre = collections.deque(
        maxlen=max(onset_blocks, int(round(pre_roll_ms / 1000.0 / block_sec)))
    )

    # 清空按回车前的积压（最多 100 块），并用这段静音重估噪声底：
    # 比启动时只测 0.6 s 更能跟上环境噪声的变化。
    drained = []
    for _ in range(100):
        try:
            drained.append(source.read(timeout=0.01))
        except _q.Empty:
            break
    if len(drained) >= 5:
        floor = float(_np.percentile([db_fs(b) for b in drained], 10))
        threshold_db = max(floor + 10.0, -80.0)
    pre.clear()

    seg = []
    active = 0
    hot = 0
    started = False
    t_wait = _t.monotonic()
    t_hint = t_wait
    t_speech = None
    t_last_voice = None
    last_voice = -1

    def rearm():
        nonlocal seg, active, hot, started, t_wait, t_speech, t_last_voice, last_voice
        seg = []
        active = 0
        hot = 0
        started = False
        t_wait = _t.monotonic()
        t_speech = None
        t_last_voice = None
        last_voice = -1
        pre.clear()

    while True:
        try:
            block = source.read(timeout=0.5)
        except _q.Empty:
            if started:
                if _t.monotonic() - t_last_voice >= end_silence_ms / 1000.0:
                    if active * block_sec >= min_active_sec:
                        break
                    rearm()
                    print("  [重试] 没形成有效语句，继续等这一句…", flush=True)
            elif _t.monotonic() - t_wait > start_timeout_sec:
                return _np.zeros(0, dtype=_np.float32)
            continue

        db = db_fs(block)
        if not started:
            pre.append(block)
            if db > threshold_db:
                hot += 1
                # 连续 onset_blocks 块都有声才算起句，单块咔哒/瞬态不算
                if hot >= onset_blocks:
                    started = True
                    seg = list(pre)
                    active = onset_blocks
                    t_speech = _t.monotonic()
                    t_last_voice = t_speech
                    last_voice = len(seg) - 1
            else:
                hot = 0
                if _t.monotonic() - t_wait > start_timeout_sec:
                    return _np.zeros(0, dtype=_np.float32)
                if _t.monotonic() - t_hint > 10.0:
                    print("  [等待] 还没听到起音，请正常说这句话…", flush=True)
                    t_hint = _t.monotonic()
            continue

        seg.append(block)
        if db > threshold_db:
            active += 1
            t_last_voice = _t.monotonic()
            last_voice = len(seg) - 1

        # 判停用真实经过的时间，而不是「静音块数 × 名义块长」：
        # 队列有积压时块会被瞬间读空，按块数会误判成已经静音很久。
        if _t.monotonic() - t_last_voice >= end_silence_ms / 1000.0:
            if active * block_sec >= min_active_sec:
                break
            rearm()
            print("  [重试] 没形成有效语句，继续等这一句…", flush=True)
            continue
        if _t.monotonic() - t_speech > max_sec:
            if active * block_sec >= min_active_sec:
                break
            rearm()
            print("  [重试] 没形成有效语句，继续等这一句…", flush=True)
            continue

    if last_voice < 0:
        return _np.zeros(0, dtype=_np.float32)
    x = _np.concatenate(seg[:last_voice + 1]).astype(_np.float32, copy=False)
    return x - float(x.mean())


def capture_manual(source, max_sec=15.0):
    """回车开始、按 0 结束的纯手动录音，不做 VAD 自动判停。

    适合构建数据集：起点和终点都由人确定，避免自动判停把句子截短或误触发。
    首尾只按能量做一次轻裁剪，去掉拖尾静音。
    """
    import queue as _q
    import time as _t

    import numpy as _np
    from s7_mic_infer import db_fs

    try:
        import msvcrt
    except Exception:
        msvcrt = None

    block_size = int(getattr(source, "block", 0) or 0)
    block_sec = (block_size / float(source.sr)) if block_size > 0 else 0.1

    # 清空按回车前的积压
    drained = []
    for _ in range(100):
        try:
            drained.append(source.read(timeout=0.01))
        except _q.Empty:
            break
    floor = float(_np.percentile([db_fs(b) for b in drained], 10)) if drained else -120.0

    # 清掉提问时残留的按键（比如连按两下回车）：否则这一遍会被立刻判停，
    # 录出 0.00s 的空片段，而现场只会看到「峰值 -120 dBFS，这一遍作废」。
    if msvcrt is not None:
        for _ in range(32):
            if not msvcrt.kbhit():
                break
            msvcrt.getwch()

    seg = []
    stopped = False
    t0 = _t.monotonic()
    while _t.monotonic() - t0 < max_sec:
        if msvcrt is not None and msvcrt.kbhit():
            key = msvcrt.getwch()
            # 开头 0.15 s 内按下的 0/ESC 一律当误触忽略，不能把整遍作废
            if key in ("0", "\x1b") and _t.monotonic() - t0 >= 0.15:
                stopped = True
                break
        try:
            seg.append(source.read(timeout=0.1))
        except _q.Empty:
            continue
        sys.stderr.write(f"\r  录音中 {_t.monotonic() - t0:5.2f}s  按 0 结束 ")
        sys.stderr.flush()
    elapsed = _t.monotonic() - t0
    sys.stderr.write("\r" + " " * 46 + "\r")
    sys.stderr.flush()

    # 清掉收尾时可能残留的按键（比如习惯性敲的回车），别让下一句 input 直接跳过
    if msvcrt is not None:
        for _ in range(16):
            if not msvcrt.kbhit():
                break
            msvcrt.getwch()

    if not seg:
        return (_np.zeros(0, dtype=_np.float32),
                {"dur": 0.0, "speech": 0.0, "peak_db": -120.0,
                 "floor_db": floor, "stopped": stopped,
                 "blocks": 0, "elapsed": elapsed})

    x = _np.concatenate(seg).astype(_np.float32, copy=False)
    dbs = [db_fs(b) for b in seg]
    gate = max(floor + 6.0, -60.0)
    hot = [j for j, d in enumerate(dbs) if d > gate]
    if hot:
        a = max(0, hot[0] - 2)
        b = min(len(seg), hot[-1] + 3)
        x = _np.concatenate(seg[a:b]).astype(_np.float32, copy=False)
        speech = len(hot) * block_sec
    else:
        speech = 0.0

    peak_db = 20.0 * _np.log10(max(float(_np.max(_np.abs(x))) if x.size else 0.0, 1e-12))
    stats = {
        "dur": len(x) / float(source.sr),
        "speech": speech,
        "peak_db": float(peak_db),
        "floor_db": floor,
        "stopped": stopped,
        "blocks": len(seg),
        "elapsed": elapsed,
    }
    return x - float(x.mean()), stats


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
    manual = bool(getattr(args, "manual_stop", False))

    log = open(args.jsonl, "a", encoding="utf-8", newline="\n") if args.jsonl else None
    count = ok = rejected = failed = 0
    confs, latencies = [], []
    out_dir = args.dump_dir
    repeat = max(1, int(getattr(args, "repeat", 1)))
    expect = len(script) * repeat
    missed = 0
    no_data = 0

    print(f"[脚本] {len(script)} 句 × {repeat} 遍 = {expect} 条 | "
          f"设备 {desc} | sr {source.sr} | 噪声底 {noise_db:.1f} dBFS | "
          f"触发阈值 {thr:.1f} dBFS | 落盘 {out_dir}")

    # 开录前预检：2 秒内一块音频都没读到，说明设备/权限有问题，
    # 否则会像现在这样把 60 遍全部录成 0.00s 的空片段才发现。
    if manual:
        import queue as _q
        got = 0
        t_probe = _t.monotonic()
        while _t.monotonic() - t_probe < 2.0 and got < 5:
            try:
                source.read(timeout=0.2)
                got += 1
            except _q.Empty:
                pass
        if got == 0:
            print("\n[中止] 麦克风 2 秒内没有产出任何音频块。", flush=True)
            print("  先排查：1) 系统是否静音/禁用该麦克风；2) 是否被别的程序独占；"
                  "3) --list-devices 里选的设备对不对；4) Windows 隐私设置是否禁止应用访问麦克风。",
                  flush=True)
            return 1
        print(f"[预检] 麦克风正常（2 秒内读到 {got} 块，sr={source.sr}）", flush=True)

    try:
        for i, label in enumerate(script, 1):
            for take in range(1, repeat + 1):
                index = (i - 1) * repeat + take
                if repeat > 1:
                    print(f"\n▶ 第 {i}/{len(script)} 句 · 第 {take}/{repeat} 遍，"
                          f"请说：「{label}」", flush=True)
                else:
                    print(f"\n▶ 第 {i}/{len(script)} 句，请说：「{label}」", flush=True)
                try:
                    if manual:
                        input("  按回车开始，说完按 0 结束（0 不用回车）...")
                    else:
                        input("  按回车开始录音（说完停顿一下会自动结束）...")
                except EOFError:
                    break

                if manual:
                    audio, cap = capture_manual(
                        source, max_sec=min(15.0, max_ms / 1000.0 + 10.0),
                    )
                else:
                    audio = capture_once(
                        source, thr, max_sec=min(4.0, max_ms / 1000.0 + 0.3),
                        end_silence_ms=args.end_silence_ms,
                    )
                    cap = None

                dur = len(audio) / float(source.sr)
                peak_db = (
                    20.0 * _np.log10(max(float(_np.abs(audio).max()), 1e-12))
                    if audio.size else -120.0
                )
                if dur < 0.3:
                    missed += 1
                    cap = cap or {}
                    if cap.get("blocks", 1) == 0:
                        print(f"  [错误] 这一遍一帧音频都没读到（等了 "
                              f"{cap.get('elapsed', 0):.1f}s）。", flush=True)
                        print("  连续两次这样说明麦克风侧断了，继续录没有意义，已中止。",
                              flush=True)
                        no_data += 1
                        if no_data >= 2:
                            return 1
                        continue
                    no_data = 0
                    print(f"  [跳过] 只有 {dur:.2f}s（峰值 {peak_db:.1f} dBFS），"
                          f"这一遍作废", flush=True)
                    continue

                if cap is not None:
                    print(f"  [录制] 时长 {dur:.2f}s | 有声 {cap['speech']:.2f}s | "
                          f"峰值 {peak_db:.1f} dBFS | 噪声底 {cap['floor_db']:.1f} dBFS",
                          flush=True)
                else:
                    print(f"  [录制] 时长 {dur:.2f}s | 峰值 {peak_db:.1f} dBFS",
                          flush=True)

                audio = normalize_utterance(audio, args.normalize_peak)

                if no_infer:
                    count += 1
                    res = {"reason": "no_infer", "audio": f"script:{index}"}
                    if out_dir:
                        dump_utterance(out_dir, audio, source.sr, res, index, label)
                    print(f"  [仅录音] 已保存第 {index} 条「{label}」"
                          f"（第 {i} 句第 {take} 遍，共 {expect} 条）", flush=True)
                    if log:
                        log.write(json.dumps(
                            {"index": index, "script_index": i, "take": take,
                             "audio": f"script:{index}",
                             "label": label, "reason": "no_infer",
                             "dur": round(dur, 3), "peak_db": round(peak_db, 2),
                             "manual": manual},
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
                res["audio"] = f"script:{index}"
                res["label"] = label
                if out_dir:
                    dump_utterance(out_dir, audio, source.sr, res, index, label)
                print("  " + format_result(res, index, latency,
                                           show_topk=args.show_topk), flush=True)
                if res["valid"]:
                    ok += 1
                else:
                    rejected += 1
                if log:
                    log.write(json.dumps(jsonl_record(
                        res, index, latency, "script",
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
        print(f"本次仅录音：{count}/{expect} 条已保存到 {out_dir}"
              + (f"（{missed} 遍作废）" if missed else ""))
    elif confs:
        print("-" * 78)
        print(f"本次: 结果 {count} 句 | 可执行 {ok} | 拒绝 {rejected} | 失败 {failed}")
        print(f"置信度: 平均 {sum(confs) / len(confs):.3f} | 最高 {max(confs):.3f} "
              f"| 最低 {min(confs):.3f}")
    return 0 if failed == 0 else 1
