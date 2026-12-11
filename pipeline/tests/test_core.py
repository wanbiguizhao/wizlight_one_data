# -*- coding: utf-8 -*-
"""核心模块单元测试（只依赖 numpy，可直接用 unittest 跑）。

    python -m unittest discover -s pipeline/tests -v
"""

import json
import os
import shutil
import sys
import unittest
from argparse import Namespace
from contextlib import contextmanager
from itertools import count

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import audio_io          # noqa: E402
import audit_duration    # noqa: E402
import config            # noqa: E402
import features          # noqa: E402
import models            # noqa: E402
import quant             # noqa: E402
import s1a_export_cosyvoice_csv as s1a   # noqa: E402
import s2_build_dataset   # noqa: E402
import s6_infer          # noqa: E402
import slots             # noqa: E402
import textgen           # noqa: E402

# 不写系统临时目录：DSH 沙箱只允许写工作区，统一放到 pipeline/build 下
TMP_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "build", "_unit_tmp")
_TMP_COUNTER = count()


@contextmanager
def workspace_tmp():
    # 不用 tempfile.mkdtemp：它会创建仅当前用户可写的 ACL，
    # 在 DSH 沙箱里反而会 Permission denied。这里用普通目录继承工作区权限。
    os.makedirs(TMP_ROOT, exist_ok=True)
    path = os.path.join(TMP_ROOT, f"case_{os.getpid()}_{next(_TMP_COUNTER)}")
    os.makedirs(path, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


class TestSlots(unittest.TestCase):
    def test_all_combos_legal(self):
        for room, action, param in slots.iter_legal_combos():
            self.assertTrue(slots.is_binding_valid(action, param))
            self.assertEqual(slots.label_triplet(room, action, param),
                             (room, action, param))

    def test_illegal_binding_rejected(self):
        with self.assertRaises(ValueError):
            slots.label_triplet(0, 0, 3)      # 开灯不允许夜灯
        with self.assertRaises(ValueError):
            slots.label_triplet(0, 3, 1)      # 切模式不允许调亮

    def test_string_ids_supported(self):
        self.assertTrue(slots.is_binding_valid("2", "1"))
        self.assertFalse(slots.is_binding_valid("2", "3"))

    def test_decode_valid(self):
        room = np.zeros(slots.NUM_CLASSES[0]); room[1] = 0.9; room[0] = 0.05
        action = np.zeros(slots.NUM_CLASSES[1]); action[2] = 0.9
        param = np.zeros(slots.NUM_CLASSES[2]); param[1] = 0.9
        result = slots.decode_result(room, action, param, thresholds=config.THRESHOLDS)
        self.assertTrue(result["valid"])
        self.assertEqual((result["room_id"], result["action_id"], result["param_id"]),
                         (1, 2, 1))

    def test_decode_binding_fix(self):
        """结构化解码关闭时，非法参数走旧的「退化为无参数」后处理。"""
        room = np.zeros(slots.NUM_CLASSES[0]); room[0] = 0.9
        action = np.zeros(slots.NUM_CLASSES[1]); action[0] = 0.9
        param = np.zeros(slots.NUM_CLASSES[2]); param[3] = 0.9
        result = slots.decode_result(room, action, param, thresholds=config.THRESHOLDS,
                                     structured=False)
        self.assertTrue(result["valid"])
        self.assertTrue(result["binding_fixed"])
        self.assertEqual(result["param_id"], 0)

    def test_decode_structured_picks_legal_param(self):
        """动作=调亮度 时，参数只在「调亮/调暗/无效」里挑，色温模式直接出局。"""
        room = np.zeros(slots.NUM_CLASSES[0]); room[1] = 0.9
        action = np.zeros(slots.NUM_CLASSES[1]); action[2] = 0.9   # 调亮度
        param = np.zeros(slots.NUM_CLASSES[2])
        param[3] = 0.90        # 夜灯：动作不匹配，最大但非法
        param[1] = 0.60        # 调亮：合法
        param[2] = 0.30        # 调暗：合法
        result = slots.decode_result(room, action, param, thresholds=config.THRESHOLDS)
        self.assertTrue(result["valid"])
        self.assertEqual(result["param_id"], 1)
        self.assertFalse(result["binding_fixed"])
        # 置信度仍取原始概率，不做子集归一化（否则阈值刻度会漂）
        self.assertAlmostEqual(result["param_conf"], 0.60, places=6)

        # 「无效」仍然可被选中：模型认为根本没说参数时要能拒掉
        param[:] = 0.0
        param[slots.INVALID_PARAM] = 0.95
        result = slots.decode_result(room, action, param, thresholds=config.THRESHOLDS)
        self.assertFalse(result["valid"])
        self.assertEqual(result["reason"], "invalid_class")

    def test_decode_low_conf_and_invalid(self):
        room = np.ones(slots.NUM_CLASSES[0]) / slots.NUM_CLASSES[0]
        action = np.ones(slots.NUM_CLASSES[1]) / slots.NUM_CLASSES[1]
        param = np.ones(slots.NUM_CLASSES[2]) / slots.NUM_CLASSES[2]
        result = slots.decode_result(room, action, param, thresholds=config.THRESHOLDS)
        self.assertFalse(result["valid"])

        room = np.zeros(slots.NUM_CLASSES[0]); room[slots.INVALID_ROOM] = 0.9
        action = np.zeros(slots.NUM_CLASSES[1]); action[0] = 0.9
        param = np.zeros(slots.NUM_CLASSES[2]); param[0] = 0.9
        result = slots.decode_result(room, action, param)
        self.assertFalse(result["valid"])
        self.assertEqual(result["reason"], "invalid_class")


class TestTextgen(unittest.TestCase):
    def test_variants_unique_and_natural(self):
        for room, action, param in slots.iter_legal_combos():
            variants = textgen.generate_variants(room, action, param)
            self.assertGreaterEqual(len(variants), 4)
            self.assertEqual(len(variants), len(set(variants)))
            for text in variants:
                self.assertIn(slots.ROOM_TEXT_BY_ID[room], text)

    def test_deterministic(self):
        a = textgen.generate_variants(0, 2, 1)
        b = textgen.generate_variants(0, 2, 1)
        self.assertEqual(a, b)


class TestAudio(unittest.TestCase):
    def test_wav_roundtrip(self):
        t = np.arange(config.SAMPLE_RATE, dtype=np.float32) / config.SAMPLE_RATE
        wav = 0.5 * np.sin(2 * np.pi * 440 * t)
        with workspace_tmp() as d:
            path = os.path.join(d, "a.wav")
            audio_io.write_wav(path, wav)
            info = audio_io.inspect_wav(path)
            self.assertEqual((info["sample_rate"], info["channels"], info["bits"]),
                             (16000, 1, 16))
            self.assertEqual(info["frames"], len(wav))
            self.assertTrue(info["data_complete"])
            back, sr = audio_io.read_wav(path)
            self.assertEqual(sr, 16000)
            self.assertEqual(len(back), len(wav))
            self.assertLess(float(np.max(np.abs(back - wav))), 1e-3)

    def test_resample(self):
        x = np.zeros(16000, dtype=np.float32)
        y = audio_io.resample_linear(x, 16000, 8000)
        self.assertEqual(len(y), 8000)
        y2 = audio_io.resample_antialias(np.zeros(24000, dtype=np.float32), 24000, 16000)
        self.assertEqual(len(y2), 16000)

    def test_inspect_truncated_wav(self):
        wav = audio_io.synth_speech("打开主卧的灯", seed=11)
        with workspace_tmp() as d:
            path = os.path.join(d, "ok.wav")
            audio_io.write_wav(path, wav)
            with open(path, "rb") as f:
                blob = f.read()
            bad = os.path.join(d, "truncated.wav")
            with open(bad, "wb") as f:
                f.write(blob[:100])
            info = audio_io.inspect_wav(bad)
            self.assertFalse(info["data_complete"])
            self.assertEqual(info["data_bytes"], len(blob) - 44)

    def test_synthetic_has_energy(self):
        wav = audio_io.synth_speech("打开主卧的灯", seed=1)
        self.assertGreater(audio_io.rms(wav), 1e-3)
        self.assertEqual(wav.dtype, np.float32)

    def _dominant_hz(self, x):
        spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        freqs = np.fft.rfftfreq(len(x), 1.0 / config.SAMPLE_RATE)
        band = (freqs > 80) & (freqs < 600)
        return float(freqs[band][int(np.argmax(spec[band]))])

    def test_time_stretch_pitch_keeps_pitch(self):
        sr = config.SAMPLE_RATE
        t = np.arange(sr, dtype=np.float32) / sr
        x = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        for factor in (0.8, 1.25):
            y = audio_io.time_stretch_pitch(x, factor)
            self.assertAlmostEqual(len(y), int(round(len(x) / factor)), delta=2)
            # 保音高：基频仍在 220 Hz 附近（重采样版会跑到 220*factor）
            self.assertAlmostEqual(self._dominant_hz(y), 220.0, delta=8.0)
            self.assertLess(float(np.max(np.abs(y - y.mean()))), 0.6)
        # 对照：老的 time_stretch 是变调的
        y_old = audio_io.time_stretch(x, 0.8)
        self.assertAlmostEqual(self._dominant_hz(y_old), 176.0, delta=8.0)

    def test_time_stretch_pitch_speech(self):
        wav = audio_io.synth_speech("把餐厅的灯调暗", seed=5)
        slow = audio_io.time_stretch_pitch(wav, 0.8)
        self.assertTrue(np.isfinite(slow).all())
        self.assertGreater(len(slow), len(wav))
        # 幅度不应被归一化放大
        self.assertLessEqual(float(np.max(np.abs(slow))), float(np.max(np.abs(wav))) + 0.05)


class TestFeatures(unittest.TestCase):
    def test_shape_and_finiteness(self):
        wav = audio_io.synth_speech("把客厅的灯调亮", seed=3)
        feat, frames = features.extract(wav)
        expected = 1 + (len(wav) - config.FEATURE["win_length"]) // config.FEATURE["hop_length"]
        self.assertEqual(frames, expected)
        self.assertEqual(feat.shape, (frames, config.FEATURE["n_mels"]))
        self.assertTrue(np.isfinite(feat).all())
        # CMVN 后整句均值应接近 0
        self.assertLess(abs(float(feat.mean())), 1e-4)

    def test_padding_and_truncation(self):
        feat = np.ones((10, 40), dtype=np.float32)
        padded = features.pad_to(feat, 128)
        self.assertEqual(padded.shape, (128, 40))
        self.assertTrue(np.all(padded[10:] == 0))

        long_feat = np.ones((300, 40), dtype=np.float32)
        cut = features.pad_to(long_feat, 128)
        self.assertEqual(cut.shape, (128, 40))

    def test_silence_padding_equals_pad_then_cmvn(self):
        """句尾补的值必须等于「先补静音、再整句 CMVN」，不是 0。"""
        import math

        cfg = config.FEATURE
        wav = audio_io.synth_speech("把客厅的灯调亮", seed=5)
        raw = features.fbank(wav)
        n = raw.shape[0]
        self.assertLess(n, cfg["max_frames"])       # 合成音频足够短

        fixed, n_valid, pad_value = features.extract_fixed_with_len(wav)
        self.assertEqual(n_valid, n)
        self.assertEqual(fixed.shape, (cfg["max_frames"], cfg["n_mels"]))
        np.testing.assert_allclose(
            fixed[n:], np.broadcast_to(np.asarray(pad_value, dtype=np.float32), fixed[n:].shape),
            rtol=1e-6)
        self.assertLess(float(np.mean(pad_value)), 0.0)   # 静音低于句子均值 -> 负值

        # 等价性：把静音帧的原始 log-mel 一起做 CMVN，结果应与落盘特征一致
        mean, std = features.cmvn_stats(raw, cfg)
        padded_raw = np.vstack([
            raw,
            np.full((cfg["max_frames"] - n, raw.shape[1]),
                    math.log(cfg["log_eps"]), dtype=np.float32),
        ])
        expected = (padded_raw - mean) / (std + cfg["cmvn_eps"])
        np.testing.assert_allclose(fixed, expected, rtol=1e-5, atol=1e-5)

    def test_band_cmvn_is_per_mel(self):
        """band 模式：逐 Mel 维归一化，静音填充值是 [n_mels] 向量。"""
        import math

        cfg = dict(config.FEATURE)
        cfg["cmvn"] = "band"
        self.assertEqual(features.cmvn_mode(cfg), "band")

        wav = audio_io.synth_speech("把客厅的灯调亮", seed=7)
        raw = features.fbank(wav, cfg)
        normed, pad = features.cmvn_normalize(raw, cfg)
        pad = np.asarray(pad)

        self.assertEqual(normed.shape, raw.shape)
        self.assertEqual(pad.shape, (cfg["n_mels"],))
        np.testing.assert_allclose(normed.mean(axis=0), 0.0, atol=1e-5)
        np.testing.assert_allclose(normed.std(axis=0), 1.0, atol=1e-3)
        # 各频带的静音值必须互不相同，否则等于退化成 global
        self.assertGreater(float(np.std(pad)), 1e-3)

        mean, std = features.cmvn_stats(raw, cfg)
        expected_pad = (math.log(cfg["log_eps"]) - mean) / (std + cfg["cmvn_eps"])
        np.testing.assert_allclose(pad, expected_pad, rtol=1e-6)

        # 向量填充：每行都等于 pad 向量
        padded = features.pad_to(normed[:10], 20, cfg, pad_value=pad)
        self.assertEqual(padded.shape, (20, cfg["n_mels"]))
        np.testing.assert_allclose(padded[10:], np.tile(pad, (10, 1)), rtol=1e-6)

    def test_frame_cmvn_keeps_spectral_envelope(self):
        """frame 模式：只减每帧跨带均值，跨带电平差（包络）保留；静音帧归一化后为 0。"""
        import math

        cfg = dict(config.FEATURE)
        cfg["cmvn"] = "frame"
        self.assertEqual(features.cmvn_mode(cfg), "frame")

        wav = audio_io.synth_speech("把客厅的灯调亮", seed=13)
        raw = features.fbank(wav, cfg)
        normed, pad = features.cmvn_normalize(raw, cfg)

        self.assertEqual(normed.shape, raw.shape)
        self.assertEqual(float(pad), 0.0)
        # 每帧跨带均值被减到 0
        np.testing.assert_allclose(normed.mean(axis=1), 0.0, atol=1e-5)
        # 包络不能被抹平：保留跨带差异（band 模式在这里会变成每带时间均值 0）
        self.assertGreater(float(normed.std(axis=1).mean()), 0.5)
        # 静音帧（40 维都贴 log_eps）归一化后正好是全 0，补 0 即等价于补静音
        silence = np.full((3, raw.shape[1]), math.log(cfg["log_eps"]), dtype=np.float32)
        silence_normed, _ = features.cmvn_normalize(silence, cfg)
        np.testing.assert_allclose(silence_normed, 0.0, atol=1e-6)

    def test_global_cmvn_still_supported(self):
        """global 模式保留兼容：静音填充值是标量。"""
        cfg = dict(config.FEATURE)
        cfg["cmvn"] = "global"
        wav = audio_io.synth_speech("开灯", seed=11)
        raw = features.fbank(wav, cfg)
        normed, pad = features.cmvn_normalize(raw, cfg)
        self.assertEqual(normed.shape, raw.shape)
        self.assertEqual(np.ndim(pad), 0)
        self.assertLess(abs(float(normed.mean())), 1e-5)

    def test_variable_length_input(self):
        """推理入口按桶对齐：T = bucket(有效帧数)，补齐段是静音值。"""
        cfg = config.FEATURE
        wav = audio_io.synth_speech("开灯", seed=9)
        adaptive = features.extract_input(wav)
        fixed, n_valid, pad_value = features.extract_fixed_with_len(wav)
        self.assertLess(n_valid, cfg["max_frames"])
        self.assertEqual(adaptive.shape[0], features.bucket_frames(n_valid))
        self.assertGreaterEqual(adaptive.shape[0], n_valid)
        np.testing.assert_allclose(adaptive[:n_valid], fixed[:n_valid], rtol=1e-6)
        if adaptive.shape[0] > n_valid:
            np.testing.assert_allclose(
                adaptive[n_valid:],
                np.broadcast_to(np.asarray(pad_value, dtype=np.float32), adaptive[n_valid:].shape),
                rtol=1e-6)

    def test_bucket_alignment(self):
        cfg = config.FEATURE
        bucket = cfg["length_bucket"]
        self.assertEqual(features.bucket_frames(100), 128)
        self.assertEqual(features.bucket_frames(128), 128)
        self.assertEqual(features.bucket_frames(1), bucket)
        self.assertEqual(features.bucket_frames(cfg["max_frames"] + 100),
                         cfg["max_frames"])
        self.assertEqual(features.bucket_frames(100) % bucket, 0)

    def test_mel_bins_monotonic(self):
        left, center, right = features.mel_bin_table()
        self.assertEqual(len(left), 40)
        self.assertTrue(np.all(left < center))
        self.assertTrue(np.all(center < right))
        self.assertLessEqual(int(right[-1]), config.FEATURE["n_fft"] // 2)

    def test_c_tables_export(self):
        with workspace_tmp() as d:
            path = os.path.join(d, "fbank_tables.h")
            features.export_c_tables(path)
            with open(path, encoding="utf-8") as f:
                text = f.read()
            for token in ("vc_fbank_window[400]", "vc_mel_left[40]",
                          "vc_mel_center[40]", "vc_mel_right[40]",
                          "VC_FBANK_SAMPLE_RATE   16000"):
                self.assertIn(token, text)


class TestProbeAudio(unittest.TestCase):
    def test_valid_and_corrupt(self):
        wav = audio_io.synth_speech("打开主卧的灯", seed=7)
        with workspace_tmp() as d:
            path = os.path.join(d, "ok.wav")
            audio_io.write_wav(path, wav)
            ok, reason = s2_build_dataset.probe_audio(path)
            self.assertTrue(ok, reason)

            bad = os.path.join(d, "bad.wav")
            with open(path, "rb") as f:
                data = f.read()
            with open(bad, "wb") as f:
                f.write(data[:100])
            ok, reason = s2_build_dataset.probe_audio(bad)
            self.assertFalse(ok)
            self.assertTrue(reason)

    def test_missing(self):
        ok, reason = s2_build_dataset.probe_audio(
            os.path.join(TMP_ROOT, "definitely_not_here.wav"))
        self.assertFalse(ok)
        self.assertIn("不存在", reason)


class TestExportCosyVoiceCsv(unittest.TestCase):
    def test_rows_match_s1_labels(self):
        rows, legal = s1a.build_rows()
        self.assertEqual(len(rows), legal)
        self.assertEqual(len(rows), len({r["text"] for r in rows}))
        self.assertGreaterEqual(len(rows), slots.num_legal_combos() * 3)

        combos = set()
        for r in rows:
            self.assertIn(r["action"], {"open", "close", "brighten", "darken", "switch_mode"})
            room_bits = [v for v in r["room_mask"].split(";")]
            self.assertEqual(len(room_bits), len(slots.ROOMS))
            self.assertEqual(sum(float(v) for v in room_bits), 1.0)
            if r["action"] == "switch_mode":
                mode_bits = [float(v) for v in r["mode_mask"].split(";")]
                self.assertEqual(sum(mode_bits), 1.0)
                self.assertTrue(r["mode_name"])
            combos.add((r["room_mask"], r["action"], r["mode_mask"]))
        self.assertEqual(len(combos), slots.num_legal_combos())


class TestAuditDuration(unittest.TestCase):
    def _args(self, **kwargs):
        values = {
            "tolerance": 0.05,
            "duration_column": "duration_sec",
            "top": 2,
            "max_frames": 256,
            "no_measure": False,
        }
        values.update(kwargs)
        return Namespace(**values)

    def test_frame_math(self):
        self.assertAlmostEqual(audit_duration.max_analyzed_sec(256), 2.575, places=6)
        self.assertEqual(audit_duration.fbank_frame_count(0), 0)
        self.assertEqual(audit_duration.fbank_frame_count(400), 1)
        self.assertEqual(audit_duration.fbank_frame_count(41200), 256)
        self.assertEqual(audit_duration.fbank_frame_count(41210), 256)
        self.assertEqual(audit_duration.fbank_frame_count(41360), 257)

    def test_measure_long_empty_and_short(self):
        args = self._args()
        max_sec = audit_duration.max_analyzed_sec(256)
        with workspace_tmp() as d:
            sr = config.SAMPLE_RATE
            long_path = os.path.join(d, "long.wav")
            audio_io.write_wav(long_path, np.zeros(sr * 3, dtype=np.float32))
            empty_path = os.path.join(d, "empty.wav")
            with open(empty_path, "wb"):
                pass
            short_path = os.path.join(d, "short.wav")
            audio_io.write_wav(short_path, np.zeros(int(sr * 0.01), dtype=np.float32))

            long_row = audit_duration.measure_item(
                {"path": long_path, "csv_duration": 3.0},
                args, 256, max_sec, 0.025,
            )
            self.assertIn("truncated", long_row["reasons"])
            self.assertGreater(long_row["excess_sec"], 0.4)
            self.assertTrue(long_row["measured"])

            empty_row = audit_duration.measure_item(
                {"path": empty_path, "csv_duration": 2.0},
                args, 256, max_sec, 0.025,
            )
            self.assertEqual(empty_row["reasons"], ["empty"])
            self.assertEqual(empty_row["duration_sec"], 2.0)

            short_row = audit_duration.measure_item(
                {"path": short_path, "csv_duration": 0.01},
                args, 256, max_sec, 0.025,
            )
            self.assertIn("too_short", short_row["reasons"])

    def test_build_summary(self):
        rows = [
            {"audio": "a.wav", "duration_sec": 3.0, "excess_sec": 0.425,
             "reasons": ["truncated"], "warnings": [], "error": "", "measured": True},
            {"audio": "b.wav", "duration_sec": 2.0, "excess_sec": 0.0,
             "reasons": ["empty"], "warnings": [], "error": "", "measured": False},
            {"audio": "c.wav", "duration_sec": 1.0, "excess_sec": 0.0,
             "reasons": [], "warnings": ["duration_mismatch"], "error": "",
             "measured": True},
        ]
        summary = audit_duration.build_summary(
            rows, self._args(), audit_duration.max_analyzed_sec(256), 0.025, "",
        )
        self.assertEqual(summary["total_files"], 3)
        self.assertEqual(summary["risk_files"], 2)
        self.assertEqual(summary["categories"]["truncated"]["files"], 1)
        self.assertEqual(summary["categories"]["empty"]["files"], 1)
        self.assertEqual(summary["duration_mismatch_files"], 1)
        self.assertEqual(len(summary["longest"]), 2)
        self.assertAlmostEqual(summary["truncated_lost_sec"], 0.425)


class TestInferOutput(unittest.TestCase):
    def test_render_intent(self):
        self.assertEqual(s6_infer.render_intent(1, 0, 0), "打开客厅的灯")
        self.assertEqual(s6_infer.render_intent(0, 2, 1), "把主卧的灯调亮")
        self.assertEqual(s6_infer.render_intent(3, 3, 3), "把走廊的灯调成夜灯模式")
        # 开灯不允许带「夜灯」参数
        self.assertEqual(s6_infer.render_intent(0, 0, 3), "")

    def test_make_result_and_json(self):
        probs = [np.zeros(c, dtype=np.float32) for c in slots.NUM_CLASSES]
        probs[0][1] = 0.90
        probs[0][0] = 0.05
        probs[1][0] = 0.95
        probs[2][0] = 0.80
        result = s6_infer.make_result(
            "a.wav", probs, config.THRESHOLDS, topk=2, duration_sec=1.5,
        )
        self.assertTrue(result["valid"])
        self.assertEqual(result["intent"], "打开客厅的灯")
        self.assertEqual(result["room"]["code"], "living")
        self.assertEqual(result["action"]["code"], "open")
        self.assertEqual(result["confidence"], 0.80)
        self.assertEqual(len(result["topk"]["room"]), 2)

        meta = {
            "backend": "surrogate",
            "backend_desc": "test",
            "thresholds": config.THRESHOLDS,
            "surrogate": True,
        }
        doc = s6_infer.json_document([result], meta)
        json.dumps(doc, ensure_ascii=False)      # 必须可序列化
        self.assertEqual(doc["results"][0]["audio"], "a.wav")

    def test_error_result_keeps_schema(self):
        result = s6_infer.error_result("bad.wav", "读不出来")
        self.assertFalse(result["valid"])
        self.assertEqual(result["reason"], "error")
        self.assertEqual(result["error"], "读不出来")
        self.assertEqual(result["room"]["id"], -1)
        self.assertEqual(result["param"]["text"], "<错误>")


class TestModelsAndQuant(unittest.TestCase):
    def test_param_estimate_positive(self):
        self.assertGreater(models.estimate_parameters(), 1000)

    def test_surrogate_shapes(self):
        model = models.NumpySurrogate()
        x = np.zeros((2, 1, config.FEATURE["max_frames"], 40), dtype=np.float32)
        probs = model.predict_proba(x)
        self.assertEqual([p.shape for p in probs],
                         [(2, c) for c in slots.NUM_CLASSES])
        for p in probs:
            np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-5)

    def test_headers_generation(self):
        with workspace_tmp() as d:
            info = quant.write_model_info(
                os.path.join(d, "model_info.h"),
                {"input": "in0", "room": "room", "action": "action", "param": "param"},
                quant.estimate_sizes(42354),
            )
            labels = quant.write_labels_header(os.path.join(d, "cmd_labels.h"))
            with open(info, encoding="utf-8") as f:
                info_text = f.read()
            with open(labels, encoding="utf-8") as f:
                labels_text = f.read()
            self.assertIn("VC_NUM_ROOMS", info_text)
            self.assertIn("vc_bind_allowed", labels_text)
            self.assertIn('"无效指令"', labels_text)


if __name__ == "__main__":
    unittest.main()
