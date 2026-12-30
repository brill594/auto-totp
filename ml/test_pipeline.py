"""Unit, parity, leakage, quality-gate, and regression tests for the AutoTOTP ML pipeline.

Run with:
    python3 ml/test_pipeline.py
"""

from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from dataset_gen import CATEGORY_SPECS, generate_dataset, summarize_dataset
from featurizer import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    CandidateGenerator,
    HeuristicCandidateScorer,
    MessageInput,
    extract_otp,
    score_exported_model,
)

ARTIFACTS_DIR = ML_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "otp_scorer_model.json"
REPORT_PATH = ARTIFACTS_DIR / "eval_report.json"

SMS_PKG = "com.google.android.apps.messaging"
GMAIL_PKG = "com.google.android.gm"


class TestFeatureParity(unittest.TestCase):
    """Verify exact parity with Kotlin OtpModels.kt & CandidateGenerator.kt."""

    def setUp(self) -> None:
        self.gen = CandidateGenerator()
        self.heur = HeuristicCandidateScorer()

    def test_feature_schema_length_and_order(self) -> None:
        expected_names = (
            "length",
            "isAllDigits",
            "isSixDigits",
            "isFourDigits",
            "hasMixedAlphaNum",
            "isSplitSixDigit",
            "hasGPrefix",
            "looksLikeYear",
            "looksLikeHotline",
            "hasStrongKeywordLeft",
            "hasStrongKeywordRight",
            "hasStrongKeywordGlobal",
            "nearestStrongKeywordDistNorm",
            "hasSupportingOtpCue",
            "hasReplyConfirmCue",
            "hasBracketAround",
            "hasColonBefore",
            "hasNegativePrefix",
            "hasNegativeSuffix",
            "hasNegativeMessageContext",
            "hasPromoOrDeliveryOnly",
            "isEmailSource",
            "isSmsSource",
            "relativePosition",
        )
        self.assertEqual(len(FEATURE_NAMES), 24)
        self.assertEqual(FEATURE_NAMES, expected_names)

    def test_message_input_combined_text_and_sources(self) -> None:
        m1 = MessageInput(GMAIL_PKG, title="Code", text="123456", big_text="Your code is 123456")
        self.assertEqual(m1.combined_text(), "Code\nYour code is 123456")
        self.assertTrue(m1.is_email_source)
        self.assertFalse(m1.is_sms_source)

        m2 = MessageInput(GMAIL_PKG, title="Subj", text="Extra", big_text="Full body")
        self.assertEqual(m2.combined_text(), "Subj\nFull body\nExtra")

        m3 = MessageInput(SMS_PKG, title="Same", text="Same")
        self.assertEqual(m3.combined_text(), "Same")
        self.assertTrue(m3.is_sms_source)
        self.assertFalse(m3.is_email_source)

    def test_noise_masking_preserves_length_and_cjk_boundaries(self) -> None:
        raw = (
            "点击https://dx.10086.cn/A/4WiEEw或查看cmbt.cn/a/VBk?lF03。\n"
            "时间2026年12月21日08时27分49秒，手机158****2263，凭101-6-3008取件。"
        )
        masked = self.gen.mask_noise(raw)
        self.assertEqual(len(masked), len(raw))
        self.assertEqual(masked.count("\n"), raw.count("\n"))
        for noise in ("4WiEEw", "lF03", "2026", "08时27分49秒", "158", "2263", "101-6-3008"):
            self.assertNotIn(noise, masked, f"Noise not masked: {noise}")
        cands = self.gen.generate(MessageInput(SMS_PKG, text=raw))
        self.assertEqual(cands, [], f"Expected 0 candidates after masking, got {[c.code for c in cands]}")

    def test_candidate_recall_and_unit_filtering(self) -> None:
        # Google G-prefix: " is your Google verification" is 28 chars, so "verification code"
        # starts at offset 16 and extends past the 28-char rightWindow (matching CandidateGenerator.kt)
        cands = self.gen.generate(MessageInput(GMAIL_PKG, title="G-593821 is your Google verification code."))
        self.assertEqual([c.code for c in cands], ["593821"])
        f = cands[0].features
        self.assertTrue(f.has_g_prefix)
        self.assertTrue(f.is_six_digits)
        self.assertTrue(f.has_strong_keyword_global)
        self.assertFalse(f.has_strong_keyword_right)
        self.assertEqual(f.nearest_strong_keyword_dist, 16)
        self.assertTrue(f.is_email_source)
        self.assertEqual(len(f.to_float_list()), 24)

        # Short right-window where "verification code" fits completely inside 28 chars
        c_short = self.gen.generate(MessageInput(SMS_PKG, text="593821 is verification code"))
        self.assertTrue(c_short[0].features.has_strong_keyword_right)
        self.assertEqual(c_short[0].features.nearest_strong_keyword_dist, 4)

        # Split 6-digit codes (space and hyphen)
        c1 = self.gen.generate(MessageInput(GMAIL_PKG, big_text="验证码为：739 204，10分钟内有效"))
        self.assertEqual([c.code for c in c1], ["739204"])
        self.assertTrue(c1[0].features.is_split_six_digit)
        self.assertTrue(c1[0].features.has_colon_before)

        c2 = self.gen.generate(MessageInput(GMAIL_PKG, big_text="Your login code is 291-847."))
        self.assertEqual([c.code for c in c2], ["291847"])
        self.assertTrue(c2[0].features.is_split_six_digit)

        # Alphanumeric code recalled, unit tokens skipped
        c3 = self.gen.generate(MessageInput(GMAIL_PKG, big_text="Use code: A7K9P2 within 10min for 50GB plan."))
        self.assertEqual([c.code for c in c3], ["A7K9P2"])
        self.assertTrue(c3[0].features.has_mixed_alpha_num)
        self.assertFalse(c3[0].features.is_all_digits)
        self.assertTrue(c3[0].features.has_colon_before)

        # All-uppercase alphabetic English OTP (Exa style) recalled with right-context keyword
        c4 = self.gen.generate(
            MessageInput(
                GMAIL_PKG,
                sender="Exa",
                title="Exa",
                text="Sign in to Exa Dashboard",
                big_text=(
                    "Sign in to Exa Dashboard\n"
                    "Sign in to Exa Dashboard UXBELM Enter this code to sign in as user@example.com "
                    "Sign in to the Dashboard If you didn't try to log in, you can ignore this email"
                ),
            )
        )
        self.assertEqual([c.code for c in c4], ["UXBELM"])
        self.assertTrue(c4[0].features.has_mixed_alpha_num)
        self.assertTrue(c4[0].features.has_strong_keyword_right)
        self.assertEqual(c4[0].features.nearest_strong_keyword_dist, 1)
        self.assertTrue(c4[0].features.has_supporting_otp_cue)

        # ALL-CAPS headers / expired alerts / brand-before-keyword do NOT emit false candidates
        for noise_text in (
            "ACTION REQUIRED: VERIFY YOUR ACCOUNT NOW",
            "URGENT: YOUR SECURITY CODE HAS EXPIRED. PLEASE REQUEST A NEW ONE.",
            "Your ACMEHQ verification code has expired. Please request a new one.",
            "[ACMEHQ] Your verification code has expired.",
            "ACMEHQ: Your verification code was changed.",
        ):
            self.assertEqual(
                self.gen.generate(MessageInput(GMAIL_PKG, big_text=noise_text)),
                [],
                f"Unexpected candidate on ALL-CAPS noise: {noise_text}",
            )

    def test_exact_feature_values_on_complex_messages(self) -> None:
        # Bank SMS with OTP + hotline
        msg = MessageInput(SMS_PKG, text="【示例银行】验证码821533，您正在登录网银，如非本人操作，请联系95555。")
        cands = self.gen.generate(msg)
        self.assertEqual([c.code for c in cands], ["821533", "95555"])

        otp_f = cands[0].features
        self.assertEqual(otp_f.length, 6)
        self.assertTrue(otp_f.is_all_digits)
        self.assertTrue(otp_f.is_six_digits)
        self.assertTrue(otp_f.has_strong_keyword_left)
        self.assertEqual(otp_f.nearest_strong_keyword_dist, 0)
        self.assertTrue(otp_f.has_supporting_otp_cue)
        self.assertFalse(otp_f.has_negative_prefix)
        self.assertFalse(otp_f.looks_like_hotline)

        hot_f = cands[1].features
        self.assertEqual(hot_f.length, 5)
        self.assertTrue(hot_f.looks_like_hotline)
        self.assertTrue(hot_f.has_negative_prefix)
        self.assertEqual(self.heur.score(msg, cands[1]), 0.01)

        # Reply-confirm SMS with bracket around code and no strong OTP keyword
        reply_msg = MessageInput(
            SMS_PKG,
            text="【订购确认提醒】您已阅知并同意开通，请在10分钟内回复【236399】确认订购，回复其他内容则不订购。",
        )
        rcands = self.gen.generate(reply_msg)
        self.assertEqual([c.code for c in rcands], ["236399"])
        rf = rcands[0].features
        self.assertFalse(rf.has_strong_keyword_global)
        self.assertTrue(rf.has_reply_confirm_cue)
        self.assertTrue(rf.has_bracket_around)
        self.assertEqual(rf.nearest_strong_keyword_dist, 999)
        self.assertAlmostEqual(rf.to_float_list()[12], 1.0, places=6)

        # Carrier promo-adjacent OTP: hasNegativeMessageContext=True, hasPromoOrDeliveryOnly=False
        car_msg = MessageInput(
            SMS_PKG,
            text="【运营商】(验证密码)837357。您正在线上渠道兑换统一营销流量日包-1GB（编号：25JT200001）。",
        )
        ccands = self.gen.generate(car_msg)
        self.assertEqual([c.code for c in ccands], ["837357"])
        cf = ccands[0].features
        self.assertTrue(cf.has_negative_message_context)
        self.assertFalse(cf.has_promo_or_delivery_only)
        self.assertTrue(cf.has_strong_keyword_left)
        self.assertEqual(cf.nearest_strong_keyword_dist, 1)


class TestDatasetAndLeakage(unittest.TestCase):
    """Verify dataset scale, stratification, Stage-1 recall, and zero template leakage."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.records = generate_dataset(seed=42)
        cls.summary = summarize_dataset(cls.records)

    def test_dataset_size_and_balance(self) -> None:
        self.assertGreaterEqual(len(self.records), 6000)
        pos = sum(1 for r in self.records if r.is_positive)
        neg = sum(1 for r in self.records if not r.is_positive)
        self.assertGreaterEqual(pos, 3000)
        self.assertGreaterEqual(neg, 3000)

    def test_zero_template_family_leakage(self) -> None:
        leak = self.summary["template_family_leakage"]
        self.assertTrue(leak["zero_leakage"], f"Template family leakage detected: {leak}")  # type: ignore[index]
        self.assertEqual(leak["train_val_overlap"], [])  # type: ignore[index]
        self.assertEqual(leak["train_test_overlap"], [])  # type: ignore[index]
        self.assertEqual(leak["val_test_overlap"], [])  # type: ignore[index]

    def test_zero_exact_text_leakage_across_splits(self) -> None:
        by_split = {"train": set(), "val": set(), "test": set()}
        for r in self.records:
            by_split[r.split].add(r.message.combined_text())
        self.assertEqual(by_split["train"] & by_split["val"], set())
        self.assertEqual(by_split["train"] & by_split["test"], set())
        self.assertEqual(by_split["val"] & by_split["test"], set())

    def test_all_categories_and_languages_present_in_every_split(self) -> None:
        expected_cats = {spec[0] for spec in CATEGORY_SPECS}
        for split in ("train", "val", "test"):
            split_cats = set(self.summary["splits"][split]["by_category"].keys())  # type: ignore[index]
            self.assertEqual(split_cats, expected_cats, f"Missing categories in split {split}")

        langs = {r.language for r in self.records}
        self.assertTrue({"zh", "en", "ja", "mixed"}.issubset(langs))
        sources = {r.source for r in self.records}
        self.assertEqual(sources, {"sms", "email"})

    def test_stage1_recall_on_all_positives(self) -> None:
        gen = CandidateGenerator()
        pos_recs = [r for r in self.records if r.is_positive]
        recalled = sum(
            1 for r in pos_recs if any(c.code == r.expected_code for c in gen.generate(r.message))
        )
        recall = recalled / float(len(pos_recs))
        self.assertGreaterEqual(recall, 0.995, f"Stage 1 recall too low: {recall:.4f}")


class TestModelArtifactsAndQuality(unittest.TestCase):
    """Verify exported model artifacts, size budget, quality gates, and latency."""

    @classmethod
    def setUpClass(cls) -> None:
        assert MODEL_PATH.exists(), f"Missing model artifact: {MODEL_PATH}"
        assert REPORT_PATH.exists(), f"Missing eval report: {REPORT_PATH}"
        cls.model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        cls.report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        cls.gen = CandidateGenerator()
        cls.records = generate_dataset(seed=42)

    def test_model_size_under_200kb_and_schema_matches(self) -> None:
        size_bytes = MODEL_PATH.stat().st_size
        self.assertLess(size_bytes, 200 * 1024, f"Model exceeds 200 KB: {size_bytes} bytes")
        self.assertEqual(self.model["schema_version"], FEATURE_SCHEMA_VERSION)
        self.assertEqual(tuple(self.model["feature_names"]), FEATURE_NAMES)
        self.assertIn(self.model["model_type"], ("gbdt", "logistic_regression", "mlp"))
        self.assertGreater(float(self.model["threshold"]), 0.0)
        self.assertLess(float(self.model["threshold"]), 1.0)

    def test_report_compares_at_least_two_ml_models(self) -> None:
        models = self.report["models"]
        ml_models = [k for k, v in models.items() if v.get("model_type") != "heuristic"]
        self.assertGreaterEqual(len(ml_models), 2, f"Expected >=2 ML classifiers, got {ml_models}")
        self.assertIn(self.report["selected_model"], ml_models)

    def test_held_out_test_metrics_meet_quality_gates_live(self) -> None:
        test_recs = [r for r in self.records if r.split == "test"]
        thr = float(self.model["threshold"])
        sfn = lambda _msg, c: score_exported_model(self.model, c.features.to_float_list())

        tp = fp = fn = tn = 0
        neg_by_cat: dict[str, list[int]] = {}
        for r in test_recs:
            res = extract_otp(r.message, sfn, thr, self.gen)
            if r.is_positive:
                if res is not None and res.code == r.expected_code:
                    tp += 1
                else:
                    fn += 1
                    if res is not None:
                        fp += 1
            else:
                neg_by_cat.setdefault(r.category, [0, 0])
                neg_by_cat[r.category][0] += 1
                if res is not None:
                    fp += 1
                    neg_by_cat[r.category][1] += 1
                else:
                    tn += 1

        precision = tp / float(tp + fp)
        recall = tp / float(tp + fn)
        self.assertGreaterEqual(precision, 0.99, f"Test precision {precision:.4f} < 0.99")
        self.assertGreaterEqual(recall, 0.985, f"Test recall {recall:.4f} < 0.985")

        # Confirm eval_report matches live evaluation
        sel_test = self.report["models"][self.report["selected_model"]]["test"]["message_level"]
        self.assertEqual(sel_test["tp"], tp)
        self.assertEqual(sel_test["fp"], fp)
        self.assertEqual(sel_test["fn"], fn)
        self.assertEqual(sel_test["tn"], tn)

        # Verify low per-category hard-negative FPR
        for cat, (tot, fps) in neg_by_cat.items():
            fpr = fps / float(tot)
            self.assertLessEqual(fpr, 0.02, f"High FPR on {cat}: {fps}/{tot} ({fpr:.4f})")

    def test_inference_latency_under_1ms(self) -> None:
        sample = self.gen.generate(
            MessageInput(SMS_PKG, text="【示例银行】验证码821533，您正在登录网银，如非本人操作，请联系95555。")
        )[0].features.to_float_list()
        iters = 1000
        t0 = time.perf_counter()
        for _ in range(iters):
            score_exported_model(self.model, sample)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / iters
        self.assertLess(avg_ms, 1.0, f"Inference latency {avg_ms:.4f} ms >= 1.0 ms")


class TestRealWorldRegression(unittest.TestCase):
    """Verify 100% pass on all OtpExtractorTest.kt real-world patterns + adversarial cases."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        cls.thr = float(cls.model["threshold"])
        cls.gen = CandidateGenerator()
        cls.sfn = staticmethod(lambda _msg, c: score_exported_model(cls.model, c.features.to_float_list()))

    def _extract(self, msg: MessageInput):
        return extract_otp(msg, self.sfn, self.thr, self.gen)

    def test_chinese_sms_positives(self) -> None:
        cases = [
            ("【示例银行】验证码821533，您正在登录网银，如非本人操作，请联系95555。", "821533"),
            ("【示例银联】验证码152906，有效期5分钟。您正在登录云闪付APP，请勿告知他人。", "152906"),
            ("【示例搜索】验证码：315968 。验证码提供他人可能导致账号被盗。", "315968"),
            ("【示例地图】验证码：1497，如非本人操作，请忽略本短信。", "1497"),
            ("【示例速运】验证码909997，用于安全中心验证。10分钟内有效。", "909997"),
            ("【运营商】(验证密码)837357。您正在线上渠道兑换统一营销流量日包-1GB（编号：25JT200001）。", "837357"),
            ("【订购确认提醒】您已阅知并同意开通，请在10分钟内回复【236399】确认订购，回复其他内容则不订购。", "236399"),
        ]
        for body, expected in cases:
            res = self._extract(MessageInput(SMS_PKG, text=body))
            self.assertIsNotNone(res, f"Missed positive SMS: {body}")
            self.assertEqual(res.code, expected, f"Wrong code for: {body}")

    def test_multilingual_email_positives(self) -> None:
        cases = [
            ("GitHub", "Your GitHub launch code", "Enter verification code 482910 to sign in. Valid for 15 minutes.", "482910"),
            ("OpenAI", "您的登录验证码", "您好，您的一次性验证码为：739 204，10分钟内有效，请勿泄露给他人。", "739204"),
            ("Cloudflare", "Verification Code", "Use code: A7K9P2 to verify your email address.", "A7K9P2"),
            (
                "Exa",
                "Sign in to Exa Dashboard",
                "Sign in to Exa Dashboard UXBELM Enter this code to sign in as user@example.com "
                "Sign in to the Dashboard If you didn't try to log in, you can ignore this email",
                "UXBELM",
            ),
            (
                "Workspace",
                "Sign in to Workspace",
                "Enter the following code to sign in:\n\nBHTXVM\n\nIf you did not request this, ignore it.",
                "BHTXVM",
            ),
            ("Google", "G-593821 is your Google verification code.", "", "593821"),
            ("Nintendo", "認証コードのお知らせ", "ニンテンドーアカウントの認証コードは 618402 です。有効期限は10分です。", "618402"),
            ("Notion", "Login code", "Your temporary login code is 291-847. If you didn't request this, ignore it.", "291847"),
        ]
        for sender, title, body, expected in cases:
            res = self._extract(MessageInput(GMAIL_PKG, sender=sender, title=title, big_text=body))
            self.assertIsNotNone(res, f"Missed positive email: {title}")
            self.assertEqual(res.code, expected, f"Wrong code for email: {title}")

    def test_real_world_and_adversarial_hard_negatives(self) -> None:
        negatives = [
            "【菜鸟驿站】您有1个包裹已到社区菜鸟驿站，请凭101-6-3008取件",
            "【快递通知】凭33-3-1025到北二楼菜鸟驿站取货，地址：兴隆段266号",
            "【菜鸟驿站】请凭110-4-2023, 121-4-2003到菜鸟驿站取件",
            "您尾号为3431的借记卡已于2026-12-22 21:59办理了销卡交易，感谢您的使用。【示例银行】",
            "【示例银行】2026年12月31日前报名活动，快捷消费累计满1000元可参与抽奖，活动链接：https://mbs.example.cn/v/jI3u2",
            "【示例银行】业务提醒：您有红包即将过期，查看>> cmbt.cn/a/VBk?lF03 。拒收请回复R",
            "【权益领取提醒】可领话费兑换券（0.39元*7张），请点击 https://dx.10086.cn/A/4WiEEw 查看。退订咨询10086。",
            "【到期提醒】尊敬的客户，您的5GB流量日包（编号：25SN200138）将于2026年12月21日08时27分49秒到期。【运营商】",
            "【流量提醒】截至12月20日11时24分，您158****2263本月1GB流量日包内流量已用完。",
            "【反诈中心】如有疑问请及时拨打110或96110。",
            "Your Amazon order #482910 has shipped! Total: $1280. Track at https://example.com/t/9K2M4P",
            "【示例出行】提供一键导航服务，点击查看>https://a.example.com/0x7Arj 拒收请回复R",
            # Extra adversarial hard negatives
            "【内部通知】工号KDH0386Q已完成编号：25SN201307的报销审批。",
            "【国家反诈中心】2026年电信诈骗高发，切勿向陌生人透露短信验证码，请牢记三不一多，报警请拨打96110。",
            "【示例银行】反诈提示：我行工作人员绝不会向您索要短信验证码或支付密码，详询95555或96110。",
            "【国家反诈中心】警惕冒充客服索要验证码，若接到40081234等陌生来电要求转账请牢记三不一多。",
            "【示例银行】您的电子回单参考号543105已生成，消费金额已入账。安全提示：我行绝不会向您索要短信验证码，切勿泄露。",
            "ACTION REQUIRED: VERIFY YOUR ACCOUNT NOW",
            "URGENT: YOUR SECURITY CODE HAS EXPIRED. PLEASE REQUEST A NEW ONE.",
            "Your ACMEHQ verification code has expired. Please request a new one.",
            "[ACMEHQ] Your verification code has expired.",
            "ACMEHQ: Your verification code was changed.",
            "Use this code at checkout: SAVE20 for 20% off! Unsubscribe.",
            "Enter coupon code: XZPQWK at checkout for 30% off. Unsubscribe.",
            "Use this code XZPQWK for 30% off! Unsubscribe.",
        ]
        for body in negatives:
            res = self._extract(MessageInput(SMS_PKG, text=body))
            self.assertIsNone(
                res,
                f"False positive on hard negative: {body} -> {res.code if res else None} "
                f"(conf={res.confidence if res else None})",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
