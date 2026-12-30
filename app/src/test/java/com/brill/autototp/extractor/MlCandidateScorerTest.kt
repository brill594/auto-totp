package com.brill.autototp.extractor

import java.io.File
import kotlin.math.abs
import kotlin.math.exp
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MlCandidateScorerTest {

    private val smsPkg = "com.google.android.apps.messaging"
    private val gmailPkg = "com.google.android.gm"

    private fun loadBundledModel(): MlCandidateScorer {
        val candidates = listOf(
            File("src/main/assets/${MlCandidateScorer.ASSET_FILE_NAME}"),
            File("app/src/main/assets/${MlCandidateScorer.ASSET_FILE_NAME}")
        )
        val file = candidates.firstOrNull { it.isFile }
            ?: error("Could not locate ${MlCandidateScorer.ASSET_FILE_NAME} from ${File(".").absolutePath}")
        return file.inputStream().use { MlCandidateScorer.fromInputStream(it) }
    }

    @Test
    fun loadsBundledTinyMlpMetadataCleanly() {
        val scorer = loadBundledModel()
        assertEquals("v1_24f", scorer.schemaVersion)
        assertEquals("mlp", scorer.modelType)
        assertEquals(24, scorer.hiddenDim)
        assertEquals(0.55f, scorer.threshold, 1e-6f)
    }

    @Test
    fun executesRealForwardPassMathOnSyntheticModel() {
        // 2-feature, 2-hidden-unit MLP with known exact output:
        // x = [3.0, -1.0], mean = [1.0, 1.0], std = [2.0, 2.0] -> xn = [1.0, -1.0]
        // h0 = 0.5 + 1.0*2.0 + (-1.0)*1.0 = 1.5 -> ReLU(1.5) = 1.5
        // h1 = -2.0 + 1.0*0.5 + (-1.0)*0.5 = -2.0 -> ReLU(-2.0) = 0.0
        // logit = -0.25 + 1.5 * 0.8 + 0.0 * 9.0 = 0.95
        // prob = 1 / (1 + exp(-0.95))
        val syntheticJson = """
            {
              "schema_version": "v1_24f",
              "model_type": "mlp",
              "threshold": 0.5,
              "hidden_dim": 2,
              "mean": [1.0, 1.0],
              "std": [2.0, 2.0],
              "w1": [[2.0, 1.0], [0.5, 0.5]],
              "b1": [0.5, -2.0],
              "w2": [0.8, 9.0],
              "b2": -0.25
            }
        """.trimIndent()
        val scorer = MlCandidateScorer.fromJson(syntheticJson)
        val prob = scorer.scoreFeatures(floatArrayOf(3.0f, -1.0f))
        val expected = (1.0 / (1.0 + exp(-0.95))).toFloat()
        assertEquals(expected, prob, 1e-6f)
    }

    @Test
    fun matchesPythonFeaturizerReferenceScoresWithinTolerance() {
        val scorer = loadBundledModel()
        val generator = CandidateGenerator()

        // Ground-truth scores produced by ml/featurizer.py score_exported_model()
        // on ml/artifacts/otp_scorer_model.json.
        val referenceCases = listOf(
            MessageInput(
                packageName = smsPkg,
                text = "【示例银行】验证码821533，您正在登录网银，如非本人操作，请联系95555。"
            ) to listOf("821533" to 0.99953327f, "95555" to 0.00414225f),
            MessageInput(
                packageName = gmailPkg,
                sender = "GitHub",
                title = "Your GitHub launch code",
                bigText = "Enter verification code 482910 to sign in. Valid for 15 minutes."
            ) to listOf("482910" to 0.99889627f),
            MessageInput(
                packageName = gmailPkg,
                sender = "Cloudflare",
                title = "Verification Code",
                bigText = "Use code: A7K9P2 to verify your email address."
            ) to listOf("A7K9P2" to 0.99851121f),
            MessageInput(
                packageName = gmailPkg,
                sender = "Exa",
                title = "Exa",
                text = "Sign in to Exa Dashboard",
                bigText = "Sign in to Exa Dashboard\nSign in to Exa Dashboard UXBELM Enter this code to sign in as user@example.com Sign in to the Dashboard If you didn't try to log in, you can ignore this email"
            ) to listOf("UXBELM" to 0.97771862f),
            MessageInput(
                packageName = gmailPkg,
                sender = "Nintendo",
                title = "認証コードのお知らせ",
                bigText = "ニンテンドーアカウントの認証コードは 618402 です。有効期限は10分です。"
            ) to listOf("618402" to 0.99881674f),
            MessageInput(
                packageName = gmailPkg,
                sender = "Notion",
                title = "Login code",
                bigText = "Your temporary login code is 291-847. If you didn't request this, ignore it."
            ) to listOf("291847" to 0.99966446f),
            MessageInput(
                packageName = gmailPkg,
                sender = "Google",
                title = "G-593821 is your Google verification code.",
                bigText = ""
            ) to listOf("593821" to 0.99573841f),
            MessageInput(
                packageName = smsPkg,
                text = "您尾号为3431的借记卡已于 2026-12-22 21:59 办理了销卡交易，感谢您的使用。【示例银行】"
            ) to listOf("3431" to 0.00006419f),
            MessageInput(
                packageName = smsPkg,
                text = "【反诈中心】如有疑问请及时拨打110或96110。"
            ) to listOf("96110" to 0.00015471f),
            MessageInput(
                packageName = smsPkg,
                text = "Your Amazon order #482910 has shipped! Total: $1280. Track at https://example.com/t/9K2M4P"
            ) to listOf("482910" to 0.00372257f, "1280" to 0.00022802f)
        )

        for ((msg, expectedList) in referenceCases) {
            val candidates = generator.generate(msg)
            assertEquals("Candidate count mismatch for ${msg.combinedText()}", expectedList.size, candidates.size)
            for ((cand, expectedPair) in candidates.zip(expectedList)) {
                val (expectedCode, expectedScore) = expectedPair
                assertEquals(expectedCode, cand.code)
                val actualScore = scorer.score(msg, cand)
                val diff = abs(actualScore - expectedScore)
                assertTrue(
                    "Parity mismatch for code=$expectedCode: actual=$actualScore expected=$expectedScore diff=$diff",
                    diff <= 1e-5f
                )
            }
        }
    }

    @Test
    fun extractsAllPositivesAndRejectsAllHardNegativesWithMlScorer() {
        val extractor = OtpExtractor(scorer = loadBundledModel())

        val smsPositives = listOf(
            "【示例银行】验证码821533，您正在登录网银，如非本人操作，请联系95555。" to "821533",
            "【示例银联】验证码152906，有效期5分钟。您正在登录云闪付APP，请勿告知他人。" to "152906",
            "【示例搜索】验证码：315968 。验证码提供他人可能导致账号被盗。" to "315968",
            "【示例地图】验证码：1497，如非本人操作，请忽略本短信。" to "1497",
            "【示例速运】验证码909997，用于安全中心验证。10分钟内有效。" to "909997",
            "【运营商】(验证密码)837357。您正在线上渠道兑换统一营销流量日包-1GB（编号：25JT200001）。" to "837357",
            "【订购确认提醒】您已阅知并同意开通，请在10分钟内回复【236399】确认订购，回复其他内容则不订购。" to "236399"
        )
        for ((body, expected) in smsPositives) {
            val res = extractor.extract(MessageInput(packageName = smsPkg, text = body))
            assertEquals("ML failed on SMS: $body", expected, res?.code)
        }

        val emailPositives = listOf(
            Triple("GitHub", "Your GitHub launch code", "Enter verification code 482910 to sign in. Valid for 15 minutes.") to "482910",
            Triple("OpenAI", "您的登录验证码", "您好，您的一次性验证码为：739 204，10分钟内有效，请勿泄露给他人。") to "739204",
            Triple("Cloudflare", "Verification Code", "Use code: A7K9P2 to verify your email address.") to "A7K9P2",
            Triple("Exa", "Sign in to Exa Dashboard", "Sign in to Exa Dashboard UXBELM Enter this code to sign in as user@example.com Sign in to the Dashboard If you didn't try to log in, you can ignore this email") to "UXBELM",
            Triple("Workspace", "Sign in to Workspace", "Enter the following code to sign in:\n\nBHTXVM\n\nIf you did not request this, ignore it.") to "BHTXVM",
            Triple("Google", "G-593821 is your Google verification code.", "") to "593821",
            Triple("Nintendo", "認証コードのお知らせ", "ニンテンドーアカウントの認証コードは 618402 です。有効期限は10分です。") to "618402",
            Triple("Notion", "Login code", "Your temporary login code is 291-847. If you didn't request this, ignore it.") to "291847"
        )
        for ((caseTriple, expected) in emailPositives) {
            val (sender, title, body) = caseTriple
            val res = extractor.extract(
                MessageInput(packageName = gmailPkg, sender = sender, title = title, bigText = body)
            )
            assertEquals("ML failed on Gmail: $title / $body", expected, res?.code)
        }

        val hardNegatives = listOf(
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
            "ACTION REQUIRED: VERIFY YOUR ACCOUNT NOW",
            "URGENT: YOUR SECURITY CODE HAS EXPIRED. PLEASE REQUEST A NEW ONE.",
            "Your ACMEHQ verification code has expired. Please request a new one.",
            "[ACMEHQ] Your verification code has expired.",
            "ACMEHQ: Your verification code was changed.",
            "Use this code at checkout: SAVE20 for 20% off! Unsubscribe.",
            "Enter coupon code: XZPQWK at checkout for 30% off. Unsubscribe.",
            "Use this code XZPQWK for 30% off! Unsubscribe."
        )
        for (body in hardNegatives) {
            val res = extractor.extract(MessageInput(packageName = smsPkg, text = body))
            assertNull("ML false positive on: $body -> got ${res?.code} (score=${res?.confidence})", res)
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsMalformedOrUnsupportedModelJson() {
        MlCandidateScorer.fromJson("""{"schema_version":"v1_24f","model_type":"gbdt"}""")
    }
}
