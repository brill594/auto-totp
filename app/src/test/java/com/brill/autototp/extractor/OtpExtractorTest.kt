package com.brill.autototp.extractor

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class OtpExtractorTest {

    private val extractor = OtpExtractor()
    private val smsPkg = "com.google.android.apps.messaging"
    private val gmailPkg = "com.google.android.gm"

    @Test
    fun extractsChineseSmsOtps() {
        val cases = listOf(
            "【示例银行】验证码821533，您正在登录网银，如非本人操作，请联系95555。" to "821533",
            "【示例银联】验证码152906，有效期5分钟。您正在登录云闪付APP，请勿告知他人。" to "152906",
            "【示例搜索】验证码：315968 。验证码提供他人可能导致账号被盗。" to "315968",
            "【示例地图】验证码：1497，如非本人操作，请忽略本短信。" to "1497",
            "【示例速运】验证码909997，用于安全中心验证。10分钟内有效。" to "909997",
            "【运营商】(验证密码)837357。您正在线上渠道兑换统一营销流量日包-1GB（编号：25JT200001）。" to "837357",
            "【订购确认提醒】您已阅知并同意开通，请在10分钟内回复【236399】确认订购，回复其他内容则不订购。" to "236399"
        )
        for ((body, expected) in cases) {
            val res = extractor.extract(MessageInput(packageName = smsPkg, text = body))
            assertEquals("Failed for: $body", expected, res?.code)
        }
    }

    @Test
    fun extractsMultilingualEmailOtps() {
        val cases = listOf(
            Triple("GitHub", "Your GitHub launch code", "Enter verification code 482910 to sign in. Valid for 15 minutes.") to "482910",
            Triple("OpenAI", "您的登录验证码", "您好，您的一次性验证码为：739 204，10分钟内有效，请勿泄露给他人。") to "739204",
            Triple("Cloudflare", "Verification Code", "Use code: A7K9P2 to verify your email address.") to "A7K9P2",
            Triple("Exa", "Sign in to Exa Dashboard", "Sign in to Exa Dashboard UXBELM Enter this code to sign in as user@example.com Sign in to the Dashboard If you didn't try to log in, you can ignore this email") to "UXBELM",
            Triple("Workspace", "Sign in to Workspace", "Enter the following code to sign in:\n\nBHTXVM\n\nIf you did not request this, ignore it.") to "BHTXVM",
            Triple("Google", "G-593821 is your Google verification code.", "") to "593821",
            Triple("Nintendo", "認証コードのお知らせ", "ニンテンドーアカウントの認証コードは 618402 です。有効期限は10分です。") to "618402",
            Triple("Notion", "Login code", "Your temporary login code is 291-847. If you didn't request this, ignore it.") to "291847"
        )
        for ((caseTriple, expected) in cases) {
            val (sender, title, body) = caseTriple
            val res = extractor.extract(MessageInput(packageName = gmailPkg, sender = sender, title = title, bigText = body))
            assertEquals("Failed for email: $title / $body", expected, res?.code)
        }
    }

    @Test
    fun rejectsHardNegativesFromRealWorldPatterns() {
        val negatives = listOf(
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
        for (body in negatives) {
            val res = extractor.extract(MessageInput(packageName = smsPkg, text = body))
            assertNull("False positive on: $body -> got ${res?.code} (score=${res?.confidence})", res)
        }
    }
}
