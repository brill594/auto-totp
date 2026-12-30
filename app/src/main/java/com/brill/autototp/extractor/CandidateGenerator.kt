package com.brill.autototp.extractor

import kotlin.math.abs

/**
 * Stage 1 of the 2-stage OTP extraction pipeline:
 * 1. Sanitize noise (URLs, dates, timestamps, masked phones, pickup codes) while preserving indices.
 * 2. Recall all plausible OTP token candidates.
 * 3. Compute fixed-schema CandidateFeatures for scoring (heuristic or ML).
 */
class CandidateGenerator {

    companion object {
        // Mask URLs (with or without scheme), emails, dates, times, masked phones, 3-part pickup codes.
        private val NOISE_PATTERNS = listOf(
            Regex("""https?://\S+""", RegexOption.IGNORE_CASE),
            Regex("""\b[a-z0-9](?:[a-z0-9-]{0,30}[a-z0-9])?\.(?:cn|com|net|org|io|app|co|me|cc|tv|gov|edu|jp|uk|de)(?:/[^\s，。,；;！？!?"'”’】）)]*)?""", RegexOption.IGNORE_CASE),
            Regex("""[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"""),
            Regex("""\b\d{4}[-/.年]\d{1,2}[-/.月]\d{1,2}日?\b"""),
            Regex("""\d{1,2}月\d{1,2}日"""),
            Regex("""\d{1,2}时\d{1,2}分(?:\d{1,2}秒)?"""),
            Regex("""\b\d{1,2}:\d{2}(?::\d{2})?\b"""),
            Regex("""\d{3}\*{3,5}\d{3,4}"""),
            Regex("""\b\d{1,4}-\d{1,3}-\d{2,5}\b"""), // Express pickup codes like 101-6-3008
            Regex("""(?<![A-Za-z0-9])\d{11,}(?![A-Za-z0-9])""") // Long phone/order numbers
        )

        // Matches:
        // 1) G-123456 (Google SMS OTP)
        // 2) Split 6-digit OTP like "123 456" or "123-456"
        // 3) Standard 4-8 digit pure numbers
        // 4) Mixed 5-8 char uppercase/alphanumeric codes containing at least one digit and one letter
        private val CANDIDATE_REGEX = Regex(
            """(?<![A-Za-z0-9])(?:G-(\d{6})|(\d{3})[ \-](\d{3})|(\d{4,8})|([A-Za-z0-9]{5,8}))(?![A-Za-z0-9])"""
        )

        private val STRONG_OTP_KEYWORDS = listOf(
            // Chinese
            "验证码", "校验码", "动态码", "动态密码", "验证密码", "确认码", "安全码", "登录码",
            "随机码", "认证码", "一次性密码", "一次性代码", "短信码", "激活码", "身份验证",
            // English
            "verification code", "verify code", "security code", "login code",
            "sign-in code", "signin code", "sign in code", "one-time password",
            "one-time code", "one time code", "one time password", "passcode",
            "auth code", "authentication code", "confirmation code", "confirm code",
            "access code", "pin code", "2fa code", "otp", "totp",
            "your code is", "use code", "enter code", "code is", "code:",
            "enter this code", "enter the code", "use this code", "use the code",
            "following code", "temporary code", "single-use code",
            "code to sign in", "code to log in", "code to verify",
            // Japanese
            "認証コード", "確認コード", "セキュリティコード", "ワンタイムパスワード", "認証番号"
        )

        private val SUPPORTING_OTP_CUES = listOf(
            "有效期", "分钟内有效", "分钟内输入", "请勿泄露", "请勿泄漏", "不要告知", "切勿告知",
            "谨防诈骗", "勿将验证码", "如非本人操作", "非本人操作", "正在登录", "安全中心验证",
            "绑定", "绑卡", "重置密码", "找回密码", "登录验证",
            "valid for", "expires in", "expire in", "do not share", "never share",
            "did not request", "didn't request", "confirm your", "verify your", "log in", "sign in",
            "有効期限", "他人に教えない", "心当たりがない"
        )

        private val REPLY_CONFIRM_REGEX = Regex("""回复\s*[【\[「"'（(]?\s*\d{4,8}\s*[】\]」"'）)]?\s*确认""")

        private val NEGATIVE_PREFIX_KEYWORDS = listOf(
            "尾号", "尾号为", "尾数", "卡号", "账号", "编号", "编号：", "编号:", "工号", "订单号",
            "单号", "运单号", "参考号", "流水号", "回单号", "凭", "取件码", "取货码", "联系", "请联系", "拨打", "请拨打",
            "咨询", "致电", "客服", "满", "消费", "充值", "金额", "余额", "¥", "￥", "$",
            "rmb", "usd", "cny", "order", "order #", "invoice", "tracking", "reference", "tel:", "call ",
            "ext.", "room", "apt", "suite", "zip", "postal",
            "promo code", "coupon code", "discount code", "voucher code", "referral code",
            "promo", "coupon", "voucher", "checkout"
        )

        private val NEGATIVE_SUFFIX_REGEX = Regex(
            """^\s*(?:元|块|万元|万|千|百|年|月|日|号|楼|室|座|层|栋|张|件|人|次|折|%|档|期|天|小时|分钟|秒|(?:gb|mb|kb|tb|usd|rmb|cny)(?![a-z]))""",
            RegexOption.IGNORE_CASE
        )

        private val NEGATIVE_MESSAGE_KEYWORDS = listOf(
            "菜鸟驿站", "驿站", "取件", "取货", "快递", "包裹", "顺丰速运", "极兔速递",
            "流量账单", "话费账单", "销卡交易", "抽奖", "福气值", "红包即将过期",
            "国家反诈中心", "工信部反诈中心", "三不一多", "不会向您索要", "到期提醒", "流量日包", "流量已用完",
            "话费权益", "兑换券", "拒收请回复", "unsubscribe", "shipment", "delivered", "receipt",
            "promo code", "coupon code", "discount code", "at checkout", "% off", "never ask for"
        )

        private val COMMON_ALLCAPS_WORDS = setOf(
            // Alerts / headers / statuses
            "ALERT", "ACTION", "REQUIRED", "URGENT", "NOTICE", "WARNING", "CAUTION", "REMINDER",
            "IMPORTANT", "UPDATE", "UPDATED", "SUMMARY", "REPORT", "DETAILS", "STATUS", "MESSAGE",
            "SUBJECT", "PENDING", "FAILED", "FAILURE", "SUCCESS", "COMPLETE", "APPROVED", "DECLINED",
            "DENIED", "BLOCKED", "LOCKED", "UNLOCK", "ACTIVE", "EXPIRE", "EXPIRES", "EXPIRED",
            "VALID", "INVALID", "UNKNOWN", "DEFAULT", "ERROR",
            // Auth / UI / security prose
            "VERIFY", "VERIFIED", "CONFIRM", "CONFIRMED", "SECURITY", "ACCOUNT", "PASSWORD",
            "PASSCODE", "LOGIN", "SIGNIN", "SIGNUP", "LOGOUT", "EMAIL", "GMAIL", "INBOX",
            "RESET", "CHANGE", "CHANGED", "DELETE", "DELETED", "CANCEL", "REMOVE", "REMOVED",
            "CREATE", "CREATED", "ENABLE", "DISABLE", "IGNORE", "NEVER", "SHARE", "ENTER",
            "BELOW", "ABOVE", "PLEASE", "CLICK", "BUTTON", "SUBMIT", "CONTINUE", "PROCEED",
            "RETURN", "FINISH", "PROTECT", "SECURE", "SAFETY", "BACKUP", "RESTORE", "RECOVER",
            "RECOVERY", "GRANTED", "REVOKED", "REQUEST", "ATTEMPT", "DEVICE", "BROWSER",
            "DESKTOP", "MOBILE", "SESSION", "DETECTED", "UNUSUAL", "ACTIVITY", "ACCESS",
            "TOKEN", "SECRET", "PUBLIC", "PRIVATE", "ADMIN", "SYSTEM", "SERVER", "CLIENT",
            "SUPPORT", "SERVICE", "PRIVACY", "POLICY", "TERMS", "RIGHTS", "RESERVED",
            "NOREPLY", "UNSUB",
            // Promo / commerce
            "ORDER", "TOTAL", "PRICE", "AMOUNT", "BALANCE", "INVOICE", "RECEIPT", "BILLING",
            "PAYMENT", "REFUND", "CREDIT", "DEBIT", "SHIPPED", "ARRIVED", "PACKAGE", "EXPRESS",
            "DELIVERY", "TRACKING", "COUPON", "PROMO", "OFFER", "BONUS", "REWARD", "MEMBER",
            "DISCOUNT", "CHECKOUT", "SHIPPING", "SAVINGS", "SPECIAL", "LIMITED", "FLASH",
            "TODAY", "WINTER", "SUMMER", "SPRING", "AUTUMN", "WELCOME", "HELLO", "THANK", "THANKS",
            // Time / common words / major brands
            "MINUTE", "MINUTES", "HOURS", "SECONDS", "MONDAY", "TUESDAY", "FRIDAY", "SUNDAY",
            "MARCH", "APRIL", "AUGUST", "GOOGLE", "GITHUB", "APPLE", "AMAZON", "OPENAI",
            "STRIPE", "PAYPAL", "NOTION", "VERCEL", "CLAUDE", "SLACK", "DISCORD", "CHROME",
            "SAFARI", "IPHONE", "ANDROID", "WINDOWS", "MACOS", "LINUX", "HTTPS", "LOCAL",
            "CHINA", "JAPAN", "TOKYO", "COMPANY", "PRODUCT", "PROJECT", "CONTACT", "ADDRESS",
            "PROFILE", "SETTINGS", "STANDARD", "PREMIUM", "MONTHLY", "WEEKLY", "DAILY", "ANNUAL",
            "FIRST", "SECOND", "THIRD", "FINAL", "OTHER", "EVERY", "ALWAYS", "BEFORE", "AFTER",
            "UNTIL", "ABOUT", "UNDER", "AGAIN", "STILL", "WHERE", "WHICH", "WHILE", "WOULD",
            "COULD", "SHOULD", "THERE", "THEIR", "THESE", "THOSE", "USING", "GIVEN", "TAKEN",
            "FOUND", "SHOWN", "KNOWN"
        )

        private val PREV_WORD_REGEX = Regex("""([A-Za-z]+)[ \t\-/.,!?]*$""")
        private val NEXT_WORD_REGEX = Regex("""^[ \t\-/.,!?]*([A-Za-z]+)""")
        private val BRAND_MODIFIER_LEFT_REGEX = Regex(
            """(?:^|\s)(?:your|the|our|my|this|new|for|from|to|at|on|in|via|with)\s+$"""
        )
        private val OTP_NOUN_RIGHT_REGEX = Regex(
            """^\s+(?:verification|verify|security|login|sign[\s-]?in|one[\s-]?time|passcode|auth|authentication|confirmation|confirm|access|pin|2fa|otp|totp|code)\b"""
        )

        private val COMMON_HOTLINES = setOf(
            "110", "119", "120", "122", "10086", "10010", "10000", "10001",
            "12306", "12315", "12345", "96110", "95555", "95588", "95533",
            "95599", "95566", "95528", "95568", "95511", "95508", "95501",
            "95558", "95559", "95561", "95577", "95595", "95188", "95338"
        )

        private val LEFT_BRACKETS = setOf('【', '[', '「', '『', '(', '（', '"', '\'', '“', '‘', '<', '《')
        private val RIGHT_BRACKETS = setOf('】', ']', '」', '』', ')', '）', '"', '\'', '”', '’', '>', '》')
    }

    fun generate(input: MessageInput): List<OtpCandidate> {
        val raw = input.combinedText()
        if (raw.isBlank()) return emptyList()

        val masked = maskNoise(raw)
        val lower = masked.lowercase()

        val strongKeywordSpans = findKeywordSpans(lower, STRONG_OTP_KEYWORDS)
        val hasStrongGlobal = strongKeywordSpans.isNotEmpty()
        val hasSupportingCue = SUPPORTING_OTP_CUES.any { lower.contains(it) }
        val hasNegativeMessage = NEGATIVE_MESSAGE_KEYWORDS.any { lower.contains(it) }
        val hasPromoOrDeliveryOnly = hasNegativeMessage && !hasStrongGlobal

        val results = mutableListOf<OtpCandidate>()
        for (match in CANDIDATE_REGEX.findAll(masked)) {
            val gDigits = match.groups[1]?.value
            val splitA = match.groups[2]?.value
            val splitB = match.groups[3]?.value
            val pureDigits = match.groups[4]?.value
            val alphaNum = match.groups[5]?.value

            val isGPrefix = gDigits != null
            val isSplitSix = splitA != null && splitB != null
            var isAllUpperAlpha = false
            val code = when {
                isGPrefix -> gDigits!!
                isSplitSix -> splitA!! + splitB!!
                pureDigits != null -> pureDigits
                alphaNum != null -> {
                    val hasLetter = alphaNum.any { it in 'A'..'Z' || it in 'a'..'z' }
                    val hasDigit = alphaNum.any { it in '0'..'9' }
                    if (!hasLetter) continue
                    if (hasDigit) {
                        // Skip common capacity/unit tokens like 50GB, 100MB, 2026Q1, 10min, 24h
                        if (Regex("""^\d+(?:gb|mb|kb|tb|hz|px|ms|min|hr|hrs|sec|st|nd|rd|th)$""", RegexOption.IGNORE_CASE).matches(alphaNum)) {
                            continue
                        }
                    } else {
                        // Allow strictly ALL-UPPERCASE alphabetic OTP codes (e.g. Exa "UXBELM"),
                        // guarded by stoplist and structural context checks below.
                        if (!alphaNum.all { it in 'A'..'Z' }) continue
                        if (alphaNum in COMMON_ALLCAPS_WORDS) continue
                        isAllUpperAlpha = true
                    }
                    alphaNum
                }
                else -> continue
            }

            val start = match.range.first
            val end = match.range.last + 1
            val leftWindow = lower.substring((start - 28).coerceAtLeast(0), start)
            val rightWindow = lower.substring(end, (end + 28).coerceAtMost(lower.length))
            val immediateLeft = lower.substring((start - 12).coerceAtLeast(0), start)
            val immediateRight = lower.substring(end, (end + 10).coerceAtMost(lower.length))

            val hasStrongLeft = STRONG_OTP_KEYWORDS.any { leftWindow.contains(it) }
            val hasStrongRight = STRONG_OTP_KEYWORDS.any { rightWindow.contains(it) }
            val nearestDist = strongKeywordSpans.minOfOrNull { (kwStart, kwEnd) ->
                minOf(
                    abs(start - kwStart),
                    abs(start - kwEnd),
                    abs(end - kwStart),
                    abs(end - kwEnd)
                )
            } ?: 999

            val prevChar = if (start > 0) raw[start - 1] else ' '
            val nextChar = if (end < raw.length) raw[end] else ' '
            val hasBracket = prevChar in LEFT_BRACKETS && nextChar in RIGHT_BRACKETS

            val trimmedLeft = raw.substring((start - 6).coerceAtLeast(0), start).trimEnd()
            val hasColonBefore = trimmedLeft.endsWith(':') || trimmedLeft.endsWith('：')

            if (isAllUpperAlpha) {
                val lineStart = if (start == 0) 0 else raw.lastIndexOf('\n', start - 1).let { if (it < 0) 0 else it + 1 }
                val lineEnd = raw.indexOf('\n', end).let { if (it < 0) raw.length else it }
                val lineTrimmed = raw.substring(lineStart, lineEnd).trim()
                val unwrappedLine = if (
                    lineTrimmed.length >= 2 &&
                    lineTrimmed.first() in LEFT_BRACKETS &&
                    lineTrimmed.last() in RIGHT_BRACKETS
                ) {
                    lineTrimmed.substring(1, lineTrimmed.length - 1).trim()
                } else {
                    lineTrimmed
                }
                val isStandaloneLine = unwrappedLine == code

                // 1) Require nearby strong OTP keyword (or standalone/colon line inside an OTP message)
                if (!hasStrongLeft && !hasStrongRight && !(hasStrongGlobal && (hasColonBefore || isStandaloneLine))) {
                    continue
                }
                // 2) Reject header/sender labels followed by colon (e.g. "ACMEHQ: ...", "URGENT: ...")
                val trimmedRight = raw.substring(end, (end + 4).coerceAtMost(raw.length)).trimStart()
                if (trimmedRight.startsWith(':') || trimmedRight.startsWith('：')) {
                    continue
                }
                // 3) Reject leading bracketed sender signature (e.g. "[ACMEHQ] Your code expired")
                if (start <= 2 && hasBracket) {
                    continue
                }
                // 4) Reject tokens embedded in ALL-CAPS shouting headers/sentences
                val prevSameLine = raw.substring(lineStart, start).trimEnd()
                val prevWord = if (prevSameLine.endsWith(':') || prevSameLine.endsWith('：')) {
                    null
                } else {
                    PREV_WORD_REGEX.find(prevSameLine)?.groupValues?.get(1)
                }
                val nextSameLine = raw.substring(end, lineEnd).trimStart()
                val nextWord = NEXT_WORD_REGEX.find(nextSameLine)?.groupValues?.get(1)
                val prevIsAllCaps = prevWord != null && prevWord.length >= 2 && prevWord.all { it in 'A'..'Z' }
                val nextIsAllCaps = nextWord != null && nextWord.length >= 2 && nextWord.all { it in 'A'..'Z' }
                val strongEndsImmediatelyBefore = strongKeywordSpans.any { (_, kwEnd) -> (start - kwEnd) in 0..3 }
                val strongStartsImmediatelyAfter = strongKeywordSpans.any { (kwStart, _) -> (kwStart - end) in 0..3 }
                if (prevIsAllCaps && nextIsAllCaps) continue
                if (prevIsAllCaps && prevWord!!.length >= 3 && !strongEndsImmediatelyBefore) continue
                if (nextIsAllCaps && nextWord!!.length >= 3 && !strongStartsImmediatelyAfter) continue
                // 5) Reject brand modifiers in "Your <BRAND> verification code"
                if (BRAND_MODIFIER_LEFT_REGEX.containsMatchIn(leftWindow) &&
                    OTP_NOUN_RIGHT_REGEX.containsMatchIn(rightWindow)
                ) {
                    continue
                }
            }

            val localSlice = raw.substring((start - 14).coerceAtLeast(0), (end + 14).coerceAtMost(raw.length))
            val hasReplyConfirm = REPLY_CONFIRM_REGEX.containsMatchIn(localSlice)

            val hasNegPrefix = NEGATIVE_PREFIX_KEYWORDS.any { kw ->
                val idx = immediateLeft.lastIndexOf(kw)
                idx >= 0 && immediateLeft.substring(idx + kw.length).all { it.isWhitespace() || it in ":：-#【[(" }
            }
            val hasNegSuffix = NEGATIVE_SUFFIX_REGEX.containsMatchIn(immediateRight)

            val isAllDigits = code.all { it.isDigit() }
            val numericVal = if (isAllDigits && code.length == 4) code.toIntOrNull() else null
            val looksLikeYear = numericVal != null && numericVal in 1990..2035
            val looksLikeHotline = isAllDigits && code in COMMON_HOTLINES

            val features = CandidateFeatures(
                length = code.length,
                isAllDigits = isAllDigits,
                isSixDigits = isAllDigits && code.length == 6,
                isFourDigits = isAllDigits && code.length == 4,
                hasMixedAlphaNum = !isAllDigits,
                isSplitSixDigit = isSplitSix,
                hasGPrefix = isGPrefix,
                looksLikeYear = looksLikeYear,
                looksLikeHotline = looksLikeHotline,
                hasStrongKeywordLeft = hasStrongLeft,
                hasStrongKeywordRight = hasStrongRight,
                hasStrongKeywordGlobal = hasStrongGlobal,
                nearestStrongKeywordDist = nearestDist,
                hasSupportingOtpCue = hasSupportingCue,
                hasReplyConfirmCue = hasReplyConfirm,
                hasBracketAround = hasBracket,
                hasColonBefore = hasColonBefore,
                hasNegativePrefix = hasNegPrefix,
                hasNegativeSuffix = hasNegSuffix,
                hasNegativeMessageContext = hasNegativeMessage,
                hasPromoOrDeliveryOnly = hasPromoOrDeliveryOnly,
                isEmailSource = input.isEmailSource,
                isSmsSource = input.isSmsSource,
                relativePosition = if (raw.isNotEmpty()) start.toFloat() / raw.length.toFloat() else 0f
            )

            results.add(
                OtpCandidate(
                    code = code,
                    rawToken = match.value,
                    startIndex = start,
                    endIndex = end,
                    features = features
                )
            )
        }
        return results
    }

    private fun maskNoise(text: String): String {
        val chars = text.toCharArray()
        for (regex in NOISE_PATTERNS) {
            for (m in regex.findAll(text)) {
                for (i in m.range) {
                    if (chars[i] != '\n') chars[i] = ' '
                }
            }
        }
        return String(chars)
    }

    private fun findKeywordSpans(lower: String, keywords: List<String>): List<Pair<Int, Int>> {
        val spans = mutableListOf<Pair<Int, Int>>()
        for (kw in keywords) {
            var idx = lower.indexOf(kw)
            while (idx >= 0) {
                spans.add(idx to (idx + kw.length))
                idx = lower.indexOf(kw, idx + kw.length)
            }
        }
        return spans
    }
}
