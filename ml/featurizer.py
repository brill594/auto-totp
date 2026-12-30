"""Stage 1 featurizer & Stage 2 scorer runtime for AutoTOTP.

Faithfully mirrors:
- app/src/main/java/com/brill/autototp/extractor/OtpModels.kt
- app/src/main/java/com/brill/autototp/extractor/CandidateGenerator.kt
- app/src/main/java/com/brill/autototp/extractor/CandidateScorer.kt
- app/src/main/java/com/brill/autototp/extractor/OtpExtractor.kt

Zero external dependencies (pure Python 3 standard library) so training,
verification, and Kotlin parity checks remain 100% reproducible.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

FEATURE_SCHEMA_VERSION = "v1_24f"

FEATURE_NAMES: Tuple[str, ...] = (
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


@dataclass(frozen=True)
class MessageInput:
    package_name: str
    title: str = ""
    text: str = ""
    big_text: str = ""
    sender: str = ""
    timestamp_ms: int = 0

    def combined_text(self) -> str:
        """Mirror OtpModels.kt MessageInput.combinedText()."""
        parts: List[str] = []

        def add_unique(s: str) -> None:
            if s not in parts:
                parts.append(s)

        if self.title.strip():
            add_unique(self.title.strip())
        if self.big_text.strip():
            add_unique(self.big_text.strip())
        elif self.text.strip():
            add_unique(self.text.strip())

        if (
            self.big_text.strip()
            and self.text.strip()
            and self.text.strip() not in self.big_text
        ):
            add_unique(self.text.strip())

        return "\n".join(parts)

    @property
    def is_email_source(self) -> bool:
        return (
            self.package_name == "com.google.android.gm"
            or "mail" in self.package_name.lower()
        )

    @property
    def is_sms_source(self) -> bool:
        return (
            self.package_name == "com.google.android.apps.messaging"
            or "mms" in self.package_name.lower()
        )


@dataclass(frozen=True)
class CandidateFeatures:
    length: int
    is_all_digits: bool
    is_six_digits: bool
    is_four_digits: bool
    has_mixed_alpha_num: bool
    is_split_six_digit: bool
    has_g_prefix: bool
    looks_like_year: bool
    looks_like_hotline: bool
    has_strong_keyword_left: bool
    has_strong_keyword_right: bool
    has_strong_keyword_global: bool
    nearest_strong_keyword_dist: int
    has_supporting_otp_cue: bool
    has_reply_confirm_cue: bool
    has_bracket_around: bool
    has_colon_before: bool
    has_negative_prefix: bool
    has_negative_suffix: bool
    has_negative_message_context: bool
    has_promo_or_delivery_only: bool
    is_email_source: bool
    is_sms_source: bool
    relative_position: float

    def to_float_list(self) -> List[float]:
        """Exact 24-element float vector matching CandidateFeatures.toFloatArray()."""
        return [
            float(self.length),
            1.0 if self.is_all_digits else 0.0,
            1.0 if self.is_six_digits else 0.0,
            1.0 if self.is_four_digits else 0.0,
            1.0 if self.has_mixed_alpha_num else 0.0,
            1.0 if self.is_split_six_digit else 0.0,
            1.0 if self.has_g_prefix else 0.0,
            1.0 if self.looks_like_year else 0.0,
            1.0 if self.looks_like_hotline else 0.0,
            1.0 if self.has_strong_keyword_left else 0.0,
            1.0 if self.has_strong_keyword_right else 0.0,
            1.0 if self.has_strong_keyword_global else 0.0,
            float(min(self.nearest_strong_keyword_dist, 200)) / 200.0,
            1.0 if self.has_supporting_otp_cue else 0.0,
            1.0 if self.has_reply_confirm_cue else 0.0,
            1.0 if self.has_bracket_around else 0.0,
            1.0 if self.has_colon_before else 0.0,
            1.0 if self.has_negative_prefix else 0.0,
            1.0 if self.has_negative_suffix else 0.0,
            1.0 if self.has_negative_message_context else 0.0,
            1.0 if self.has_promo_or_delivery_only else 0.0,
            1.0 if self.is_email_source else 0.0,
            1.0 if self.is_sms_source else 0.0,
            float(self.relative_position),
        ]


@dataclass(frozen=True)
class OtpCandidate:
    code: str
    raw_token: str
    start_index: int
    end_index: int
    features: CandidateFeatures


@dataclass(frozen=True)
class OtpResult:
    code: str
    confidence: float
    package_name: str
    sender_label: str
    snippet: str


class CandidateGenerator:
    """Faithful Python port of CandidateGenerator.kt.

    Uses re.ASCII on regexes containing \\b, \\d, \\s so word-boundary and digit
    semantics match Java/Kotlin's default Pattern engine (where CJK characters
    are non-word characters).
    """

    NOISE_PATTERNS: Tuple[re.Pattern[str], ...] = (
        re.compile(r"https?://\S+", re.IGNORECASE | re.ASCII),
        re.compile(
            r"\b[a-z0-9](?:[a-z0-9-]{0,30}[a-z0-9])?\."
            r"(?:cn|com|net|org|io|app|co|me|cc|tv|gov|edu|jp|uk|de)"
            r"""(?:/[^\s，。,；;！？!?"'”’】）)]*)?""",
            re.IGNORECASE | re.ASCII,
        ),
        re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", re.ASCII),
        re.compile(r"\b\d{4}[-/.年]\d{1,2}[-/.月]\d{1,2}日?\b", re.ASCII),
        re.compile(r"\d{1,2}月\d{1,2}日", re.ASCII),
        re.compile(r"\d{1,2}时\d{1,2}分(?:\d{1,2}秒)?", re.ASCII),
        re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", re.ASCII),
        re.compile(r"\d{3}\*{3,5}\d{3,4}", re.ASCII),
        re.compile(r"\b\d{1,4}-\d{1,3}-\d{2,5}\b", re.ASCII),
        re.compile(r"(?<![A-Za-z0-9])\d{11,}(?![A-Za-z0-9])", re.ASCII),
    )

    CANDIDATE_REGEX: re.Pattern[str] = re.compile(
        r"(?<![A-Za-z0-9])(?:G-(\d{6})|(\d{3})[ \-](\d{3})|(\d{4,8})|([A-Za-z0-9]{5,8}))(?![A-Za-z0-9])",
        re.ASCII,
    )

    UNIT_TOKEN_REGEX: re.Pattern[str] = re.compile(
        r"^\d+(?:gb|mb|kb|tb|hz|px|ms|min|hr|hrs|sec|st|nd|rd|th)$",
        re.IGNORECASE | re.ASCII,
    )

    STRONG_OTP_KEYWORDS: Tuple[str, ...] = (
        # Chinese
        "验证码", "校验码", "动态码", "动态密码", "验证密码", "确认码", "安全码", "登录码",
        "随机码", "认证码", "一次性密码", "一次性代码", "短信码", "激活码", "身份验证",
        # English
        "verification code", "verify code", "security code", "login code",
        "sign-in code", "signin code", "sign in code", "one-time password",
        "one-time code", "one time code", "one time password", "passcode",
        "auth code", "authentication code", "confirmation code", "confirm code",
        "access code", "pin code", "2fa code", "otp", "totp",
        "your code is", "use code", "enter code", "code is", "code:",
        "enter this code", "enter the code", "use this code", "use the code",
        "following code", "temporary code", "single-use code",
        "code to sign in", "code to log in", "code to verify",
        # Japanese
        "認証コード", "確認コード", "セキュリティコード", "ワンタイムパスワード", "認証番号",
    )

    SUPPORTING_OTP_CUES: Tuple[str, ...] = (
        "有效期", "分钟内有效", "分钟内输入", "请勿泄露", "请勿泄漏", "不要告知", "切勿告知",
        "谨防诈骗", "勿将验证码", "如非本人操作", "非本人操作", "正在登录", "安全中心验证",
        "绑定", "绑卡", "重置密码", "找回密码", "登录验证",
        "valid for", "expires in", "expire in", "do not share", "never share",
        "did not request", "didn't request", "confirm your", "verify your", "log in", "sign in",
        "有効期限", "他人に教えない", "心当たりがない",
    )

    REPLY_CONFIRM_REGEX: re.Pattern[str] = re.compile(
        r"""回复\s*[【\[「"'（(]?\s*\d{4,8}\s*[】\]」"'）)]?\s*确认""",
        re.ASCII,
    )

    NEGATIVE_PREFIX_KEYWORDS: Tuple[str, ...] = (
        "尾号", "尾号为", "尾数", "卡号", "账号", "编号", "编号：", "编号:", "工号", "订单号",
        "单号", "运单号", "参考号", "流水号", "回单号", "凭", "取件码", "取货码", "联系", "请联系", "拨打", "请拨打",
        "咨询", "致电", "客服", "满", "消费", "充值", "金额", "余额", "¥", "￥", "$",
        "rmb", "usd", "cny", "order", "order #", "invoice", "tracking", "reference", "tel:", "call ",
        "ext.", "room", "apt", "suite", "zip", "postal",
        "promo code", "coupon code", "discount code", "voucher code", "referral code",
        "promo", "coupon", "voucher", "checkout",
    )

    NEGATIVE_PREFIX_SEP_CHARS = frozenset(":：-#【[(")

    NEGATIVE_SUFFIX_REGEX: re.Pattern[str] = re.compile(
        r"^\s*(?:元|块|万元|万|千|百|年|月|日|号|楼|室|座|层|栋|张|件|人|次|折|%|档|期|天|小时|分钟|秒|(?:gb|mb|kb|tb|usd|rmb|cny)(?![a-z]))",
        re.IGNORECASE | re.ASCII,
    )

    NEGATIVE_MESSAGE_KEYWORDS: Tuple[str, ...] = (
        "菜鸟驿站", "驿站", "取件", "取货", "快递", "包裹", "顺丰速运", "极兔速递",
        "流量账单", "话费账单", "销卡交易", "抽奖", "福气值", "红包即将过期",
        "国家反诈中心", "工信部反诈中心", "三不一多", "不会向您索要", "到期提醒", "流量日包", "流量已用完",
        "话费权益", "兑换券", "拒收请回复", "unsubscribe", "shipment", "delivered", "receipt",
        "promo code", "coupon code", "discount code", "at checkout", "% off", "never ask for",
    )

    COMMON_ALLCAPS_WORDS = frozenset({
        # Alerts / headers / statuses
        "ALERT", "ACTION", "REQUIRED", "URGENT", "NOTICE", "WARNING", "CAUTION", "REMINDER",
        "IMPORTANT", "UPDATE", "UPDATED", "SUMMARY", "REPORT", "DETAILS", "STATUS", "MESSAGE",
        "SUBJECT", "PENDING", "FAILED", "FAILURE", "SUCCESS", "COMPLETE", "APPROVED", "DECLINED",
        "DENIED", "BLOCKED", "LOCKED", "UNLOCK", "ACTIVE", "EXPIRE", "EXPIRES", "EXPIRED",
        "VALID", "INVALID", "UNKNOWN", "DEFAULT", "ERROR",
        # Auth / UI / security prose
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
        # Promo / commerce
        "ORDER", "TOTAL", "PRICE", "AMOUNT", "BALANCE", "INVOICE", "RECEIPT", "BILLING",
        "PAYMENT", "REFUND", "CREDIT", "DEBIT", "SHIPPED", "ARRIVED", "PACKAGE", "EXPRESS",
        "DELIVERY", "TRACKING", "COUPON", "PROMO", "OFFER", "BONUS", "REWARD", "MEMBER",
        "DISCOUNT", "CHECKOUT", "SHIPPING", "SAVINGS", "SPECIAL", "LIMITED", "FLASH",
        "TODAY", "WINTER", "SUMMER", "SPRING", "AUTUMN", "WELCOME", "HELLO", "THANK", "THANKS",
        # Time / common words / major brands
        "MINUTE", "MINUTES", "HOURS", "SECONDS", "MONDAY", "TUESDAY", "FRIDAY", "SUNDAY",
        "MARCH", "APRIL", "AUGUST", "GOOGLE", "GITHUB", "APPLE", "AMAZON", "OPENAI",
        "STRIPE", "PAYPAL", "NOTION", "VERCEL", "CLAUDE", "SLACK", "DISCORD", "CHROME",
        "SAFARI", "IPHONE", "ANDROID", "WINDOWS", "MACOS", "LINUX", "HTTPS", "LOCAL",
        "CHINA", "JAPAN", "TOKYO", "COMPANY", "PRODUCT", "PROJECT", "CONTACT", "ADDRESS",
        "PROFILE", "SETTINGS", "STANDARD", "PREMIUM", "MONTHLY", "WEEKLY", "DAILY", "ANNUAL",
        "FIRST", "SECOND", "THIRD", "FINAL", "OTHER", "EVERY", "ALWAYS", "BEFORE", "AFTER",
        "UNTIL", "ABOUT", "UNDER", "AGAIN", "STILL", "WHERE", "WHICH", "WHILE", "WOULD",
        "COULD", "SHOULD", "THERE", "THEIR", "THESE", "THOSE", "USING", "GIVEN", "TAKEN",
        "FOUND", "SHOWN", "KNOWN",
    })

    PREV_WORD_REGEX: re.Pattern[str] = re.compile(r"([A-Za-z]+)[ \t\-/.,!?]*$", re.ASCII)
    NEXT_WORD_REGEX: re.Pattern[str] = re.compile(r"^[ \t\-/.,!?]*([A-Za-z]+)", re.ASCII)
    BRAND_MODIFIER_LEFT_REGEX: re.Pattern[str] = re.compile(
        r"(?:^|\s)(?:your|the|our|my|this|new|for|from|to|at|on|in|via|with)\s+$",
        re.ASCII,
    )
    OTP_NOUN_RIGHT_REGEX: re.Pattern[str] = re.compile(
        r"^\s+(?:verification|verify|security|login|sign[\s-]?in|one[\s-]?time|passcode|auth|authentication|confirmation|confirm|access|pin|2fa|otp|totp|code)\b",
        re.ASCII,
    )

    COMMON_HOTLINES = frozenset({
        "110", "119", "120", "122", "10086", "10010", "10000", "10001",
        "12306", "12315", "12345", "96110", "95555", "95588", "95533",
        "95599", "95566", "95528", "95568", "95511", "95508", "95501",
        "95558", "95559", "95561", "95577", "95595", "95188", "95338",
    })

    LEFT_BRACKETS = frozenset({"【", "[", "「", "『", "(", "（", '"', "'", "“", "‘", "<", "《"})
    RIGHT_BRACKETS = frozenset({"】", "]", "」", "』", ")", "）", '"', "'", "”", "’", ">", "》"})

    def mask_noise(self, text: str) -> str:
        chars = list(text)
        for regex in self.NOISE_PATTERNS:
            for match in regex.finditer(text):
                for idx in range(match.start(), match.end()):
                    if chars[idx] != "\n":
                        chars[idx] = " "
        return "".join(chars)

    @staticmethod
    def _find_keyword_spans(lower: str, keywords: Sequence[str]) -> List[Tuple[int, int]]:
        spans: List[Tuple[int, int]] = []
        for kw in keywords:
            kw_len = len(kw)
            idx = lower.find(kw)
            while idx >= 0:
                spans.append((idx, idx + kw_len))
                idx = lower.find(kw, idx + kw_len)
        return spans

    def generate(self, message: MessageInput) -> List[OtpCandidate]:
        raw = message.combined_text()
        if not raw.strip():
            return []

        masked = self.mask_noise(raw)
        lower = masked.lower()

        strong_keyword_spans = self._find_keyword_spans(lower, self.STRONG_OTP_KEYWORDS)
        has_strong_global = len(strong_keyword_spans) > 0
        has_supporting_cue = any(cue in lower for cue in self.SUPPORTING_OTP_CUES)
        has_negative_message = any(kw in lower for kw in self.NEGATIVE_MESSAGE_KEYWORDS)
        has_promo_or_delivery_only = has_negative_message and not has_strong_global

        results: List[OtpCandidate] = []
        raw_len = len(raw)

        for match in self.CANDIDATE_REGEX.finditer(masked):
            g_digits = match.group(1)
            split_a = match.group(2)
            split_b = match.group(3)
            pure_digits = match.group(4)
            alpha_num = match.group(5)

            is_g_prefix = g_digits is not None
            is_split_six = split_a is not None and split_b is not None
            is_all_upper_alpha = False

            if is_g_prefix:
                code = g_digits
            elif is_split_six:
                code = split_a + split_b
            elif pure_digits is not None:
                code = pure_digits
            elif alpha_num is not None:
                has_letter = any(("A" <= ch <= "Z") or ("a" <= ch <= "z") for ch in alpha_num)
                has_digit = any("0" <= ch <= "9" for ch in alpha_num)
                if not has_letter:
                    continue
                if has_digit:
                    if self.UNIT_TOKEN_REGEX.match(alpha_num):
                        continue
                else:
                    if not all("A" <= ch <= "Z" for ch in alpha_num):
                        continue
                    if alpha_num in self.COMMON_ALLCAPS_WORDS:
                        continue
                    is_all_upper_alpha = True
                code = alpha_num
            else:
                continue

            start = match.start()
            end = match.end()
            left_window = lower[max(0, start - 28):start]
            right_window = lower[end:min(len(lower), end + 28)]
            immediate_left = lower[max(0, start - 12):start]
            immediate_right = lower[end:min(len(lower), end + 10)]

            has_strong_left = any(kw in left_window for kw in self.STRONG_OTP_KEYWORDS)
            has_strong_right = any(kw in right_window for kw in self.STRONG_OTP_KEYWORDS)
            if strong_keyword_spans:
                nearest_dist = min(
                    min(
                        abs(start - kw_start),
                        abs(start - kw_end),
                        abs(end - kw_start),
                        abs(end - kw_end),
                    )
                    for kw_start, kw_end in strong_keyword_spans
                )
            else:
                nearest_dist = 999

            prev_char = raw[start - 1] if start > 0 else " "
            next_char = raw[end] if end < raw_len else " "
            has_bracket = prev_char in self.LEFT_BRACKETS and next_char in self.RIGHT_BRACKETS

            trimmed_left = raw[max(0, start - 6):start].rstrip()
            has_colon_before = trimmed_left.endswith(":") or trimmed_left.endswith("：")

            if is_all_upper_alpha:
                if start == 0:
                    line_start = 0
                else:
                    nl_prev = raw.rfind("\n", 0, start)
                    line_start = 0 if nl_prev < 0 else nl_prev + 1
                nl_next = raw.find("\n", end)
                line_end = raw_len if nl_next < 0 else nl_next
                line_trimmed = raw[line_start:line_end].strip()
                if (
                    len(line_trimmed) >= 2
                    and line_trimmed[0] in self.LEFT_BRACKETS
                    and line_trimmed[-1] in self.RIGHT_BRACKETS
                ):
                    unwrapped_line = line_trimmed[1:-1].strip()
                else:
                    unwrapped_line = line_trimmed
                is_standalone_line = unwrapped_line == code

                if not has_strong_left and not has_strong_right and not (
                    has_strong_global and (has_colon_before or is_standalone_line)
                ):
                    continue

                trimmed_right = raw[end:min(raw_len, end + 4)].lstrip()
                if trimmed_right.startswith(":") or trimmed_right.startswith("："):
                    continue

                if start <= 2 and has_bracket:
                    continue

                prev_same_line = raw[line_start:start].rstrip()
                if prev_same_line.endswith(":") or prev_same_line.endswith("："):
                    prev_word = None
                else:
                    pm = self.PREV_WORD_REGEX.search(prev_same_line)
                    prev_word = pm.group(1) if pm else None

                next_same_line = raw[end:line_end].lstrip()
                nm = self.NEXT_WORD_REGEX.search(next_same_line)
                next_word = nm.group(1) if nm else None

                prev_is_all_caps = (
                    prev_word is not None
                    and len(prev_word) >= 2
                    and all("A" <= ch <= "Z" for ch in prev_word)
                )
                next_is_all_caps = (
                    next_word is not None
                    and len(next_word) >= 2
                    and all("A" <= ch <= "Z" for ch in next_word)
                )
                strong_ends_immediately_before = any(
                    0 <= (start - kw_end) <= 3 for _, kw_end in strong_keyword_spans
                )
                strong_starts_immediately_after = any(
                    0 <= (kw_start - end) <= 3 for kw_start, _ in strong_keyword_spans
                )
                if prev_is_all_caps and next_is_all_caps:
                    continue
                if prev_is_all_caps and len(prev_word) >= 3 and not strong_ends_immediately_before:  # type: ignore[arg-type]
                    continue
                if next_is_all_caps and len(next_word) >= 3 and not strong_starts_immediately_after:  # type: ignore[arg-type]
                    continue

                if (
                    self.BRAND_MODIFIER_LEFT_REGEX.search(left_window) is not None
                    and self.OTP_NOUN_RIGHT_REGEX.search(right_window) is not None
                ):
                    continue

            local_slice = raw[max(0, start - 14):min(raw_len, end + 14)]
            has_reply_confirm = self.REPLY_CONFIRM_REGEX.search(local_slice) is not None

            has_neg_prefix = False
            for kw in self.NEGATIVE_PREFIX_KEYWORDS:
                idx = immediate_left.rfind(kw)
                if idx >= 0:
                    tail = immediate_left[idx + len(kw):]
                    if all(ch.isspace() or ch in self.NEGATIVE_PREFIX_SEP_CHARS for ch in tail):
                        has_neg_prefix = True
                        break

            has_neg_suffix = self.NEGATIVE_SUFFIX_REGEX.search(immediate_right) is not None

            is_all_digits = all("0" <= ch <= "9" for ch in code)
            numeric_val = int(code) if (is_all_digits and len(code) == 4) else None
            looks_like_year = numeric_val is not None and (1990 <= numeric_val <= 2035)
            looks_like_hotline = is_all_digits and (code in self.COMMON_HOTLINES)

            features = CandidateFeatures(
                length=len(code),
                is_all_digits=is_all_digits,
                is_six_digits=is_all_digits and len(code) == 6,
                is_four_digits=is_all_digits and len(code) == 4,
                has_mixed_alpha_num=not is_all_digits,
                is_split_six_digit=is_split_six,
                has_g_prefix=is_g_prefix,
                looks_like_year=looks_like_year,
                looks_like_hotline=looks_like_hotline,
                has_strong_keyword_left=has_strong_left,
                has_strong_keyword_right=has_strong_right,
                has_strong_keyword_global=has_strong_global,
                nearest_strong_keyword_dist=nearest_dist,
                has_supporting_otp_cue=has_supporting_cue,
                has_reply_confirm_cue=has_reply_confirm,
                has_bracket_around=has_bracket,
                has_colon_before=has_colon_before,
                has_negative_prefix=has_neg_prefix,
                has_negative_suffix=has_neg_suffix,
                has_negative_message_context=has_negative_message,
                has_promo_or_delivery_only=has_promo_or_delivery_only,
                is_email_source=message.is_email_source,
                is_sms_source=message.is_sms_source,
                relative_position=(float(start) / float(raw_len)) if raw_len > 0 else 0.0,
            )

            results.append(
                OtpCandidate(
                    code=code,
                    raw_token=match.group(0),
                    start_index=start,
                    end_index=end,
                    features=features,
                )
            )

        return results


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


class HeuristicCandidateScorer:
    """Faithful Python port of HeuristicCandidateScorer from CandidateScorer.kt."""

    def __init__(self, threshold: float = 0.62) -> None:
        self.threshold = threshold

    def score(self, message: MessageInput, candidate: OtpCandidate) -> float:
        f = candidate.features
        if f.looks_like_hotline:
            return 0.01
        if f.has_negative_prefix:
            return 0.02
        if f.has_negative_suffix:
            return 0.02
        if f.has_promo_or_delivery_only and not f.has_reply_confirm_cue:
            return 0.02

        has_close_alpha_otp_context = (
            f.has_strong_keyword_left
            or f.has_strong_keyword_right
            or (
                f.has_strong_keyword_global
                and f.nearest_strong_keyword_dist <= 28
                and (f.has_colon_before or f.has_supporting_otp_cue)
            )
        )
        if f.has_mixed_alpha_num and not has_close_alpha_otp_context:
            return 0.05
        if f.has_negative_message_context and f.has_mixed_alpha_num and not f.has_supporting_otp_cue:
            return 0.03

        if f.looks_like_year and not f.has_strong_keyword_left and not f.has_strong_keyword_right:
            return 0.03

        logit = -2.2
        if f.has_strong_keyword_left:
            logit += 2.9
        if f.has_strong_keyword_right:
            logit += 2.1
        if f.has_strong_keyword_global:
            if f.nearest_strong_keyword_dist <= 6:
                logit += 1.8
            elif f.nearest_strong_keyword_dist <= 18:
                logit += 1.2
            elif f.nearest_strong_keyword_dist <= 45:
                logit += 0.6
            else:
                logit += 0.1

        if f.has_supporting_otp_cue:
            logit += 1.0
        if f.has_reply_confirm_cue:
            logit += 3.2

        if f.has_g_prefix:
            logit += 3.5
        if f.is_six_digits:
            logit += 1.2
        elif f.is_four_digits:
            logit += 0.6
        elif f.is_all_digits and 5 <= f.length <= 8:
            logit += 0.5

        if f.is_split_six_digit:
            logit += 1.0 if (f.has_strong_keyword_global or f.has_supporting_otp_cue) else -1.5

        if f.has_mixed_alpha_num:
            logit += 0.4 if f.length == 6 else -0.4

        if f.has_colon_before:
            logit += 0.7
        if f.has_bracket_around and (f.has_strong_keyword_global or f.has_reply_confirm_cue):
            logit += 0.8

        if f.looks_like_year:
            logit -= 1.2
        if f.has_negative_message_context and not f.has_strong_keyword_left and not f.has_reply_confirm_cue:
            logit -= 2.0

        logit += (1.0 - f.relative_position) * 0.25
        return sigmoid(logit)


def score_exported_model(model: Dict[str, object], features: Sequence[float]) -> float:
    """Pure-Python inference runtime matching the planned pure-Kotlin MlCandidateScorer.

    Supports exported JSON formats:
    - "gbdt": flat array-encoded CART trees + base_score + learning_rate
    - "logistic_regression": standardization (mean/std) + weights + bias
    - "mlp": standardization (mean/std) + W1/b1 (ReLU) + W2/b2 (Sigmoid)
    """
    model_type = model["model_type"]

    if model_type == "gbdt":
        score = float(model["base_score"])
        lr = float(model["learning_rate"])
        for tree in model["trees"]:  # type: ignore[index]
            # Flat node representation:
            # feat[i] == -1 => leaf with value val[i]
            # else if features[feat[i]] <= thresh[i] => left[i], else right[i]
            feat = tree["feature"]
            thresh = tree["threshold"]
            left = tree["left"]
            right = tree["right"]
            val = tree["value"]
            node = 0
            while feat[node] >= 0:
                if features[feat[node]] <= thresh[node]:
                    node = left[node]
                else:
                    node = right[node]
            score += lr * val[node]
        return sigmoid(score)

    if model_type == "logistic_regression":
        means = model["mean"]  # type: ignore[index]
        stds = model["std"]  # type: ignore[index]
        weights = model["weights"]  # type: ignore[index]
        logit = float(model["bias"])
        for x, m, s, w in zip(features, means, stds, weights):
            logit += ((x - m) / s) * w
        return sigmoid(logit)

    if model_type == "mlp":
        means = model["mean"]  # type: ignore[index]
        stds = model["std"]  # type: ignore[index]
        w1 = model["w1"]  # type: ignore[index]  # shape [hidden][in_dim]
        b1 = model["b1"]  # type: ignore[index]  # shape [hidden]
        w2 = model["w2"]  # type: ignore[index]  # shape [hidden]
        b2 = float(model["b2"])
        xn = [(x - m) / s for x, m, s in zip(features, means, stds)]
        logit = b2
        for row, bias, out_w in zip(w1, b1, w2):
            h = bias
            for xv, wv in zip(xn, row):
                h += xv * wv
            if h > 0.0:
                logit += h * out_w
        return sigmoid(logit)

    raise ValueError(f"Unsupported model_type: {model_type}")


_SENDER_PREFIX_RE = re.compile(r"^[【\[]([^】\]]{2,16})[】\]]")
_SENDER_SUFFIX_RE = re.compile(r"[【\[]([^】\]]{2,16})[】\]]$")


def resolve_sender(message: MessageInput, combined: str) -> str:
    stripped = combined.strip()
    m = _SENDER_PREFIX_RE.search(stripped) or _SENDER_SUFFIX_RE.search(stripped)
    if m:
        return m.group(1).strip()
    if message.sender.strip():
        return message.sender.strip()[:20]
    if message.title.strip():
        return message.title.strip()[:20]
    if message.is_email_source:
        return "Gmail"
    if message.is_sms_source:
        return "短信"
    return message.package_name.rsplit(".", 1)[-1]


def extract_otp(
    message: MessageInput,
    scorer_fn: Callable[[MessageInput, OtpCandidate], float],
    threshold: float,
    generator: Optional[CandidateGenerator] = None,
) -> Optional[OtpResult]:
    """Mirror OtpExtractor.extract()."""
    gen = generator or CandidateGenerator()
    candidates = gen.generate(message)
    if not candidates:
        return None

    best_cand: Optional[OtpCandidate] = None
    best_score = -1.0
    for cand in candidates:
        s = scorer_fn(message, cand)
        if s > best_score:
            best_score = s
            best_cand = cand

    if best_cand is None or best_score < threshold:
        return None

    combined = message.combined_text()
    return OtpResult(
        code=best_cand.code,
        confidence=best_score,
        package_name=message.package_name,
        sender_label=resolve_sender(message, combined),
        snippet=combined.replace("\n", " ")[:80],
    )
