"""Stratified, template-family-grouped synthetic dataset generator for AutoTOTP.

Generates >= 7,200 realistic multilingual (ZH / EN / JA / mixed) SMS & Gmail
messages covering positives and real-world hard negatives with:
- ZERO personal data (100% synthetic brands, domains, IDs, and numbers)
- Strict train / val / test split by `template_family` (ZERO template leakage)
- Every positive and hard-negative category represented in all three splits
"""

from __future__ import annotations

import json
import random
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from featurizer import MessageInput

SMS_PKG = "com.google.android.apps.messaging"
GMAIL_PKG = "com.google.android.gm"
ALT_SMS_PKGS = (SMS_PKG, "com.android.mms", "com.oplus.mms")
ALT_EMAIL_PKGS = (GMAIL_PKG, "com.microsoft.office.outlook", "com.netease.mail")


@dataclass(frozen=True)
class DatasetRecord:
    record_id: str
    split: str  # "train" | "val" | "test"
    category: str
    template_family: str
    language: str  # "zh" | "en" | "ja" | "mixed"
    source: str  # "sms" | "email"
    is_positive: bool
    expected_code: Optional[str]
    message: MessageInput


# ---------------------------------------------------------------------------
# Synthetic vocabulary pools (zero personal data)
# ---------------------------------------------------------------------------

ZH_BANKS = (
    "示例银行", "星辰银行", "云海银行", "青松银行", "明远银行", "华盛银行",
    "东湖农商行", "汇通银联", "清风支付", "恒信信用卡", "安泰证券", "启明理财",
)
ZH_APPS = (
    "示例搜索", "示例地图", "示例出行", "云帆科技", "星云网盘", "清风社交",
    "极光视频", "蓝鲸音乐", "晨光商城", "微光办公", "天枢智联", "飞鸿邮箱",
    "轻舟支付", "示例速运", "运营商", "云端生活", "海鸥票务", "智汇门户",
)
ZH_CARRIERS = ("运营商", "示例移动", "示例联通", "示例电信", "云翼通信")
ZH_COURIERS = ("菜鸟驿站", "云帆快递", "极速驿站", "丰邻快递柜", "示例速运", "星辰包裹站")
ZH_STATIONS = ("北二楼菜鸟驿站", "兴隆段266号驿站", "东门快递驿站", "阳光花园菜鸟驿站", "科创园快递站")
ZH_HOTLINES = (
    "95555", "95588", "95533", "95599", "95566", "95528", "95511",
    "10086", "10010", "10000", "110", "96110", "12306", "12345",
)

EN_SERVICES = (
    "GitHub", "OpenAI", "Cloudflare", "Notion", "Stripe", "Linear", "Vercel",
    "Figma", "Discord", "Slack", "Dropbox", "Atlassian", "Supabase", "DigitalOcean",
    "ExampleCloud", "AcmeCorp", "NorthstarID", "BluejayAuth", "KestrelMail",
)
EN_RETAILERS = (
    "ExampleShop", "AcmeStore", "NorthstarMarket", "PacificDirect", "CloudBooks",
    "MetroExpress", "SummitGear", "HarborFoods",
)

JA_SERVICES = (
    "サンプルアカウント", "ニンテンドー系サービス", "クラウドワークス風ID", "青空モール",
    "星野クラウド", "桜ペイ", "富士トラベル", "海風ゲームズ", "未来銀行", "光通信ID",
)

SHORT_DOMAINS = (
    "cmbt.cn", "dx.10086.cn", "mbs.example.cn", "a.example.com", "t.example.cn",
    "u.demo.io", "go.example.app", "s.demo.net", "lnk.example.co", "r.demo.jp",
)

ALNUM_CHARS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
ALPHA_UPPER_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _rand_upper_alpha(rng: random.Random, length: int = 6, avoid: Sequence[str] = ()) -> str:
    avoid_set = set(avoid)
    for _ in range(50):
        code = "".join(rng.choice(ALPHA_UPPER_CHARS) for _ in range(length))
        if code not in avoid_set:
            return code
    return "UXBELM"[:length]


def _rand_digits(rng: random.Random, length: int, avoid: Sequence[str] = ()) -> str:
    avoid_set = set(avoid)
    for _ in range(50):
        code = "".join(rng.choice("0123456789") for _ in range(length))
        if code not in avoid_set and code not in ZH_HOTLINES:
            return code
    return "839201"[:length]


def _rand_alnum(rng: random.Random, length: int, avoid: Sequence[str] = ()) -> str:
    avoid_set = set(avoid)
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    digits = "23456789"
    for _ in range(50):
        chars = [rng.choice(letters), rng.choice(digits)]
        chars.extend(rng.choice(ALNUM_CHARS) for _ in range(length - 2))
        rng.shuffle(chars)
        code = "".join(chars)
        if code not in avoid_set:
            return code
    return "A7K9P2"[:length]


def _rand_short_path(rng: random.Random) -> str:
    alphabet = string.ascii_letters + string.digits
    seg1 = rng.choice(["a", "v", "A", "t", "s", "p", "c"])
    seg2 = "".join(rng.choice(alphabet) for _ in range(rng.randint(5, 8)))
    if rng.random() < 0.35:
        seg3 = "".join(rng.choice(alphabet) for _ in range(rng.randint(3, 5)))
        return f"{seg1}/{seg2}?{seg3}"
    return f"{seg1}/{seg2}"


def _rand_url(rng: random.Random, with_scheme: bool = True) -> str:
    dom = rng.choice(SHORT_DOMAINS)
    path = _rand_short_path(rng)
    return f"https://{dom}/{path}" if with_scheme else f"{dom}/{path}"


def _rand_date_iso(rng: random.Random) -> str:
    y = rng.randint(2024, 2027)
    m = rng.randint(1, 12)
    d = rng.randint(1, 28)
    hh = rng.randint(0, 23)
    mm = rng.randint(0, 59)
    return f"{y}-{m:02d}-{d:02d} {hh:02d}:{mm:02d}"


def _rand_date_zh(rng: random.Random) -> str:
    y = rng.randint(2024, 2027)
    m = rng.randint(1, 12)
    d = rng.randint(1, 28)
    hh = rng.randint(0, 23)
    mm = rng.randint(0, 59)
    ss = rng.randint(0, 59)
    return f"{y}年{m:02d}月{d:02d}日{hh:02d}时{mm:02d}分{ss:02d}秒"


def _rand_masked_phone(rng: random.Random) -> str:
    prefix = rng.choice(["138", "139", "158", "186", "177", "199", "136", "150"])
    tail = "".join(rng.choice("0123456789") for _ in range(4))
    return f"{prefix}****{tail}"


def _rand_pickup_code(rng: random.Random) -> str:
    a = rng.randint(1, 220)
    b = rng.randint(1, 9)
    c = rng.randint(1000, 9999)
    return f"{a}-{b}-{c}"


def _rand_zip(rng: random.Random, avoid: str = "") -> str:
    return _rand_digits(rng, 5, avoid=(avoid,))


def _rand_year(rng: random.Random) -> str:
    return str(rng.randint(2023, 2028))


def _rand_amount(rng: random.Random, avoid: str = "") -> str:
    val = rng.choice(["1000", "2000", "5000", "1280", "3500", "8800", "1500", "2999", "6000"])
    return val if val != avoid else "1999"


def _pick_sms_pkg(rng: random.Random) -> str:
    return SMS_PKG if rng.random() < 0.8 else rng.choice(ALT_SMS_PKGS)


def _pick_email_pkg(rng: random.Random) -> str:
    return GMAIL_PKG if rng.random() < 0.85 else rng.choice(ALT_EMAIL_PKGS)


TemplateFn = Callable[[random.Random], Tuple[MessageInput, Optional[str]]]


# ===========================================================================
# POSITIVE TEMPLATE FAMILIES (9 categories, 10+ distinct families each)
# ===========================================================================

def _pos_zh_sms_bank_families() -> List[Tuple[str, TemplateFn]]:
    def f01(r: random.Random):
        c = _rand_digits(r, 6)
        b, h = r.choice(ZH_BANKS), r.choice(ZH_HOTLINES[:7])
        t = f"【{b}】验证码{c}，您正在登录手机银行，如非本人操作，请联系{h}。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), c

    def f02(r: random.Random):
        c = _rand_digits(r, 6)
        tail = _rand_digits(r, 4, avoid=(c,))
        b, h = r.choice(ZH_BANKS), r.choice(ZH_HOTLINES[:7])
        t = f"【{b}】您尾号{tail}的银行卡正在进行快捷支付验证，动态码：{c}，5分钟内有效。客服{h}。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), c

    def f03(r: random.Random):
        c = _rand_digits(r, 6)
        b = r.choice(ZH_BANKS)
        amt = _rand_amount(r, avoid=c)
        t = f"【{b}】动态密码{c}，用于单笔满{amt}元转账身份验证，切勿告知他人。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), c

    def f04(r: random.Random):
        c = str(r.randint(1995, 2034)) if r.random() < 0.15 else _rand_digits(r, 4)
        b = r.choice(ZH_BANKS)
        t = f"【{b}】验证码：{c}，用于绑定快捷支付，有效期3分钟，请勿泄露。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), c

    def f05(r: random.Random):
        c = _rand_digits(r, 6)
        b, h = r.choice(ZH_BANKS), r.choice(ZH_HOTLINES[:7])
        t = f"【{b}】尊敬的客户，您正在办理密码重置，校验码 {c}，10分钟内输入有效，详询{h}。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), c

    def f06(r: random.Random):
        c = _rand_digits(r, 6)
        tail = _rand_digits(r, 4, avoid=(c,))
        b = r.choice(ZH_BANKS)
        dt = _rand_date_iso(r)
        t = f"您尾号为{tail}的账户于{dt}申请登录验证，安全码【{c}】，勿将验证码提供给陌生人。【{b}】"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), c

    def f07(r: random.Random):
        c = _rand_digits(r, 6)
        b = r.choice(ZH_BANKS)
        ph = _rand_masked_phone(r)
        t = f"【{b}】手机号{ph}正在开通刷脸支付，一次性密码为{c}，有效期5分钟。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), c

    def f08(r: random.Random):
        c = _rand_digits(r, 6)
        b = r.choice(ZH_BANKS)
        t = f"【{b}】{c}（登录验证码），您正在登录云端金融APP，请勿告知他人谨防诈骗。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), c

    def f09(r: random.Random):
        c = _rand_digits(r, 6)
        b, h = r.choice(ZH_BANKS), r.choice(ZH_HOTLINES[:7])
        t = f"【{b}】确认码:{c}，您正在修改预留手机号，如非本人操作请立即致电{h}。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), c

    def f10(r: random.Random):
        c = _rand_digits(r, 6)
        b = r.choice(ZH_BANKS)
        tail = _rand_digits(r, 4, avoid=(c,))
        t = f"【{b}】信用卡尾号{tail}绑卡验证码 {c}，有效期10分钟，不要告知任何人。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), c

    def f11(r: random.Random):
        c = _rand_digits(r, 6)
        b = r.choice(ZH_BANKS)
        t = f"【{b}】短信码：{c}，用于大额转账安全中心验证，非本人操作请忽略。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), c

    def f12(r: random.Random):
        c = _rand_digits(r, 6)
        b, h = r.choice(ZH_BANKS), r.choice(ZH_HOTLINES[:7])
        t = f"【{b}】您的交易验证码为「{c}」，5分钟内有效。遇到疑问请拨打{h}。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), c

    def f13(r: random.Random):
        # Distractor reference ID BEFORE the real OTP
        c = _rand_digits(r, 6)
        ref = _rand_digits(r, 6, avoid=(c,))
        b = r.choice(ZH_BANKS)
        t = f"【{b}】流水{ref}快捷支付验证，您的动态密码：{c}，有效期5分钟，请勿泄露。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), c

    def f14(r: random.Random):
        # Code-first Chinese SMS OTP (including occasional year-like 4-digit OTP)
        c = str(r.randint(1998, 2032)) if r.random() < 0.25 else _rand_digits(r, 6)
        b = r.choice(ZH_BANKS)
        t = f"【{b}】{c}为您的网银登录验证码，5分钟内输入有效，切勿告知他人。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), c

    return [
        (f"pos_zh_sms_bank_f{i:02d}", fn)
        for i, fn in enumerate([f01, f02, f03, f04, f05, f06, f07, f08, f09, f10, f11, f12, f13, f14], 1)
    ]


def _pos_zh_sms_app_families() -> List[Tuple[str, TemplateFn]]:
    def f01(r: random.Random):
        c = _rand_digits(r, 6)
        app = r.choice(ZH_APPS)
        t = f"【{app}】验证码：{c} 。验证码提供他人可能导致账号被盗。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=app), c

    def f02(r: random.Random):
        c = str(r.randint(1995, 2034)) if r.random() < 0.15 else _rand_digits(r, 4)
        app = r.choice(ZH_APPS)
        t = f"【{app}】验证码：{c}，如非本人操作，请忽略本短信。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=app), c

    def f03(r: random.Random):
        c = _rand_digits(r, 6)
        app = r.choice(ZH_APPS)
        t = f"【{app}】验证码{c}，用于安全中心验证。10分钟内有效。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=app), c

    def f04(r: random.Random):
        # Carrier promo-adjacent OTP (hasNegativeMessageContext=True because of 流量日包!)
        c = _rand_digits(r, 6)
        car = r.choice(ZH_CARRIERS)
        plan_id = f"25JT{_rand_digits(r, 4, avoid=(c,))}"
        gb = r.choice(["1GB", "2GB", "5GB", "10GB"])
        t = f"【{car}】(验证密码){c}。您正在线上渠道兑换统一营销流量日包-{gb}（编号：{plan_id}）。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=car), c

    def f05(r: random.Random):
        # Courier app login OTP (hasNegativeMessageContext=True because of 顺丰速运!)
        c = _rand_digits(r, 6)
        t = f"【顺丰速运】您的登录验证码为{c}，5分钟内有效，请勿泄露给他人。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="顺丰速运"), c

    def f06(r: random.Random):
        c = _rand_digits(r, 6)
        app = r.choice(ZH_APPS)
        t = f"【{app}】登录码 {c}，您正在新设备上登录账号，有效期5分钟。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=app), c

    def f07(r: random.Random):
        c = _rand_digits(r, 6)
        app = r.choice(ZH_APPS)
        t = f"【{app}】{c} 是您的身份验证随机码，15分钟内输入有效，请勿泄漏。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=app), c

    def f08(r: random.Random):
        c = _rand_digits(r, 6)
        app = r.choice(ZH_APPS)
        url = _rand_url(r, with_scheme=True)
        t = f"【{app}】认证码：{c}（用于找回密码）。安全帮助见 {url}"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=app), c

    def f09(r: random.Random):
        c = _rand_digits(r, 4)
        app = r.choice(ZH_APPS)
        t = f"【{app}】您的手机动态验证码为[{c}]，请在3分钟内完成输入。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=app), c

    def f10(r: random.Random):
        c = _rand_digits(r, 6)
        car = r.choice(ZH_CARRIERS)
        h = r.choice(["10086", "10010", "10000"])
        t = f"【{car}】激活码{c}，用于验证登录网上营业厅，如有疑问请咨询{h}。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=car), c

    def f11(r: random.Random):
        c = _rand_digits(r, 6)
        app = r.choice(ZH_APPS)
        emp = f"KDH{_rand_digits(r, 4, avoid=(c,))}Q"
        t = f"【{app}】员工工号{emp}正在登录内网，一次性代码：{c}，请勿告知他人。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=app), c

    def f12(r: random.Random):
        c = _rand_digits(r, 6)
        app = r.choice(ZH_APPS)
        t = f"【{app}】您正在申请绑定手机号，验证码 {c}，10分钟内有效。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=app), c

    return [
        (f"pos_zh_sms_app_f{i:02d}", fn)
        for i, fn in enumerate([f01, f02, f03, f04, f05, f06, f07, f08, f09, f10, f11, f12], 1)
    ]


def _pos_zh_sms_reply_confirm_families() -> List[Tuple[str, TemplateFn]]:
    def f01(r: random.Random):
        c = _rand_digits(r, 6)
        t = f"【订购确认提醒】您已阅知并同意开通，请在10分钟内回复【{c}】确认订购，回复其他内容则不订购。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="运营商"), c

    def f02(r: random.Random):
        c = _rand_digits(r, 6)
        car = r.choice(ZH_CARRIERS)
        t = f"【{car}】业务办理确认：如您同意开通畅享套餐，请在5分钟内回复[{c}]确认办理。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=car), c

    def f03(r: random.Random):
        c = _rand_digits(r, 4)
        car = r.choice(ZH_CARRIERS)
        t = f"【{car}】您正在申请取消副卡服务，请于10分钟内回复 {c} 确认操作，忽略则自动取消。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=car), c

    def f04(r: random.Random):
        c = _rand_digits(r, 6)
        b = r.choice(ZH_BANKS)
        tail = _rand_digits(r, 4, avoid=(c,))
        t = f"【{b}】尾号{tail}账户申请开通自动扣款，请在5分钟内回复「{c}」确认授权。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), c

    def f05(r: random.Random):
        c = _rand_digits(r, 6)
        car = r.choice(ZH_CARRIERS)
        amt = _rand_amount(r, avoid=c)
        t = f"【{car}】您即将订购年包服务（费用{amt}元），请回复（{c}）确认购买，咨询10086。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=car), c

    def f06(r: random.Random):
        c = _rand_digits(r, 6)
        car = r.choice(ZH_CARRIERS)
        t = f"【{car}】二次确认提醒：请于15分钟内回复\"{c}\"确认生效，非本人操作请勿回复。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=car), c

    def f07(r: random.Random):
        c = _rand_digits(r, 4)
        app = r.choice(ZH_APPS)
        t = f"【{app}】会员续费确认通知：同意自动续费请回复【{c}】确认，否则请忽略。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=app), c

    def f08(r: random.Random):
        c = _rand_digits(r, 6)
        car = r.choice(ZH_CARRIERS)
        ph = _rand_masked_phone(r)
        t = f"【{car}】尊敬的{ph}客户，如需办理国际漫游业务，请回复({c})确认开通。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=car), c

    def f09(r: random.Random):
        c = _rand_digits(r, 6)
        car = r.choice(ZH_CARRIERS)
        t = f"【{car}】流量日包订购二次确认：请在10分钟内回复【{c}】确认订购，回复N取消。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=car), c

    def f10(r: random.Random):
        c = _rand_digits(r, 6)
        b = r.choice(ZH_BANKS)
        t = f"【{b}】大额转账风险提醒：如确认收款人无误，请回复 {c} 确认继续交易。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), c

    return [
        (f"pos_zh_reply_f{i:02d}", fn)
        for i, fn in enumerate([f01, f02, f03, f04, f05, f06, f07, f08, f09, f10], 1)
    ]


def _pos_zh_email_families() -> List[Tuple[str, TemplateFn]]:
    def f01(r: random.Random):
        c = _rand_digits(r, 6)
        split_c = f"{c[:3]} {c[3:]}"
        svc = r.choice(EN_SERVICES)
        body = f"您好，您的一次性验证码为：{split_c}，10分钟内有效，请勿泄露给他人。"
        return MessageInput(_pick_email_pkg(r), title="您的登录验证码", big_text=body, sender=svc), c

    def f02(r: random.Random):
        c = _rand_digits(r, 6)
        app = r.choice(ZH_APPS)
        yr = _rand_year(r)
        body = f"亲爱的用户：\n您的邮箱验证码是 {c}，有效期15分钟。\n如非本人操作请忽略。\n© {yr} {app}"
        return MessageInput(_pick_email_pkg(r), title=f"{app}安全验证", big_text=body, sender=app), c

    def f03(r: random.Random):
        c = _rand_digits(r, 6)
        split_c = f"{c[:3]}-{c[3:]}"
        app = r.choice(ZH_APPS)
        url = _rand_url(r, True)
        body = f"您正在重置账户密码，安全码：{split_c}。请在10分钟内输入。帮助中心：{url}"
        return MessageInput(_pick_email_pkg(r), title="重置密码确认", big_text=body, sender=app), c

    def f04(r: random.Random):
        c = _rand_digits(r, 6)
        app = r.choice(ZH_APPS)
        dt = _rand_date_iso(r)
        body = f"账号安全通知\n时间：{dt}\n校验码：【{c}】\n该动态码用于登录验证，请勿向任何人提供。"
        return MessageInput(_pick_email_pkg(r), title="新设备登录校验码", big_text=body, sender=app), c

    def f05(r: random.Random):
        c = _rand_digits(r, 4)
        app = r.choice(ZH_APPS)
        body = f"您好，您申请的注册验证码：{c}，5分钟内有效。"
        return MessageInput(_pick_email_pkg(r), title=f"欢迎加入{app}", big_text=body, sender=app), c

    def f06(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        yr = _rand_year(r)
        body = f"尊敬的用户，您正在进行两步身份验证。\n一次性密码：{c}\n有效期10分钟。\nCopyright {yr} {svc} Inc."
        return MessageInput(_pick_email_pkg(r), title=f"{svc} 两步验证", big_text=body, sender=svc), c

    def f07(r: random.Random):
        c = _rand_digits(r, 6)
        app = r.choice(ZH_APPS)
        body = f"请使用以下确认码完成邮箱绑定：\n\n{c}\n\n验证码10分钟内有效，切勿告知他人。"
        return MessageInput(_pick_email_pkg(r), title="邮箱绑定确认码", big_text=body, sender=app), c

    def f08(r: random.Random):
        c = _rand_digits(r, 6)
        b = r.choice(ZH_BANKS)
        h = r.choice(ZH_HOTLINES[:7])
        body = f"尊敬的贵宾客户：您的网银登录动态码为 {c}，有效期5分钟。如有疑问请致电{h}。"
        return MessageInput(_pick_email_pkg(r), title=f"{b}电子银行动态码", big_text=body, sender=b), c

    def f09(r: random.Random):
        c = _rand_digits(r, 6)
        app = r.choice(ZH_APPS)
        body = f"【{app}】您的一次性代码为：{c}，正在登录云端控制台，请勿泄露。"
        return MessageInput(_pick_email_pkg(r), title="控制台登录提醒", big_text=body, sender=app), c

    def f10(r: random.Random):
        c = _rand_digits(r, 8)
        svc = r.choice(EN_SERVICES)
        body = f"安全中心通知：请输入认证码 {c} 以完成开发者账号验证。有效期15分钟。"
        return MessageInput(_pick_email_pkg(r), title="开发者安全认证码", big_text=body, sender=svc), c

    return [
        (f"pos_zh_email_f{i:02d}", fn)
        for i, fn in enumerate([f01, f02, f03, f04, f05, f06, f07, f08, f09, f10], 1)
    ]


def _pos_en_email_numeric_families() -> List[Tuple[str, TemplateFn]]:
    def f01(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        yr = _rand_year(r)
        zipc = _rand_zip(r, avoid=c)
        body = (
            f"Enter verification code {c} to sign in. Valid for 15 minutes.\n"
            f"If you didn't request this, you can safely ignore it.\n"
            f"© {yr} {svc}, Inc. 88 Market St, San Francisco, CA {zipc}."
        )
        return MessageInput(_pick_email_pkg(r), title=f"Your {svc} launch code", big_text=body, sender=svc), c

    def f02(r: random.Random):
        c = _rand_digits(r, 6)
        split_c = f"{c[:3]}-{c[3:]}"
        svc = r.choice(EN_SERVICES)
        body = f"Your temporary login code is {split_c}. If you didn't request this, ignore it."
        return MessageInput(_pick_email_pkg(r), title="Login code", big_text=body, sender=svc), c

    def f03(r: random.Random):
        c = _rand_digits(r, 6)
        split_c = f"{c[:3]} {c[3:]}"
        svc = r.choice(EN_SERVICES)
        url = _rand_url(r, True)
        body = f"Hi there,\nUse this security code to confirm your account:\n{split_c}\nExpires in 10 minutes. Help: {url}"
        return MessageInput(_pick_email_pkg(r), title=f"{svc} Security Code", big_text=body, sender=svc), c

    def f04(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        body = f"Your one-time password is: {c}\nDo not share this code with anyone."
        return MessageInput(_pick_email_pkg(r), title=f"{svc} Sign-in verification", big_text=body, sender=svc), c

    def f05(r: random.Random):
        c = _rand_digits(r, 4)
        svc = r.choice(EN_SERVICES)
        body = f"Please enter PIN code {c} to verify your email address. Valid for 5 minutes."
        return MessageInput(_pick_email_pkg(r), title="Verify your email", big_text=body, sender=svc), c

    def f06(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        yr = _rand_year(r)
        body = f"Authentication code: {c}\nRequested on {_rand_date_iso(r)} UTC.\nNever share this code. Copyright {yr} {svc}."
        return MessageInput(_pick_email_pkg(r), title="2FA Verification", big_text=body, sender=svc), c

    def f07(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        body = f"Here is your sign-in code for {svc}: {c}. This code will expire in 10 minutes."
        return MessageInput(_pick_email_pkg(r), title=f"Sign in to {svc}", big_text=body, sender=svc), c

    def f08(r: random.Random):
        c = _rand_digits(r, 8)
        svc = r.choice(EN_SERVICES)
        body = f"To complete login, enter your 2FA code: {c}. If you did not request this, secure your account."
        return MessageInput(_pick_email_pkg(r), title="Action required: 2FA code", big_text=body, sender=svc), c

    def f09(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        title = f"{c} is your {svc} verification code"
        body = f"Enter {c} in your browser to finish signing in. Valid for 15 minutes."
        return MessageInput(_pick_email_pkg(r), title=title, big_text=body, sender=svc), c

    def f10(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        body = f"Confirm your identity\nPasscode: [{c}]\nDo not share this passcode with anyone."
        return MessageInput(_pick_email_pkg(r), title=f"{svc} Passcode", big_text=body, sender=svc), c

    def f11(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        yr = _rand_year(r)
        body = f"Hello,\nYour confirmation code is {c}.\nExpires in 10 minutes.\n--\n{svc} Team {yr}"
        return MessageInput(_pick_email_pkg(r), title="Confirmation code", big_text=body, sender=svc), c

    def f12(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        body = f"Use code {c} to log in to your {svc} workspace. Valid for 10 minutes."
        return MessageInput(_pick_email_pkg(r), title=f"Your {svc} login link", big_text=body, sender=svc), c

    def f13(r: random.Random):
        # Noisy HTML-stripped email: distractor ticket ID before delayed OTP line (>30 chars from keyword)
        c = _rand_digits(r, 6)
        ticket = _rand_digits(r, 5, avoid=(c,))
        svc = r.choice(EN_SERVICES)
        yr = _rand_year(r)
        body = (
            f"Request #{ticket} from your browser.\n"
            f"Your verification code is shown below. Please type it on the sign-in screen:\n\n"
            f"{c}\n\n"
            f"Valid for 10 minutes. Do not share this code.\n© {yr} {svc}"
        )
        return MessageInput(_pick_email_pkg(r), title=f"{svc} sign-in", big_text=body, sender=svc), c

    def f14(r: random.Random):
        # Minimalist email with delayed code and no colon before code
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        body = (
            f"We received a login attempt for your account.\n"
            f"Your security code is ready to use on the sign-in screen right now.\n\n"
            f"{c}\n\n"
            f"Expires in 15 minutes."
        )
        return MessageInput(_pick_email_pkg(r), title=f"{svc} account notice", big_text=body, sender=svc), c

    def f15(r: random.Random):
        # Multi-line HTML-stripped email with delayed 6-digit OTP and footer copyright
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        yr = _rand_year(r)
        body = (
            f"Hello from {svc},\n"
            f"A one-time code was requested to sign in from a new desktop browser.\n\n"
            f"{c}\n\n"
            f"This token is valid for 10 minutes. Never share it.\n© {yr} {svc} Inc."
        )
        return MessageInput(_pick_email_pkg(r), title=f"{svc} new sign-in", big_text=body, sender=svc), c

    return [
        (f"pos_en_email_num_f{i:02d}", fn)
        for i, fn in enumerate([f01, f02, f03, f04, f05, f06, f07, f08, f09, f10, f11, f12, f13, f14, f15], 1)
    ]


def _pos_en_email_alnum_families() -> List[Tuple[str, TemplateFn]]:
    def f01(r: random.Random):
        c = _rand_alnum(r, 6)
        svc = r.choice(EN_SERVICES)
        body = f"Use code: {c} to verify your email address."
        return MessageInput(_pick_email_pkg(r), title="Verification Code", big_text=body, sender=svc), c

    def f02(r: random.Random):
        c = _rand_alnum(r, 6)
        svc = r.choice(EN_SERVICES)
        yr = _rand_year(r)
        body = f"Your {svc} verification code is {c}. Valid for 10 minutes.\n© {yr} {svc}"
        return MessageInput(_pick_email_pkg(r), title=f"{svc} account verification", big_text=body, sender=svc), c

    def f03(r: random.Random):
        c = _rand_alnum(r, 6)
        svc = r.choice(EN_SERVICES)
        body = f"Security code: {c}\nEnter this code to sign in to {svc}. Never share it."
        return MessageInput(_pick_email_pkg(r), title="Security alert", big_text=body, sender=svc), c

    def f04(r: random.Random):
        c = _rand_alnum(r, 6)
        svc = r.choice(EN_SERVICES)
        body = f"Enter code {c} on the sign-in screen. If you did not request this, ignore this email."
        return MessageInput(_pick_email_pkg(r), title="Sign-in code", big_text=body, sender=svc), c

    def f05(r: random.Random):
        c = _rand_alnum(r, 7)
        svc = r.choice(EN_SERVICES)
        body = f"Your one-time code is {c}. Expires in 15 minutes."
        return MessageInput(_pick_email_pkg(r), title=f"{svc} One-Time Code", big_text=body, sender=svc), c

    def f06(r: random.Random):
        c = _rand_alnum(r, 6)
        svc = r.choice(EN_SERVICES)
        url = _rand_url(r, True)
        body = f"Auth code: {c} — confirm your login at {url}. Valid for 10 minutes."
        return MessageInput(_pick_email_pkg(r), title=f"{svc} Auth Code", big_text=body, sender=svc), c

    def f07(r: random.Random):
        c = _rand_alnum(r, 5)
        svc = r.choice(EN_SERVICES)
        body = f"Your access code is {c}. Do not share this code with anyone."
        return MessageInput(_pick_email_pkg(r), title="Access Code", big_text=body, sender=svc), c

    def f08(r: random.Random):
        c = _rand_alnum(r, 8)
        svc = r.choice(EN_SERVICES)
        body = f"Login code: [{c}]. Use it within 10 minutes to log in to {svc}."
        return MessageInput(_pick_email_pkg(r), title="Temporary login code", big_text=body, sender=svc), c

    def f09(r: random.Random):
        c = _rand_alnum(r, 6)
        svc = r.choice(EN_SERVICES)
        body = f"Hi,\nYour confirmation code: {c}\nValid for 15 minutes."
        return MessageInput(_pick_email_pkg(r), title=f"Confirm your {svc} email", big_text=body, sender=svc), c

    def f10(r: random.Random):
        c = _rand_alnum(r, 6)
        svc = r.choice(EN_SERVICES)
        body = f"TOTP backup verification code {c} requested for your {svc} account."
        return MessageInput(_pick_email_pkg(r), title="Account security", big_text=body, sender=svc), c

    return [
        (f"pos_en_email_alnum_f{i:02d}", fn)
        for i, fn in enumerate([f01, f02, f03, f04, f05, f06, f07, f08, f09, f10], 1)
    ]


def _pos_en_email_alpha_families() -> List[Tuple[str, TemplateFn]]:
    """All-uppercase alphabetic English OTP emails (e.g. Exa Dashboard sign-in codes)."""

    def f01(r: random.Random):
        c = _rand_upper_alpha(r, 6)
        svc = r.choice(EN_SERVICES)
        body = (
            f"Sign in to {svc} Dashboard {c} Enter this code to sign in as user@example.com "
            f"Sign in to the Dashboard If you didn't try to log in, you can ignore this email"
        )
        return MessageInput(_pick_email_pkg(r), title=f"Sign in to {svc} Dashboard", big_text=body, sender=svc), c

    def f02(r: random.Random):
        c = _rand_upper_alpha(r, 6)
        svc = r.choice(EN_SERVICES)
        body = f"Enter this code to sign in to {svc}:\n\n{c}\n\nValid for 10 minutes. Never share this code."
        return MessageInput(_pick_email_pkg(r), title=f"{svc} sign-in code", big_text=body, sender=svc), c

    def f03(r: random.Random):
        c = _rand_upper_alpha(r, 6)
        svc = r.choice(EN_SERVICES)
        body = f"{c} is your {svc} login code. Enter the code in your browser to continue."
        return MessageInput(_pick_email_pkg(r), title=f"Your {svc} login code", big_text=body, sender=svc), c

    def f04(r: random.Random):
        c = _rand_upper_alpha(r, 6)
        svc = r.choice(EN_SERVICES)
        yr = _rand_year(r)
        body = f"Your verification code is: {c}\nUse this code to verify your email address.\n© {yr} {svc}"
        return MessageInput(_pick_email_pkg(r), title="Verification Code", big_text=body, sender=svc), c

    def f05(r: random.Random):
        c = _rand_upper_alpha(r, 6)
        svc = r.choice(EN_SERVICES)
        body = f"Hi,\nUse the following code to sign in to {svc}:\n\n{c}\n\nExpires in 15 minutes."
        return MessageInput(_pick_email_pkg(r), title=f"Sign in to {svc}", big_text=body, sender=svc), c

    def f06(r: random.Random):
        c = _rand_upper_alpha(r, 5)
        svc = r.choice(EN_SERVICES)
        body = f"Security code: {c}\nIf you did not request this, you can safely ignore this email."
        return MessageInput(_pick_email_pkg(r), title=f"{svc} Security Code", big_text=body, sender=svc), c

    def f07(r: random.Random):
        c = _rand_upper_alpha(r, 7)
        svc = r.choice(EN_SERVICES)
        body = f"One-time code for {svc}: {c}. Enter this code to confirm your account."
        return MessageInput(_pick_email_pkg(r), title="One-time code", big_text=body, sender=svc), c

    def f08(r: random.Random):
        c = _rand_upper_alpha(r, 6)
        svc = r.choice(EN_SERVICES)
        body = f"OTP: {c} (valid for 5 minutes). Do not share this code with anyone."
        return MessageInput(_pick_email_pkg(r), title=f"{svc} OTP", big_text=body, sender=svc), c

    def f09(r: random.Random):
        c = _rand_upper_alpha(r, 8)
        svc = r.choice(EN_SERVICES)
        body = f"Your temporary code is [{c}]. Use this code to log in to {svc}."
        return MessageInput(_pick_email_pkg(r), title=f"{svc} temporary code", big_text=body, sender=svc), c

    def f10(r: random.Random):
        c = _rand_upper_alpha(r, 6)
        svc = r.choice(EN_SERVICES)
        body = f"{svc} Login\n{c}\nUse the code above to verify your identity. Valid for 10 minutes."
        return MessageInput(_pick_email_pkg(r), title=f"Sign in to {svc}", big_text=body, sender=svc), c

    return [
        (f"pos_en_email_alpha_f{i:02d}", fn)
        for i, fn in enumerate([f01, f02, f03, f04, f05, f06, f07, f08, f09, f10], 1)
    ]


def _pos_en_sms_families() -> List[Tuple[str, TemplateFn]]:
    def f01(r: random.Random):
        c = _rand_digits(r, 6)
        t = f"G-{c} is your Google verification code."
        return MessageInput(_pick_sms_pkg(r), text=t, sender="Google"), c

    def f02(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        t = f"Your {svc} verification code is {c}. Do not share it with anyone."
        return MessageInput(_pick_sms_pkg(r), text=t, sender=svc), c

    def f03(r: random.Random):
        c = _rand_digits(r, 6)
        split_c = f"{c[:3]}-{c[3:]}"
        svc = r.choice(EN_SERVICES)
        t = f"{svc}: Your security code is {split_c}. Expires in 10 minutes."
        return MessageInput(_pick_sms_pkg(r), text=t, sender=svc), c

    def f04(r: random.Random):
        c = str(r.randint(1995, 2034)) if r.random() < 0.15 else _rand_digits(r, 4)
        svc = r.choice(EN_SERVICES)
        t = f"[{svc}] OTP: {c}. Valid for 5 minutes. Never share this code."
        return MessageInput(_pick_sms_pkg(r), text=t, sender=svc), c

    def f05(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        t = f"Use code {c} for {svc} authentication. If you didn't request this, ignore."
        return MessageInput(_pick_sms_pkg(r), text=t, sender=svc), c

    def f06(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        t = f"{c} is your {svc} login code. Valid for 10 min."
        return MessageInput(_pick_sms_pkg(r), text=t, sender=svc), c

    def f07(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        t = f"Your {svc} passcode is {c}. Do not share with anyone."
        return MessageInput(_pick_sms_pkg(r), text=t, sender=svc), c

    def f08(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        t = f"<{svc}> One-time code: {c}. Enter this to confirm your sign in."
        return MessageInput(_pick_sms_pkg(r), text=t, sender=svc), c

    def f09(r: random.Random):
        c = _rand_digits(r, 6)
        split_c = f"{c[:3]} {c[3:]}"
        svc = r.choice(EN_SERVICES)
        t = f"{svc} verify code: {split_c}. Valid for 5 minutes."
        return MessageInput(_pick_sms_pkg(r), text=t, sender=svc), c

    def f10(r: random.Random):
        c = _rand_digits(r, 6)
        t = f"G-{c} is your verification code. Don't share your code with anyone."
        return MessageInput(_pick_email_pkg(r), title=f"G-{c} is your Google verification code.", sender="Google"), c

    def f11(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        t = f"{c} is your {svc} verification code. Do not share this code with anyone."
        return MessageInput(_pick_sms_pkg(r), text=t, sender=svc), c

    def f12(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        t = f"{c} - enter this code to sign in to {svc}. Expires in 5 minutes."
        return MessageInput(_pick_sms_pkg(r), text=t, sender=svc), c

    return [
        (f"pos_en_sms_f{i:02d}", fn)
        for i, fn in enumerate([f01, f02, f03, f04, f05, f06, f07, f08, f09, f10, f11, f12], 1)
    ]


def _pos_ja_otp_families() -> List[Tuple[str, TemplateFn]]:
    def f01(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(JA_SERVICES)
        body = f"{svc}の認証コードは {c} です。有効期限は10分です。"
        return MessageInput(_pick_email_pkg(r), title="認証コードのお知らせ", big_text=body, sender=svc), c

    def f02(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(JA_SERVICES)
        body = f"いつもご利用ありがとうございます。\n確認コード：{c}\n他人に教えないでください。"
        return MessageInput(_pick_email_pkg(r), title=f"{svc} 確認コード", big_text=body, sender=svc), c

    def f03(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(JA_SERVICES)
        yr = _rand_year(r)
        body = f"セキュリティコード: {c}\n有効期限は15分です。心当たりがない場合は破棄してください。\n© {yr} {svc}"
        return MessageInput(_pick_email_pkg(r), title="セキュリティコードのご案内", big_text=body, sender=svc), c

    def f04(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(JA_SERVICES)
        body = f"【{svc}】ワンタイムパスワードは【{c}】です。10分以内に入力してください。"
        return MessageInput(_pick_sms_pkg(r), text=body, sender=svc), c

    def f05(r: random.Random):
        c = _rand_digits(r, 4)
        svc = r.choice(JA_SERVICES)
        body = f"{svc}の認証番号：{c}。有効期限は5分です。他人に教えないでください。"
        return MessageInput(_pick_sms_pkg(r), text=body, sender=svc), c

    def f06(r: random.Random):
        c = _rand_digits(r, 6)
        split_c = f"{c[:3]}-{c[3:]}"
        svc = r.choice(JA_SERVICES)
        body = f"ログイン用の認証コードは「{split_c}」です。心当たりがない場合は無視してください。"
        return MessageInput(_pick_email_pkg(r), title="ログイン認証", big_text=body, sender=svc), c

    def f07(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(JA_SERVICES)
        url = _rand_url(r, True)
        body = f"二段階認証コード: {c}\n有効期限10分。サポート: {url}"
        return MessageInput(_pick_email_pkg(r), title=f"{svc} 二段階認証", big_text=body, sender=svc), c

    def f08(r: random.Random):
        c = _rand_alnum(r, 6)
        svc = r.choice(JA_SERVICES)
        body = f"本人確認のため、認証コード {c} を画面に入力してください。有効期限は10分です。"
        return MessageInput(_pick_email_pkg(r), title="本人確認コード", big_text=body, sender=svc), c

    def f09(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(JA_SERVICES)
        body = f"【{svc}】認証番号 {c}（有効期限5分）。他人に教えないでください。"
        return MessageInput(_pick_sms_pkg(r), text=body, sender=svc), c

    def f10(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(JA_SERVICES)
        body = f"{c} があなたの{svc}確認コードです。心当たりがない場合はお知らせください。"
        return MessageInput(_pick_email_pkg(r), title="アカウント確認", big_text=body, sender=svc), c

    return [
        (f"pos_ja_otp_f{i:02d}", fn)
        for i, fn in enumerate([f01, f02, f03, f04, f05, f06, f07, f08, f09, f10], 1)
    ]


def _pos_mixed_bilingual_families() -> List[Tuple[str, TemplateFn]]:
    def f01(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        body = f"您的登录验证码是 {c}。Your verification code expires in 10 minutes."
        return MessageInput(_pick_email_pkg(r), title=f"{svc} Verification Code", big_text=body, sender=svc), c

    def f02(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        body = f"[{svc}] OTP 验证码: {c}. Valid for 5 minutes / 5分钟内有效."
        return MessageInput(_pick_sms_pkg(r), text=body, sender=svc), c

    def f03(r: random.Random):
        c = _rand_alnum(r, 6)
        svc = r.choice(EN_SERVICES)
        body = f"Use code: {c} 完成账号安全验证。Do not share."
        return MessageInput(_pick_email_pkg(r), title="安全验证 Security Code", big_text=body, sender=svc), c

    def f04(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        body = f"認証コード / Verification code: {c}\nValid for 10 minutes."
        return MessageInput(_pick_email_pkg(r), title=f"{svc} Login / ログイン", big_text=body, sender=svc), c

    def f05(r: random.Random):
        c = _rand_digits(r, 6)
        b = r.choice(ZH_BANKS)
        tail = _rand_digits(r, 4, avoid=(c,))
        body = f"【{b}】Card ending {tail} OTP / 交易验证码：{c}，请勿泄露。"
        return MessageInput(_pick_sms_pkg(r), text=body, sender=b), c

    def f06(r: random.Random):
        c = _rand_digits(r, 6)
        split_c = f"{c[:3]} {c[3:]}"
        svc = r.choice(EN_SERVICES)
        body = f"您好，请输入 security code {split_c} 完成登录。"
        return MessageInput(_pick_email_pkg(r), title=f"{svc} 登录通知", big_text=body, sender=svc), c

    def f07(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(JA_SERVICES)
        body = f"One-time password (ワンタイムパスワード): {c}. Expires in 10 minutes."
        return MessageInput(_pick_email_pkg(r), title="認証コード", big_text=body, sender=svc), c

    def f08(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        yr = _rand_year(r)
        body = f"【{svc}】Passcode 动态密码：{c}，10分钟内有效。© {yr} {svc}"
        return MessageInput(_pick_email_pkg(r), title="Sign-in verification", big_text=body, sender=svc), c

    def f09(r: random.Random):
        c = _rand_digits(r, 4)
        svc = r.choice(EN_SERVICES)
        body = f"[{svc}] PIN code 校验码：{c}，请勿告知他人。"
        return MessageInput(_pick_sms_pkg(r), text=body, sender=svc), c

    def f10(r: random.Random):
        c = _rand_digits(r, 6)
        svc = r.choice(EN_SERVICES)
        body = f"Enter 2FA code {c} / 请输入双因素验证码 {c}。"
        return MessageInput(_pick_email_pkg(r), title=f"{svc} 2FA", big_text=body, sender=svc), c

    return [
        (f"pos_mixed_f{i:02d}", fn)
        for i, fn in enumerate([f01, f02, f03, f04, f05, f06, f07, f08, f09, f10], 1)
    ]


# ===========================================================================
# HARD NEGATIVE TEMPLATE FAMILIES (8 categories, 10+ distinct families each)
# ===========================================================================

def _neg_express_pickup_families() -> List[Tuple[str, TemplateFn]]:
    def f01(r: random.Random):
        p = _rand_pickup_code(r)
        st = r.choice(ZH_STATIONS)
        t = f"【菜鸟驿站】您有1个包裹已到{st}，请凭{p}取件"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="菜鸟驿站"), None

    def f02(r: random.Random):
        p = _rand_pickup_code(r)
        addr = r.randint(1000, 9999)
        t = f"【快递通知】凭{p}到北二楼菜鸟驿站取货，地址：兴隆段{addr}号"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="快递通知"), None

    def f03(r: random.Random):
        p1, p2 = _rand_pickup_code(r), _rand_pickup_code(r)
        t = f"【菜鸟驿站】请凭{p1}, {p2}到菜鸟驿站取件，营业时间09:00-21:00"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="菜鸟驿站"), None

    def f04(r: random.Random):
        code = _rand_digits(r, 6)
        t = f"【丰邻快递柜】您的包裹已投递至东门3号柜，请凭取件码{code}及时取件。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="丰邻快递柜"), None

    def f05(r: random.Random):
        code = _rand_digits(r, 6)
        t = f"【极兔速递】您的快递已到达社区驿站，取货码：{code}，请在20:30前领取。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="极兔速递"), None

    def f06(r: random.Random):
        box = _rand_digits(r, 4)
        p = _rand_pickup_code(r)
        t = f"【顺丰速运】您的快件已存放至{box}号货架，请凭{p}前往驿站取件。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="顺丰速运"), None

    def f07(r: random.Random):
        waybill = _rand_digits(r, 8)
        t = f"【顺丰速运】运单号{waybill}的包裹已派送中，快递员将在14:00前联系您。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="顺丰速运"), None

    def f08(r: random.Random):
        code = _rand_digits(r, 8)
        t = f"【云帆快递】包裹已入库，请凭 {code} 到小区西门快递驿站自提，联系10086。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="云帆快递"), None

    def f09(r: random.Random):
        p = _rand_pickup_code(r)
        code = _rand_digits(r, 4)
        t = f"【菜鸟驿站】您尾号{code}手机的2个包裹已到站，请凭{p}取件，超时将退回。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="菜鸟驿站"), None

    def f10(r: random.Random):
        code = _rand_digits(r, 6)
        url = _rand_url(r, False)
        t = f"【驿站提醒】您有包裹待取，取件码 {code}，查看位置 {url}"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="驿站提醒"), None

    return [
        (f"neg_express_f{i:02d}", fn)
        for i, fn in enumerate([f01, f02, f03, f04, f05, f06, f07, f08, f09, f10], 1)
    ]


def _neg_short_links_promo_families() -> List[Tuple[str, TemplateFn]]:
    def f01(r: random.Random):
        b = r.choice(ZH_BANKS)
        url = _rand_url(r, False)
        t = f"【{b}】业务提醒：您有红包即将过期，查看>> {url} 。拒收请回复R"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), None

    def f02(r: random.Random):
        url = _rand_url(r, True)
        h = r.choice(["10086", "10010", "10000"])
        t = f"【权益领取提醒】可领话费兑换券（0.39元*7张），请点击 {url} 查看。退订咨询{h}。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="运营商"), None

    def f03(r: random.Random):
        b = r.choice(ZH_BANKS)
        amt = _rand_amount(r)
        url = _rand_url(r, True)
        yr = _rand_year(r)
        t = f"【{b}】{yr}年12月31日前报名活动，快捷消费累计满{amt}元可参与抽奖，活动链接：{url}"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), None

    def f04(r: random.Random):
        app = r.choice(ZH_APPS)
        url = _rand_url(r, True)
        t = f"【{app}】提供一键导航服务，点击查看>{url} 拒收请回复R"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=app), None

    def f05(r: random.Random):
        b = r.choice(ZH_BANKS)
        pts = r.randint(1200, 9800)
        url = _rand_url(r, False)
        t = f"【{b}】您当前福气值{pts}分可兑换好礼，点击 {url} 参与抽奖，拒收请回复R。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), None

    def f06(r: random.Random):
        car = r.choice(ZH_CARRIERS)
        url = _rand_url(r, True)
        amt = r.choice(["1000", "2000", "3000"])
        t = f"【{car}】话费权益升级！充值满{amt}元赠好礼，详情见 {url} 退订回复TD。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=car), None

    def f07(r: random.Random):
        app = r.choice(ZH_APPS)
        url = _rand_url(r, False)
        coupon = _rand_alnum(r, 6)
        t = f"【{app}】双十二大促开启！限时领取兑换券（编号{coupon}），入口：{url} 拒收请回复R"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=app), None

    def f08(r: random.Random):
        b = r.choice(ZH_BANKS)
        url = _rand_url(r, False)
        yr = _rand_year(r)
        t = f"【{b}】{yr}年度账单已生成，立即查看 {url} 还可参与抽奖赢好礼！"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), None

    def f09(r: random.Random):
        ret = r.choice(EN_RETAILERS)
        url = _rand_url(r, True)
        pct = r.choice(["1000", "2026", "5000"])
        body = f"Flash sale at {ret}! Save up to ${pct} today only. Shop now: {url}\nUnsubscribe anytime."
        return MessageInput(_pick_email_pkg(r), title="Weekend Flash Sale!", big_text=body, sender=ret), None

    def f10(r: random.Random):
        app = r.choice(ZH_APPS)
        url = _rand_url(r, True)
        num = _rand_digits(r, 4)
        t = f"【{app}】恭喜获得{num}元满减红包即将过期，快戳 {url} 领取！拒收请回复R"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=app), None

    def f11(r: random.Random):
        # English promo/coupon email with "use this code" + checkout/discount context
        ret = r.choice(EN_RETAILERS)
        code = _rand_alnum(r, 6)
        pct = r.choice(["15", "20", "25", "30"])
        body = f"Limited offer at {ret}! Use this code at checkout: {code} for {pct}% off your order. Unsubscribe."
        return MessageInput(_pick_email_pkg(r), title=f"Save {pct}% at {ret}!", big_text=body, sender=ret), None

    def f12(r: random.Random):
        # English coupon email with all-uppercase alphabetic promo code
        ret = r.choice(EN_RETAILERS)
        code = _rand_upper_alpha(r, 6)
        pct = r.choice(["10", "20", "30", "40"])
        body = f"Members-only sale! Enter coupon code: {code} at checkout for {pct}% off today. Unsubscribe."
        return MessageInput(_pick_email_pkg(r), title="Exclusive Coupon Inside", big_text=body, sender=ret), None

    def f13(r: random.Random):
        # English bare promo code email ("Use this code <ALPHA> for 25% off! Unsubscribe.")
        ret = r.choice(EN_RETAILERS)
        code = _rand_upper_alpha(r, 6)
        pct = r.choice(["15", "20", "25", "35"])
        body = f"Flash deal from {ret}! Use this code {code} for {pct}% off your cart today only. Unsubscribe."
        return MessageInput(_pick_email_pkg(r), title=f"{ret} Flash Deal", big_text=body, sender=ret), None

    def f14(r: random.Random):
        # English promo code with mixed alphanumeric + "promo code" prefix
        ret = r.choice(EN_RETAILERS)
        code = _rand_alnum(r, 6)
        pct = r.choice(["20", "25", "30"])
        body = f"Enjoy {pct}% off! Enter promo code {code} at checkout before midnight. Unsubscribe."
        return MessageInput(_pick_email_pkg(r), title=f"Your {ret} Promo Code", big_text=body, sender=ret), None

    return [
        (f"neg_promo_link_f{i:02d}", fn)
        for i, fn in enumerate([f01, f02, f03, f04, f05, f06, f07, f08, f09, f10, f11, f12, f13, f14], 1)
    ]


def _neg_bank_card_txn_families() -> List[Tuple[str, TemplateFn]]:
    def f01(r: random.Random):
        b = r.choice(ZH_BANKS)
        tail = _rand_digits(r, 4)
        dt = _rand_date_iso(r)
        t = f"您尾号为{tail}的借记卡已于{dt}办理了销卡交易，感谢您的使用。【{b}】"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), None

    def f02(r: random.Random):
        b, h = r.choice(ZH_BANKS), r.choice(ZH_HOTLINES[:7])
        tail = _rand_digits(r, 4)
        amt = _rand_amount(r)
        bal = r.randint(12000, 98000)
        t = f"【{b}】您尾号{tail}储蓄卡消费{amt}元，当前余额{bal}元。详询{h}。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), None

    def f03(r: random.Random):
        b = r.choice(ZH_BANKS)
        tail = _rand_digits(r, 4)
        amt = _rand_amount(r)
        t = f"【{b}】您卡号尾数{tail}的信用卡本期账单金额{amt}元，最后还款日12月28日。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), None

    def f04(r: random.Random):
        b, h = r.choice(ZH_BANKS), r.choice(ZH_HOTLINES[:7])
        tail = _rand_digits(r, 4)
        amt = _rand_amount(r)
        t = f"【{b}】尾号{tail}账户于12月22日15:30入账人民币{amt}元，余额52800元，客服{h}。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), None

    def f05(r: random.Random):
        b = r.choice(ZH_BANKS)
        tail = _rand_digits(r, 4)
        yr = _rand_year(r)
        t = f"【{b}】尊敬的客户，您尾号{tail}信用卡{yr}年积分将于12月31日清零，请及时兑换。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), None

    def f06(r: random.Random):
        b, h = r.choice(ZH_BANKS), r.choice(ZH_HOTLINES[:7])
        tail = _rand_digits(r, 4)
        amt = _rand_amount(r)
        t = f"【{b}】充值提醒：您尾号{tail}卡片已成功充值{amt}元，如有疑问请拨打{h}。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), None

    def f07(r: random.Random):
        b = r.choice(ZH_BANKS)
        tail = _rand_digits(r, 4)
        amt = _rand_amount(r)
        t = f"【{b}】您尾号为{tail}的银行卡自动还款成功，扣款金额RMB {amt}，无需重复还款。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), None

    def f08(r: random.Random):
        b, h = r.choice(ZH_BANKS), r.choice(ZH_HOTLINES[:7])
        acct = _rand_digits(r, 6)
        amt = _rand_amount(r)
        t = f"【{b}】账号{acct}理财产品已到期兑付，本息合计￥{amt}，请致电{h}查询详情。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), None

    def f09(r: random.Random):
        b = r.choice(ZH_BANKS)
        tail = _rand_digits(r, 4)
        dt = _rand_date_iso(r)
        t = f"【{b}】您尾号{tail}借记卡于{dt}签约代扣服务成功，消费满2000元享立减。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), None

    def f10(r: random.Random):
        b, h = r.choice(ZH_BANKS), r.choice(ZH_HOTLINES[:7])
        tail = _rand_digits(r, 4)
        t = f"【{b}】您的电子回单已发送，卡号尾号{tail}，如未办理请及时联系{h}。"
        return MessageInput(_pick_email_pkg(r), title=f"{b}交易提醒", big_text=t, sender=b), None

    return [
        (f"neg_bank_txn_f{i:02d}", fn)
        for i, fn in enumerate([f01, f02, f03, f04, f05, f06, f07, f08, f09, f10], 1)
    ]


def _neg_telecom_bills_families() -> List[Tuple[str, TemplateFn]]:
    def f01(r: random.Random):
        car = r.choice(ZH_CARRIERS)
        pid = f"25SN{_rand_digits(r, 6)}"
        dt = _rand_date_zh(r)
        gb = r.choice(["1GB", "5GB", "10GB", "20GB"])
        t = f"【到期提醒】尊敬的客户，您的{gb}流量日包（编号：{pid}）将于{dt}到期。【{car}】"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=car), None

    def f02(r: random.Random):
        ph = _rand_masked_phone(r)
        t = f"【流量提醒】截至12月20日11时24分，您{ph}本月1GB流量日包内流量已用完。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="运营商"), None

    def f03(r: random.Random):
        car = r.choice(ZH_CARRIERS)
        h = r.choice(["10086", "10010", "10000"])
        mb = r.randint(1024, 9999)
        t = f"【{car}】流量账单：截至昨日23:59，本月已用流量{mb}MB，余额充足，咨询{h}。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=car), None

    def f04(r: random.Random):
        car = r.choice(ZH_CARRIERS)
        h = r.choice(["10086", "10010", "10000"])
        amt = r.randint(1000, 3000)
        t = f"【{car}】话费账单提醒：您上月合计消费{amt}元，话费余额充足，详询{h}。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=car), None

    def f05(r: random.Random):
        car = r.choice(ZH_CARRIERS)
        pid = f"25JT{_rand_digits(r, 4)}"
        ph = _rand_masked_phone(r)
        t = f"【{car}】号码{ph}已成功退订50GB畅享包（编号:{pid}），下月1日00:00生效。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=car), None

    def f06(r: random.Random):
        car = r.choice(ZH_CARRIERS)
        yr = _rand_year(r)
        h = r.choice(["10086", "10010", "10000"])
        t = f"【{car}】{yr}年12月账单已出炉，请登录APP查看或拨打{h}查询，拒收请回复R。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=car), None

    def f07(r: random.Random):
        car = r.choice(ZH_CARRIERS)
        ph = _rand_masked_phone(r)
        url = _rand_url(r, True)
        t = f"【{car}】尊敬的{ph}用户，您的宽带到期提醒：请于12月31日前续费，链接：{url}"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=car), None

    def f08(r: random.Random):
        car = r.choice(ZH_CARRIERS)
        mins = r.randint(1000, 3000)
        t = f"【{car}】本月语音通话剩余{mins}分钟，国内流量剩余30GB，祝您生活愉快。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=car), None

    def f09(r: random.Random):
        car = r.choice(ZH_CARRIERS)
        pid = f"26DX{_rand_digits(r, 4)}"
        t = f"【{car}】到期提醒：您的国际漫游流量日包（编号：{pid}）将于明日18时00分自动关闭。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=car), None

    def f10(r: random.Random):
        car = r.choice(ZH_CARRIERS)
        h = r.choice(["10086", "10010", "10000"])
        url = _rand_url(r, False)
        t = f"【{car}】话费权益月报已送达，点击 {url} 免费领取10GB流量，客服{h}。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=car), None

    return [
        (f"neg_telecom_f{i:02d}", fn)
        for i, fn in enumerate([f01, f02, f03, f04, f05, f06, f07, f08, f09, f10], 1)
    ]


def _neg_antifraud_families() -> List[Tuple[str, TemplateFn]]:
    def f01(r: random.Random):
        t = "【反诈中心】如有疑问请及时拨打110或96110。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="反诈中心"), None

    def f02(r: random.Random):
        # Extra-hard negative: contains "验证码" + hotline + year!
        yr = _rand_year(r)
        t = f"【国家反诈中心】{yr}年电信诈骗高发，切勿向陌生人透露短信验证码，请牢记三不一多，报警请拨打96110。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="国家反诈中心"), None

    def f03(r: random.Random):
        # Extra-hard negative: contains "验证码" + amount + hotline!
        amt = _rand_amount(r)
        t = f"【工信部反诈中心】警惕冒充客服索要验证码，凡涉及转账超{amt}元请立即致电110或96110核实。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="工信部反诈中心"), None

    def f04(r: random.Random):
        yr = _rand_year(r)
        t = f"【国家反诈中心】{yr}反诈宣传周：不轻信、不透露、不转账、多核实，反诈专线96110全天候守护。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="国家反诈中心"), None

    def f05(r: random.Random):
        # Extra-hard negative: contains "动态密码" + hotline + masked phone
        ph = _rand_masked_phone(r)
        t = f"【公安反诈提醒】尊敬的{ph}市民，凡索要银行卡动态密码均为诈骗，请立即拨打96110或110！"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="反诈提醒"), None

    def f06(r: random.Random):
        url = _rand_url(r, True)
        t = f"【工信部反诈中心】请勿点击不明短链接，核实官方渠道见 {url} ，遇骗请拨打96110。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="工信部反诈中心"), None

    def f07(r: random.Random):
        b = r.choice(ZH_BANKS)
        h = r.choice(ZH_HOTLINES[:7])
        t = f"【{b}】反诈提示：我行工作人员绝不会向您索要短信验证码或支付密码，详询{h}或96110。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), None

    def f08(r: random.Random):
        amt = _rand_amount(r)
        t = f"【国家反诈中心】近期刷单返利骗局频发，切勿轻信满{amt}元高额返现，牢记三不一多，求助110。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="国家反诈中心"), None

    def f09(r: random.Random):
        yr = _rand_year(r)
        t = f"【反诈中心】{yr}年春季安全提示：陌生来电要求共享屏幕或提供验证码请直接挂断，咨询96110。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="反诈中心"), None

    def f10(r: random.Random):
        t = "【工信部反诈中心】请安装国家反诈中心APP，遇到可疑号码及时拨打12321或96110举报。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="工信部反诈中心"), None

    def f11(r: random.Random):
        # Extra-hard anti-fraud: mentions 验证码 + non-whitelisted 8-digit 400 number
        hot = f"4008{_rand_digits(r, 4)}"
        t = f"【国家反诈中心】警惕冒充客服索要验证码，若接到{hot}等陌生来电要求转账请牢记三不一多。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="国家反诈中心"), None

    def f12(r: random.Random):
        # Extra-hard bank transaction notice with anti-phishing footer mentioning 验证码!
        b = r.choice(ZH_BANKS)
        ref = _rand_digits(r, 6)
        t = f"【{b}】您的电子回单参考号{ref}已生成，消费金额已入账。安全提示：我行绝不会向您索要短信验证码，切勿泄露。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=b), None

    def f13(r: random.Random):
        # Extra-hard anti-fraud: mentions 动态密码 + non-whitelisted 8-digit hotline
        hot = f"4009{_rand_digits(r, 4)}"
        t = f"【工信部反诈中心】近期假冒公检法索要动态密码案件高发，遇{hot}来电请直接挂断，牢记三不一多。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="工信部反诈中心"), None

    def f14(r: random.Random):
        # Extra-hard anti-fraud: mentions 验证码 + 7-digit scam short number
        scam_num = f"880{_rand_digits(r, 4)}"
        t = f"【国家反诈中心】任何要求共享屏幕或提供验证码的均为诈骗，请勿回拨{scam_num}等境外号码，报警96110。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="国家反诈中心"), None

    return [
        (f"neg_antifraud_f{i:02d}", fn)
        for i, fn in enumerate([f01, f02, f03, f04, f05, f06, f07, f08, f09, f10, f11, f12, f13, f14], 1)
    ]


def _neg_order_employee_ids_families() -> List[Tuple[str, TemplateFn]]:
    def f01(r: random.Random):
        emp = f"KDH{_rand_digits(r, 4)}Q"
        t = f"【内部通知】工号{emp}已提交2026年度报销单，请主管及时审批。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="内部通知"), None

    def f02(r: random.Random):
        oid = _rand_digits(r, 6)
        amt = _rand_amount(r)
        url = _rand_url(r, True)
        t = f"Your {r.choice(EN_RETAILERS)} order #{oid} has shipped! Total: ${amt}. Track at {url}"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="Shop"), None

    def f03(r: random.Random):
        oid = _rand_digits(r, 7)
        t = f"【晨光商城】您的订单号{oid}已发货，预计12月25日送达。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="晨光商城"), None

    def f04(r: random.Random):
        inv = _rand_digits(r, 6)
        amt = _rand_amount(r)
        svc = r.choice(EN_SERVICES)
        body = f"Invoice #{inv} for USD {amt} has been paid. Thank you for using {svc}. Receipt attached."
        return MessageInput(_pick_email_pkg(r), title=f"Receipt from {svc}", big_text=body, sender=svc), None

    def f05(r: random.Random):
        trk = _rand_alnum(r, 7)
        ret = r.choice(EN_RETAILERS)
        body = f"Your shipment is on the way! Tracking: {trk}. Delivered by Friday."
        return MessageInput(_pick_email_pkg(r), title="Shipment update", big_text=body, sender=ret), None

    def f06(r: random.Random):
        code = f"25SN{_rand_digits(r, 4)}"
        app = r.choice(ZH_APPS)
        t = f"【{app}】工单编号：{code} 已处理完成，请对本次服务进行评价。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=app), None

    def f07(r: random.Random):
        room = r.randint(1001, 3820)
        bldg = r.randint(100, 999)
        t = f"【酒店预订】您已成功预订星辰酒店，地址：建设路{bldg}号，房间号：Room {room}。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="酒店预订"), None

    def f08(r: random.Random):
        emp = f"EMP{_rand_digits(r, 4)}X"
        oid = _rand_digits(r, 6)
        t = f"【审批系统】单号 {oid} 由工号 {emp} 发起，金额¥2500，请登录OA处理。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="审批系统"), None

    def f09(r: random.Random):
        suite = r.randint(1000, 4999)
        zipc = _rand_zip(r)
        body = f"Visit our new office at 500 Tech Way, Suite {suite}, Austin, TX, zip {zipc}."
        return MessageInput(_pick_email_pkg(r), title="Office relocation notice", big_text=body, sender="AcmeCorp"), None

    def f10(r: random.Random):
        oid = _rand_digits(r, 6)
        ret = r.choice(EN_RETAILERS)
        body = f"Order {oid} confirmation: Your items have been delivered. View your receipt online."
        return MessageInput(_pick_email_pkg(r), title=f"Delivered: Order #{oid}", big_text=body, sender=ret), None

    return [
        (f"neg_ids_f{i:02d}", fn)
        for i, fn in enumerate([f01, f02, f03, f04, f05, f06, f07, f08, f09, f10], 1)
    ]


def _neg_en_ja_receipts_newsletters_families() -> List[Tuple[str, TemplateFn]]:
    def f01(r: random.Random):
        pr = r.randint(1000, 99999)
        sha = _rand_alnum(r, 7).lower()
        body = f"Merged pull request #{pr} (commit {sha}). Unsubscribe from thread notifications at {_rand_url(r, True)}."
        return MessageInput(_pick_email_pkg(r), title=f"[repo] Fix parser (#{pr})", big_text=body, sender="GitHub"), None

    def f02(r: random.Random):
        yr = _rand_year(r)
        amt = _rand_amount(r)
        body = f"Thanks for riding with us on {_rand_date_iso(r)}! Total receipt: ${amt}.\n© {yr} MetroRide. Unsubscribe."
        return MessageInput(_pick_email_pkg(r), title="Your Friday trip receipt", big_text=body, sender="MetroRide"), None

    def f03(r: random.Random):
        yr = _rand_year(r)
        svc = r.choice(JA_SERVICES)
        oid = _rand_digits(r, 6)
        body = f"ご注文ありがとうございます。注文番号: order {oid} の商品を発送いたしました。© {yr} {svc}"
        return MessageInput(_pick_email_pkg(r), title="商品発送のお知らせ", big_text=body, sender=svc), None

    def f04(r: random.Random):
        yr = _rand_year(r)
        room = r.randint(1001, 4500)
        body = f"Calendar reminder: Q4 Architecture Review at 14:30 in Room {room}. Copyright {yr} AcmeCorp."
        return MessageInput(_pick_email_pkg(r), title="Reminder: Q4 Review", big_text=body, sender="Calendar"), None

    def f05(r: random.Random):
        yr = _rand_year(r)
        svc = r.choice(EN_SERVICES)
        url = _rand_url(r, True)
        body = f"Monthly Engineering Digest ({yr}): Top 10 performance wins. Read more at {url}\nClick here to unsubscribe."
        return MessageInput(_pick_email_pkg(r), title=f"{svc} Weekly Digest", big_text=body, sender=svc), None

    def f06(r: random.Random):
        svc = r.choice(JA_SERVICES)
        yen = r.choice(["1980", "3500", "4980", "12800"])
        yr = _rand_year(r)
        body = f"{svc}ご利用明細：{yr}年12月のご請求金額は {yen}円 です。詳細はマイページをご確認ください。"
        return MessageInput(_pick_email_pkg(r), title="ご利用明細のお知らせ", big_text=body, sender=svc), None

    def f07(r: random.Random):
        ext = r.randint(1000, 9999)
        body = f"Hi Alex, please call me back at tel: 555-0199 ext. {ext} before 16:00 regarding the invoice."
        return MessageInput(_pick_email_pkg(r), title="Quick follow up", big_text=body, sender="Colleague"), None

    def f08(r: random.Random):
        svc = r.choice(EN_SERVICES)
        ver = f"v{r.randint(1, 9)}.{r.randint(10, 99)}"
        yr = _rand_year(r)
        body = f"{svc} {ver} is now available! Release notes for {yr} are live at {_rand_url(r, True)}. Unsubscribe."
        return MessageInput(_pick_email_pkg(r), title=f"{svc} Release Notes", big_text=body, sender=svc), None

    def f09(r: random.Random):
        svc = r.choice(JA_SERVICES)
        url = _rand_url(r, True)
        pts = r.randint(1000, 9999)
        body = f"【{svc}】ポイント失効のお知らせ：保有ポイント{pts}ptが12月31日に失効します。詳細: {url}"
        return MessageInput(_pick_email_pkg(r), title="ポイント有効期限のお知らせ", big_text=body, sender=svc), None

    def f10(r: random.Random):
        oid = _rand_digits(r, 6)
        amt = _rand_amount(r)
        body = f"Your shipment for order #{oid} was delivered at 15:42. Total paid: ${amt}. Receipt # {oid}."
        return MessageInput(_pick_email_pkg(r), title="Package delivered", big_text=body, sender="PacificDirect"), None

    def f11(r: random.Random):
        # Extra-hard receipt email with anti-phishing disclaimer mentioning verification code!
        ref = _rand_digits(r, 6)
        ret = r.choice(EN_RETAILERS)
        body = (
            f"Thank you for shopping at {ret}! Reference {ref} has been delivered and your receipt is ready.\n"
            f"Security reminder: our support team will never ask for your verification code. Unsubscribe."
        )
        return MessageInput(_pick_email_pkg(r), title=f"{ret} delivery confirmation", big_text=body, sender=ret), None

    def f12(r: random.Random):
        # Split 6-digit part number in a shipping email (no OTP context)
        part = f"{r.randint(100, 999)}-{r.randint(100, 999)}"
        ret = r.choice(EN_RETAILERS)
        body = f"Item part {part} is back in stock and ready for shipment. Click {_rand_url(r, True)} to view. Unsubscribe."
        return MessageInput(_pick_email_pkg(r), title="Back in stock alert", big_text=body, sender=ret), None

    def f13(r: random.Random):
        # ALL-CAPS security/expired-code alert with no actual OTP token
        brand = r.choice(["ACMEHQ", "KESTREL", "NORTHST", "BLUEJAY"])
        body = f"URGENT: YOUR {brand} SECURITY CODE HAS EXPIRED. PLEASE REQUEST A NEW ONE."
        return MessageInput(_pick_email_pkg(r), title="ACTION REQUIRED: VERIFY YOUR ACCOUNT", big_text=body, sender=brand), None

    def f14(r: random.Random):
        # Brand name in ALL CAPS right before "verification code" + expired notice
        brand = r.choice(["ACMEHQ", "KESTREL", "QDRANT", "WORKOS"])
        body = f"Your {brand} verification code has expired. If you didn't request this, ignore this email."
        return MessageInput(_pick_email_pkg(r), title=f"{brand}: Security Notice", big_text=body, sender=brand), None

    return [
        (f"neg_en_ja_mail_f{i:02d}", fn)
        for i, fn in enumerate([f01, f02, f03, f04, f05, f06, f07, f08, f09, f10, f11, f12, f13, f14], 1)
    ]


def _neg_misc_service_families() -> List[Tuple[str, TemplateFn]]:
    def f01(r: random.Random):
        train = f"G{r.randint(1001, 9999)}"
        t = f"【铁路出行】您购买的12月24日{train}次列车10:15发车，请提前30分钟检票，咨询12306。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="铁路出行"), None

    def f02(r: random.Random):
        flt = f"CA{r.randint(1001, 9999)}"
        t = f"【海鸥票务】航班{flt}将于18:40起飞，登机口25号，请提前办理值机。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="海鸥票务"), None

    def f03(r: random.Random):
        yr = _rand_year(r)
        fee = r.randint(1000, 5000)
        t = f"【物业通知】{yr}年冬季供暖费{fee}元已开始缴纳，请于12月30日前完成缴费。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="物业通知"), None

    def f04(r: random.Random):
        h = r.choice(["12345", "12315", "95511"])
        num = r.randint(1000, 9999)
        t = f"【政务服务】您预约的{num}号窗口业务已受理，如有疑问请致电{h}。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="政务服务"), None

    def f05(r: random.Random):
        ph = _rand_masked_phone(r)
        yr = _rand_year(r)
        t = f"【云端生活】尊敬的{ph}会员，您的{yr}年体检报告已出具，请前往医院官网查询。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="云端生活"), None

    def f06(r: random.Random):
        plate = f"京A{r.randint(10000, 99999)}"
        t = f"【停车服务】车牌{plate}于14:20驶入地下2层车库，首小时免费。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="停车服务"), None

    def f07(r: random.Random):
        amt = _rand_amount(r)
        h = r.choice(ZH_HOTLINES[:7])
        t = f"【安泰保险】您的保单续保成功，保费{amt}元已扣款，保期1年，客服{h}。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="安泰保险"), None

    def f08(r: random.Random):
        seat = r.randint(1000, 9999)
        t = f"【电影票务】您已成功出票，场次20:00，取票机编号{seat}，请提前15分钟入场。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="电影票务"), None

    def f09(r: random.Random):
        kwh = r.randint(1000, 3500)
        t = f"【电网服务】您上月用电量{kwh}度，电费账单已生成，余额充足无需充值。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender="电网服务"), None

    def f10(r: random.Random):
        app = r.choice(ZH_APPS)
        yr = _rand_year(r)
        t = f"【{app}】系统维护通知：将于{yr}-12-26 02:00进行例行升级，预计耗时60分钟。"
        return MessageInput(_pick_sms_pkg(r), text=t, sender=app), None

    return [
        (f"neg_misc_f{i:02d}", fn)
        for i, fn in enumerate([f01, f02, f03, f04, f05, f06, f07, f08, f09, f10], 1)
    ]


# ===========================================================================
# Category registry & stratified template-family splitting
# ===========================================================================

CATEGORY_SPECS: List[Tuple[str, bool, str, int, Callable[[], List[Tuple[str, TemplateFn]]]]] = [
    # (category_name, is_positive, language, target_count, family_builder)
    ("pos_zh_sms_bank", True, "zh", 560, _pos_zh_sms_bank_families),
    ("pos_zh_sms_app", True, "zh", 560, _pos_zh_sms_app_families),
    ("pos_zh_sms_reply_confirm", True, "zh", 360, _pos_zh_sms_reply_confirm_families),
    ("pos_zh_email", True, "zh", 420, _pos_zh_email_families),
    ("pos_en_email_numeric", True, "en", 560, _pos_en_email_numeric_families),
    ("pos_en_email_alnum", True, "en", 360, _pos_en_email_alnum_families),
    ("pos_en_email_alpha", True, "en", 360, _pos_en_email_alpha_families),
    ("pos_en_sms", True, "en", 380, _pos_en_sms_families),
    ("pos_ja_otp", True, "ja", 360, _pos_ja_otp_families),
    ("pos_mixed_bilingual", True, "mixed", 340, _pos_mixed_bilingual_families),
    # Hard negatives (total 4,260 -> balanced 50/50 with 4,260 positives!)
    ("neg_express_pickup", False, "zh", 540, _neg_express_pickup_families),
    ("neg_short_links_promo", False, "zh", 720, _neg_short_links_promo_families),
    ("neg_bank_card_txn", False, "zh", 500, _neg_bank_card_txn_families),
    ("neg_telecom_bills", False, "zh", 500, _neg_telecom_bills_families),
    ("neg_antifraud", False, "zh", 500, _neg_antifraud_families),
    ("neg_order_employee_ids", False, "mixed", 480, _neg_order_employee_ids_families),
    ("neg_en_ja_receipts_newsletters", False, "mixed", 620, _neg_en_ja_receipts_newsletters_families),
    ("neg_misc_service", False, "zh", 400, _neg_misc_service_families),
]


def _assign_family_splits(
    families: Sequence[Tuple[str, TemplateFn]],
    rng: random.Random,
) -> Dict[str, List[Tuple[str, TemplateFn]]]:
    """Deterministically partition template families into disjoint train/val/test sets."""
    shuffled = list(families)
    rng.shuffle(shuffled)
    n = len(shuffled)
    # Guarantee at least 2 families in val and 2-3 families in test per category
    n_test = max(2, round(n * 0.22))
    n_val = max(2, round(n * 0.16))
    n_train = n - n_val - n_test
    assert n_train >= 4, f"Too few template families ({n}) to split cleanly"
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def generate_dataset(seed: int = 42) -> List[DatasetRecord]:
    """Generate the full stratified dataset with strict template-family separation."""
    rng = random.Random(seed)
    records: List[DatasetRecord] = []
    rec_counter = 0

    split_ratios = (("train", 0.65), ("val", 0.15), ("test", 0.20))

    for category, is_positive, language, target_count, builder in CATEGORY_SPECS:
        families = builder()
        family_splits = _assign_family_splits(families, rng)

        for split_name, ratio in split_ratios:
            split_count = int(round(target_count * ratio))
            fams = family_splits[split_name]
            for i in range(split_count):
                fam_id, fam_fn = fams[i % len(fams)]
                msg, expected = fam_fn(rng)
                source = "email" if msg.is_email_source else "sms"
                rec_counter += 1
                records.append(
                    DatasetRecord(
                        record_id=f"{split_name}_{rec_counter:05d}",
                        split=split_name,
                        category=category,
                        template_family=fam_id,
                        language=language,
                        source=source,
                        is_positive=is_positive,
                        expected_code=expected,
                        message=msg,
                    )
                )

    rng.shuffle(records)
    return records


def summarize_dataset(records: Sequence[DatasetRecord]) -> Dict[str, object]:
    by_split: Dict[str, Dict[str, int]] = {"train": {}, "val": {}, "test": {}}
    families_by_split: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    pos_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    neg_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}

    for rec in records:
        by_split[rec.split][rec.category] = by_split[rec.split].get(rec.category, 0) + 1
        families_by_split[rec.split].add(rec.template_family)
        if rec.is_positive:
            pos_counts[rec.split] += 1
        else:
            neg_counts[rec.split] += 1

    train_val_overlap = sorted(families_by_split["train"] & families_by_split["val"])
    train_test_overlap = sorted(families_by_split["train"] & families_by_split["test"])
    val_test_overlap = sorted(families_by_split["val"] & families_by_split["test"])

    return {
        "total_messages": len(records),
        "splits": {
            s: {
                "total": pos_counts[s] + neg_counts[s],
                "positives": pos_counts[s],
                "negatives": neg_counts[s],
                "unique_template_families": len(families_by_split[s]),
                "by_category": dict(sorted(by_split[s].items())),
            }
            for s in ("train", "val", "test")
        },
        "template_family_leakage": {
            "train_val_overlap": train_val_overlap,
            "train_test_overlap": train_test_overlap,
            "val_test_overlap": val_test_overlap,
            "zero_leakage": not (train_val_overlap or train_test_overlap or val_test_overlap),
        },
    }


def main() -> None:
    records = generate_dataset(seed=42)
    summary = summarize_dataset(records)
    out_dir = Path(__file__).resolve().parent / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "dataset_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Generated {summary['total_messages']} messages -> {out_path}")
    for split_name, info in summary["splits"].items():  # type: ignore[union-attr]
        print(
            f"  {split_name:5s}: total={info['total']} "
            f"(pos={info['positives']}, neg={info['negatives']}, "
            f"families={info['unique_template_families']})"
        )
    print(f"  zero_leakage={summary['template_family_leakage']['zero_leakage']}")


if __name__ == "__main__":
    main()
