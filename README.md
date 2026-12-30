# AutoTOTP

面向 Android 16（SDK 36 / OxygenOS 16 等支持原生 Live Updates 的系统）的多语言短信与 Gmail 验证码自动提取工具。完全本地运行，**不声明 `INTERNET` 权限**。

## 核心特性

- **多语言验证码提取**：支持中文、英文、日文及中英混合的 Gmail 与 Google 短信通知，覆盖纯数字、分段 6 位（如 `291-847` / `739 204`）、`G-` 前缀、回复确认码、字母数字混合及纯大写英文字母验证码（如 Exa 的 6 位大写字母码）。
- **6.15 KB 轻量级离线 TinyMLP 模型**：两阶段提取流水线（Stage 1 噪声掩码 + 24 维特征召回，Stage 2 纯 Kotlin `24 -> 24 (ReLU) -> 1 (Sigmoid)` 推理），零原生 `.so` 依赖，异常时自动回退规则引擎。
- **原生静默灵动岛胶囊**：基于 Android 16 `Promoted Ongoing` + `ProgressStyle` 在顶部状态栏灵动岛静默显示验证码，使用静默通道（`IMPORTANCE_DEFAULT`，无声音、无震动、无横幅弹窗、无多余操作按钮），点击即复制并关闭，超时后自动清除不在通知栏残留。
- **自动复制与安全清理**：自动将验证码写入剪贴板并标记 `ClipDescription.EXTRA_IS_SENSITIVE`，支持定时自动清空剪贴板。
- **自动标记已读（可开关）**：提取验证码后自动触发原短信或 Gmail 通知的已读操作（优先匹配 `SEMANTIC_ACTION_MARK_AS_READ`，并兼容中/英/日多语言按钮标题，严格排除回复、归档、删除、复制、未读等操作；对多封未读 Gmail 分组通知仅精准标记对应子邮件，不误标无关邮件）。
- **分组感知的源通知自动关闭**：提取成功后自动关闭原始短信或邮件通知（开启自动已读时先执行已读再延迟清理）；针对 Gmail 分组通知（`InboxStyle` / `FLAG_GROUP_SUMMARY`），仅在无其他未读子邮件时同时关闭汇总通知，避免误清无关未读邮件。
- **Android 16 敏感通知脱敏绕过（可选）**：内置 Xposed / Vector / LSPosed 模块，Hook `system_server` 中 `NotificationManagerService$NotificationListeners` 的 `isAppTrustedNotificationListenerService` 与 `isUidTrusted`，重启后持续生效；亦支持通过 `adb` 命令临时解除系统脱敏限制。
- **极简界面与首次引导（OOBE）**：首次启动引导完成 3 项必需权限授权，授权后主页仅保留功能开关与最近本地记录，诊断与模拟测试独立收纳在调试页面。

## 架构与离线 ML 评估

### 两阶段提取流水线

1. **Stage 1（`CandidateGenerator.kt` / `ml/featurizer.py`）**：对 URL、短链、邮箱、日期时间、脱敏手机号、三段式快递取件码及超长数字进行等长掩码，召回候选验证码并提取固定 24 维特征（`v1_24f`）。
2. **Stage 2（`MlCandidateScorer.kt`）**：加载打包在 `assets/otp_scorer_model.json` 中的 TinyMLP 权重（6,297 字节），执行标准化 + ReLU + Sigmoid 前向推理（阈值 `0.55`），选取最高分候选并过滤硬负样本（取件码、银行卡尾号、客服热线、年份、金额、订单/工号、优惠券促销码、全大写提醒标题、营销账单、反诈提醒等）。

### 模型对比（Held-out Test Set，1,704 条未见模板消息）

数据集共 **8,520 条**合成多语言消息（正负样本各 4,260 条，覆盖 18 个类别、205 个独立模板族），按模板族严格切分（Train 5,538 / 126 族、Val 1,278 / 36 族、Test 1,704 / 43 族），**模板零泄漏（`zero_leakage = true`）**。

| 模型 | 体积 | 阈值 | Test Precision | Test Recall | Test F1 | 硬负样本 FPR | Python 单候选耗时 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Heuristic Baseline | — | 0.62 | 100.00% | 95.66% | 0.9778 | 0.00% (0/852) | — |
| Logistic Regression | 1.23 KB | 0.38 | 100.00% | 95.66% | 0.9778 | 0.00% (0/852) | 2.39 µs |
| GBDT | 31.41 KB | 0.32 | 100.00% | 96.13% | 0.9803 | 0.00% (0/852) | 23.49 µs |
| **TinyMLP（已选用）** | **6.15 KB** | **0.55** | **100.00%** | **100.00%** | **1.0000** | **0.00% (0/852)** | **25.96 µs** |

> 完整评估报告见 [`ml/artifacts/eval_report.json`](ml/artifacts/eval_report.json)。

## 仓库结构

```text
auto-totp/
├── app/
│   ├── build.gradle.kts
│   └── src/
│       ├── main/
│       │   ├── AndroidManifest.xml
│       │   ├── assets/
│       │   │   ├── otp_scorer_model.json        # 6.15 KB TinyMLP 权重
│       │   │   └── xposed_init                  # Xposed 入口声明
│       │   └── java/com/brill/autototp/
│       │       ├── AutoTotpApp.kt               # 模型加载与全局组件初始化
│       │       ├── capsule/                     # 原生灵动岛通知胶囊管理
│       │       ├── clipboard/                   # 敏感剪贴板写入与定时清理
│       │       ├── data/                        # 本地偏好与历史记录
│       │       ├── extractor/                   # Stage 1 召回 + Stage 2 TinyMLP/规则打分
│       │       ├── service/                     # 通知监听、自动标记已读、分组清理与提取流水线
│       │       ├── ui/                          # MainActivity / OnboardingActivity / DebugActivity
│       │       └── xposed/                      # Android 16 system_server 脱敏绕过 Hook
│       └── test/                                # 21 项 JVM 单元测试（提取、ML 数值一致性、自动已读、分组清理）
└── ml/
    ├── dataset_gen.py                           # 多语言合成数据集与防泄漏模板切分
    ├── featurizer.py                            # 与 Kotlin 严格一致的 24 维特征与推理实现
    ├── train.py                                 # 纯 Python 标准库训练与模型导出
    ├── test_pipeline.py                         # 17 项特征一致性、防泄漏与质量门禁测试
    └── artifacts/                               # 导出模型与评估报告
```

## 安装与使用

### 环境要求

- Android 14+（`minSdk = 34`）；原生灵动岛胶囊（`Promoted Ongoing`）需 **Android 16（API 36）**。

### 首次权限引导（OOBE）

安装并打开 AutoTOTP 后，按引导完成 3 项必需权限：

1. **通知发送权限**（`POST_NOTIFICATIONS`）
2. **通知监听服务**（系统通知使用权中开启 AutoTOTP）
3. **原生灵动岛权限**（系统通知设置中允许实时活动 / Promoted Notifications）

### Android 16 敏感验证码脱敏绕过（二选一）

Android 15/16 默认会对非系统通知监听服务隐藏包含 OTP 的敏感通知内容，可通过以下任一方式解除：

- **方式 A（推荐，重启后持续生效）**：在 Vector / LSPosed 中启用 AutoTOTP 模块，保持作用域为 **系统框架（`android`）** 并重启设备。
- **方式 B（免模块，重启可能恢复）**：通过 ADB 执行：
  ```bash
  adb shell cmd notification redact_otp_from_untrusted_listeners false
  ```

## 构建与测试

### Android 应用

运行 JVM 单元测试（21 项）与 Debug 构建：

```bash
gradle testDebugUnitTest assembleDebug
```

通过 ADB 仅安装到主用户（避免写入工作空间/分身用户）：

```bash
adb install --user 0 -r app/build/outputs/apk/release/app-release.apk
```

构建签名 Release APK：在根目录未跟踪的 `local.properties`（或环境变量）中配置以下字段：

```properties
RELEASE_STORE_FILE=/path/to/your.jks
RELEASE_STORE_PASSWORD=...
RELEASE_KEY_ALIAS=...
RELEASE_KEY_PASSWORD=...
```

然后执行：

```bash
gradle testDebugUnitTest assembleRelease
```

### 离线 ML 训练与验证（纯 Python 3 标准库，零第三方依赖）

```bash
python3 ml/train.py
python3 ml/test_pipeline.py -v
```
