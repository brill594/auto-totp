package com.brill.autototp.ui

import android.os.Bundle
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import com.brill.autototp.AutoTotpApp
import com.brill.autototp.data.Prefs
import com.brill.autototp.databinding.ActivityDebugBinding
import com.brill.autototp.extractor.MessageInput
import com.brill.autototp.service.OtpActionPipeline
import com.brill.autototp.xposed.XposedStatus

class DebugActivity : AppCompatActivity() {

    private lateinit var binding: ActivityDebugBinding
    private lateinit var app: AutoTotpApp

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        app = application as AutoTotpApp
        binding = ActivityDebugBinding.inflate(layoutInflater)
        setContentView(binding.root)
        applySafeSystemBarInsets(binding.contentRoot)

        setupBreadcrumb()
        setupActions()
        refreshDiagnostics()
    }

    override fun onResume() {
        super.onResume()
        refreshDiagnostics()
    }

    private fun setupBreadcrumb() {
        binding.tvBreadcrumbSettings.setOnClickListener {
            finish()
        }
    }

    private fun setupActions() {
        binding.btnTestZhMail.setOnClickListener {
            moveTaskToBack(true)
            binding.root.postDelayed({
                runSimulation(
                    MessageInput(
                        packageName = Prefs.PKG_GMAIL,
                        sender = "OpenAI",
                        title = "您的登录验证码",
                        bigText = "您好，您的一次性验证码为：648291，10分钟内有效，请勿泄露给他人。"
                    )
                )
            }, 400L)
        }

        binding.btnTestEnMail.setOnClickListener {
            moveTaskToBack(true)
            binding.root.postDelayed({
                runSimulation(
                    MessageInput(
                        packageName = Prefs.PKG_GMAIL,
                        sender = "GitHub",
                        title = "Your GitHub verification code",
                        bigText = "Enter code 592047 to finish signing in. This code expires in 15 minutes."
                    )
                )
            }, 400L)
        }

        binding.btnTestSms.setOnClickListener {
            moveTaskToBack(true)
            binding.root.postDelayed({
                runSimulation(
                    MessageInput(
                        packageName = Prefs.PKG_GOOGLE_MESSAGES,
                        sender = "招商银行",
                        title = "95555",
                        bigText = "【招商银行】验证码821533，您正在登录，如非本人操作请联系95555。"
                    )
                )
            }, 400L)
        }

        binding.btnDismissCapsule.setOnClickListener {
            app.capsuleManager.dismiss()
        }
    }

    private fun refreshDiagnostics() {
        val perms = PermissionChecker.checkRequired(this)
        val hasXposed = XposedStatus.isModuleActive()
        val engine = if (app.isMlScorerActive) "TinyMLP (6KB)" else "Heuristic"

        binding.tvDiagnostics.text = buildString {
            appendLine("识别引擎：$engine")
            appendLine("Vector / Xposed：${if (hasXposed) "已激活" else "未激活"}")
            appendLine("通知发送权限：${if (perms.postNotifications) "已授权" else "未授权"}")
            appendLine("通知监听服务：${if (perms.notificationListener) "已开启" else "未开启"}")
            append("原生灵动岛权限：${if (perms.promotedNotifications) "已开启" else "未开启"}")
        }
    }

    private fun runSimulation(input: MessageInput) {
        val result = OtpActionPipeline.processMessage(this, input, bypassDedup = true)
        if (result == null) {
            Toast.makeText(this, "未提取到验证码", Toast.LENGTH_SHORT).show()
        } else {
            Toast.makeText(
                this,
                "已提取 ${result.code}（${(result.confidence * 100).toInt()}%）",
                Toast.LENGTH_SHORT
            ).show()
        }
    }
}
