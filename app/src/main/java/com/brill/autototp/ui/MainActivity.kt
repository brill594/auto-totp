package com.brill.autototp.ui

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.Bundle
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.brill.autototp.AutoTotpApp
import com.brill.autototp.data.Prefs
import com.brill.autototp.databinding.ActivityMainBinding
import com.brill.autototp.extractor.MessageInput
import com.brill.autototp.service.OtpActionPipeline
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var app: AutoTotpApp
    private var receiverRegistered = false

    private val historyReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            refreshHistory()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        app = application as AutoTotpApp

        if (redirectToOnboardingIfNeeded()) {
            return
        }

        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        setupHeader()
        setupControls()
        refreshHistory()
    }

    override fun onStart() {
        super.onStart()
        if (!::binding.isInitialized) return
        ContextCompat.registerReceiver(
            this,
            historyReceiver,
            IntentFilter(OtpActionPipeline.ACTION_HISTORY_UPDATED),
            ContextCompat.RECEIVER_NOT_EXPORTED
        )
        receiverRegistered = true
    }

    override fun onStop() {
        super.onStop()
        if (receiverRegistered) {
            unregisterReceiver(historyReceiver)
            receiverRegistered = false
        }
    }

    override fun onResume() {
        super.onResume()
        if (redirectToOnboardingIfNeeded()) {
            return
        }
        if (::binding.isInitialized) {
            refreshHistory()
        }
    }

    /**
     * Ensures the 3 required permissions are granted before showing the clean home screen.
     * Existing installs with all 3 permissions already granted auto-complete OOBE transparently.
     */
    private fun redirectToOnboardingIfNeeded(): Boolean {
        val permState = PermissionChecker.checkRequired(this)
        if (permState.allGranted) {
            if (!app.prefs.oobeCompleted) {
                app.prefs.oobeCompleted = true
            }
            return false
        }
        startActivity(Intent(this, OnboardingActivity::class.java))
        finish()
        return true
    }

    private fun setupHeader() {
        val engineTag = if (app.isMlScorerActive) "TinyMLP (6KB)" else "Heuristic"
        binding.tvSubtitle.text = "纯离线 · $engineTag · 原生灵动岛"
    }

    private fun setupControls() {
        val prefs = app.prefs

        binding.swMonitorGmail.isChecked = prefs.monitorGmail
        binding.swMonitorGmail.setOnCheckedChangeListener { _, checked -> prefs.monitorGmail = checked }

        binding.swMonitorSms.isChecked = prefs.monitorSms
        binding.swMonitorSms.setOnCheckedChangeListener { _, checked -> prefs.monitorSms = checked }

        binding.swAutoCopy.isChecked = prefs.autoCopyClipboard
        binding.swAutoCopy.setOnCheckedChangeListener { _, checked -> prefs.autoCopyClipboard = checked }

        binding.swShowCapsule.isChecked = prefs.showLiveCapsule
        binding.swShowCapsule.setOnCheckedChangeListener { _, checked -> prefs.showLiveCapsule = checked }

        binding.swAutoDismissSource.isChecked = prefs.autoDismissSourceNotification
        binding.swAutoDismissSource.setOnCheckedChangeListener { _, checked ->
            prefs.autoDismissSourceNotification = checked
        }

        val timeoutSec = prefs.capsuleTimeoutSeconds.coerceIn(5, 30)
        binding.sliderCapsuleTimeout.value = ((timeoutSec + 2) / 5 * 5).coerceIn(5, 30).toFloat()
        updateTimeoutLabel(binding.sliderCapsuleTimeout.value.toInt())
        binding.sliderCapsuleTimeout.addOnChangeListener { _, value, _ ->
            val sec = value.toInt()
            prefs.capsuleTimeoutSeconds = sec
            updateTimeoutLabel(sec)
        }

        val clearSec = prefs.clipboardClearSeconds.coerceIn(0, 180)
        binding.sliderClipClear.value = (clearSec / 30 * 30).toFloat()
        updateClipClearLabel(binding.sliderClipClear.value.toInt())
        binding.sliderClipClear.addOnChangeListener { _, value, _ ->
            val sec = value.toInt()
            prefs.clipboardClearSeconds = sec
            updateClipClearLabel(sec)
        }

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

        binding.btnClearHistory.setOnClickListener {
            prefs.clearHistory()
            refreshHistory()
        }

        binding.btnOpenOobe.setOnClickListener {
            val intent = Intent(this, OnboardingActivity::class.java).apply {
                putExtra(OnboardingActivity.EXTRA_MANUAL_REVIEW, true)
            }
            startActivity(intent)
        }
    }

    private fun runSimulation(input: MessageInput) {
        val result = OtpActionPipeline.processMessage(this, input, bypassDedup = true)
        if (result == null) {
            Toast.makeText(this, "未提取到验证码", Toast.LENGTH_SHORT).show()
        } else {
            Toast.makeText(
                this,
                "已提取 ${result.code}（置信度 ${(result.confidence * 100).toInt()}%）",
                Toast.LENGTH_SHORT
            ).show()
        }
        refreshHistory()
    }

    private fun updateTimeoutLabel(sec: Int) {
        binding.tvCapsuleTimeoutLabel.text = "灵动岛胶囊悬浮时长：$sec 秒后自动消失"
    }

    private fun updateClipClearLabel(sec: Int) {
        binding.tvClipClearLabel.text = if (sec == 0) {
            "剪贴板自动清空：关闭"
        } else {
            "剪贴板自动清空：$sec 秒后自动清空"
        }
    }

    private fun refreshHistory() {
        val items = app.prefs.getHistory()
        if (items.isEmpty()) {
            binding.tvHistory.text = "暂无记录"
            return
        }
        val fmt = SimpleDateFormat("HH:mm:ss", Locale.getDefault())
        binding.tvHistory.text = items.joinToString("\n") { item ->
            val src = if (item.packageName == Prefs.PKG_GMAIL) "Gmail" else "SMS"
            "${fmt.format(Date(item.timestampMs))}  [${src}]  ${item.code}  (${item.sender}, ${(item.confidence * 100).toInt()}%)"
        }
    }
}
