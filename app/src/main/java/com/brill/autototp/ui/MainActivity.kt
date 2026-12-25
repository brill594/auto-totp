package com.brill.autototp.ui

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.brill.autototp.AutoTotpApp
import com.brill.autototp.data.Prefs
import com.brill.autototp.databinding.ActivityMainBinding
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
        applySafeSystemBarInsets(binding.contentRoot)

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

        binding.swAutoMarkRead.isChecked = prefs.autoMarkAsRead
        binding.swAutoMarkRead.setOnCheckedChangeListener { _, checked -> prefs.autoMarkAsRead = checked }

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

        binding.btnClearHistory.setOnClickListener {
            prefs.clearHistory()
            refreshHistory()
        }

        binding.btnOpenDebug.setOnClickListener {
            startActivity(Intent(this, DebugActivity::class.java))
        }

        binding.btnOpenOobe.setOnClickListener {
            val intent = Intent(this, OnboardingActivity::class.java).apply {
                putExtra(OnboardingActivity.EXTRA_MANUAL_REVIEW, true)
            }
            startActivity(intent)
        }
    }

    private fun updateTimeoutLabel(sec: Int) {
        binding.tvCapsuleTimeoutLabel.text = "胶囊显示时长：$sec 秒"
    }

    private fun updateClipClearLabel(sec: Int) {
        binding.tvClipClearLabel.text = if (sec == 0) {
            "剪贴板自动清空：关闭"
        } else {
            "剪贴板自动清空：$sec 秒"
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
            "${fmt.format(Date(item.timestampMs))}  [$src]  ${item.code}  (${item.sender}, ${(item.confidence * 100).toInt()}%)"
        }
    }
}
