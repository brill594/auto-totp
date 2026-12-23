package com.brill.autototp.ui

import android.Manifest
import android.content.Intent
import android.os.Bundle
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.brill.autototp.AutoTotpApp
import com.brill.autototp.databinding.ActivityOnboardingBinding
import com.brill.autototp.xposed.XposedStatus

class OnboardingActivity : AppCompatActivity() {

    private lateinit var binding: ActivityOnboardingBinding
    private lateinit var app: AutoTotpApp
    private var requestedRuntimeNotifOnce = false
    private var manualReview = false

    private val notifPermLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (!granted && requestedRuntimeNotifOnce &&
            !shouldShowRequestPermissionRationale(Manifest.permission.POST_NOTIFICATIONS)
        ) {
            // Permission was permanently denied or blocked by system; open app notification settings.
            PermissionChecker.openAppNotificationSettings(this)
        }
        refreshPermissionUi()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        app = application as AutoTotpApp
        manualReview = intent.getBooleanExtra(EXTRA_MANUAL_REVIEW, false)
        binding = ActivityOnboardingBinding.inflate(layoutInflater)
        setContentView(binding.root)

        setupActions()
        refreshPermissionUi()
    }

    override fun onResume() {
        super.onResume()
        refreshPermissionUi()
    }

    private fun setupActions() {
        binding.btnGrantPostNotif.setOnClickListener {
            if (PermissionChecker.hasPostNotifications(this)) return@setOnClickListener
            requestedRuntimeNotifOnce = true
            notifPermLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
        }

        binding.btnGrantListener.setOnClickListener {
            PermissionChecker.openNotificationListenerSettings(this)
        }

        binding.btnGrantPromoted.setOnClickListener {
            PermissionChecker.openPromotedNotificationSettings(this)
        }

        binding.btnFinishOobe.setOnClickListener {
            val state = PermissionChecker.checkRequired(this)
            if (!state.allGranted) return@setOnClickListener
            app.prefs.oobeCompleted = true
            if (manualReview) {
                finish()
            } else {
                val mainIntent = Intent(this, MainActivity::class.java).apply {
                    addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                }
                startActivity(mainIntent)
                finish()
            }
        }
    }

    private fun refreshPermissionUi() {
        val state = PermissionChecker.checkRequired(this)

        binding.tvProgressBadge.text = if (state.allGranted) {
            "已完成 3 / 3 项必需授权"
        } else {
            "已完成 ${state.grantedCount} / 3 项必需授权"
        }

        // Step 1: POST_NOTIFICATIONS
        binding.tvPostNotifStatus.text = if (state.postNotifications) "✓ 已授权" else "○ 待授权"
        binding.btnGrantPostNotif.isEnabled = !state.postNotifications
        binding.btnGrantPostNotif.text = if (state.postNotifications) "已完成" else "立即授权"

        // Step 2: Notification Listener
        binding.tvListenerStatus.text = if (state.notificationListener) "✓ 已开启" else "○ 待开启"
        binding.btnGrantListener.isEnabled = !state.notificationListener
        binding.btnGrantListener.text = if (state.notificationListener) "已完成" else "去开启"

        // Step 3: Promoted Ongoing / Live Alert
        binding.tvPromotedStatus.text = if (state.promotedNotifications) "✓ 已开启" else "○ 待开启"
        binding.btnGrantPromoted.isEnabled = !state.promotedNotifications
        binding.btnGrantPromoted.text = if (state.promotedNotifications) "已完成" else "去开启"

        // Optional non-blocking Xposed tip
        val hasXposed = XposedStatus.isModuleActive()
        binding.tvXposedTipStatus.text = if (hasXposed) {
            "● 已激活（系统框架重启后自动生效，无需每次 adb 解除）"
        } else {
            "○ 未激活（非必需；若已通过 adb 解除脱敏可跳过，或在 Vector 中勾选系统框架后重启）"
        }

        // Bottom CTA
        binding.btnFinishOobe.isEnabled = state.allGranted
        binding.btnFinishOobe.text = when {
            state.allGranted && manualReview -> "返回主页"
            state.allGranted -> "开始使用"
            else -> "请先完成以上 3 项必需授权 (${state.grantedCount}/3)"
        }
    }

    companion object {
        const val EXTRA_MANUAL_REVIEW = "extra_manual_review"
    }
}
