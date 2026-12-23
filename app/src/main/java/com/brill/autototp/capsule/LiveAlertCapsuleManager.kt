package com.brill.autototp.capsule

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import com.brill.autototp.R
import com.brill.autototp.extractor.OtpResult

/**
 * Displays extracted OTPs directly in OxygenOS 16 / Android 16 native Live Alert capsule:
 * - Uses IMPORTANCE_DEFAULT (silent, no heads-up popup banner) so it sits quietly in the island pill.
 * - Zero action buttons (no Copy / Close buttons).
 * - Automatically cancels itself after timeoutSeconds so nothing lingers in the notification shade.
 */
class LiveAlertCapsuleManager(private val context: Context) {

    private val nm = context.getSystemService(NotificationManager::class.java)
    private val handler = Handler(Looper.getMainLooper())
    private var dismissRunnable: Runnable? = null

    fun canPostPromoted(): Boolean {
        if (nm == null) return false
        return if (Build.VERSION.SDK_INT >= 36) {
            nm.canPostPromotedNotifications()
        } else {
            false
        }
    }

    fun showOtpCapsule(result: OtpResult, timeoutSeconds: Int, copied: Boolean) {
        if (nm == null) return
        ensureChannel()
        cancelPendingDismiss()

        val totalSec = timeoutSeconds.coerceIn(5, 60)
        val notification = buildNotification(result, copied, totalSec)
        nm.notify(CAPSULE_NOTIFICATION_ID, notification)
        Log.i(TAG, "Posted native Live Alert pill code=${result.code} autoClose=${totalSec}s")

        val task = Runnable { dismiss() }
        dismissRunnable = task
        handler.postDelayed(task, totalSec * 1000L)
    }

    fun dismiss() {
        cancelPendingDismiss()
        nm?.cancel(CAPSULE_NOTIFICATION_ID)
        Log.i(TAG, "Auto-closed native Live Alert pill")
    }

    private fun cancelPendingDismiss() {
        dismissRunnable?.let { handler.removeCallbacks(it) }
        dismissRunnable = null
    }

    private fun ensureChannel() {
        val manager = nm ?: return
        // Clean up legacy IMPORTANCE_HIGH channel so Settings only shows the silent island channel.
        if (manager.getNotificationChannel(LEGACY_CHANNEL_ID) != null) {
            manager.deleteNotificationChannel(LEGACY_CHANNEL_ID)
        }
        if (manager.getNotificationChannel(CHANNEL_ID) != null) return
        val channel = NotificationChannel(
            CHANNEL_ID,
            "验证码灵动岛胶囊",
            NotificationManager.IMPORTANCE_DEFAULT
        ).apply {
            description = "仅在顶部原生灵动岛胶囊静默显示验证码，到时自动消失"
            setSound(null, null)
            enableVibration(false)
            setShowBadge(false)
        }
        manager.createNotificationChannel(channel)
    }

    private fun buildNotification(
        result: OtpResult,
        copied: Boolean,
        timeoutSec: Int
    ): Notification {
        // Tapping the capsule re-copies the code and immediately dismisses it.
        val tapIntent = Intent(context, CapsuleActionReceiver::class.java).apply {
            action = CapsuleActionReceiver.ACTION_COPY_CODE
            putExtra(CapsuleActionReceiver.EXTRA_CODE, result.code)
        }
        val tapPi = PendingIntent.getBroadcast(
            context,
            101,
            tapIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val statusSuffix = if (copied) "已复制" else "点击复制"
        val builder = Notification.Builder(context, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_otp_shield)
            .setContentTitle("${result.senderLabel} · ${result.code}")
            .setContentText("$statusSuffix（${timeoutSec}秒后自动消失）")
            .setContentIntent(tapPi)
            .setOngoing(true)
            .setAutoCancel(true)
            .setOnlyAlertOnce(true)
            .setTimeoutAfter((timeoutSec + 1) * 1000L)

        if (Build.VERSION.SDK_INT >= 36) {
            val extras = Bundle().apply {
                putBoolean("android.requestPromotedOngoing", true)
            }
            builder
                .addExtras(extras)
                .setShortCriticalText(result.code)
                .setStyle(
                    Notification.ProgressStyle()
                        .setProgress(100)
                        .setStyledByProgress(true)
                )
        }

        return builder.build()
    }

    companion object {
        private const val TAG = "AutoTotpCapsule"
        private const val LEGACY_CHANNEL_ID = "otp_live_capsule"
        const val CHANNEL_ID = "otp_live_capsule_quiet"
        const val CAPSULE_NOTIFICATION_ID = 202601
    }
}
