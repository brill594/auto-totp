package com.brill.autototp.service

import android.content.Context
import android.content.Intent
import android.util.Log
import com.brill.autototp.AutoTotpApp
import com.brill.autototp.data.HistoryItem
import com.brill.autototp.extractor.MessageInput
import com.brill.autototp.extractor.OtpResult

object OtpActionPipeline {
    private const val TAG = "AutoTotpPipeline"
    const val ACTION_HISTORY_UPDATED = "com.brill.autototp.HISTORY_UPDATED"

    private var lastCode: String? = null
    private var lastHandledAtMs: Long = 0L

    @Synchronized
    fun processMessage(context: Context, input: MessageInput, bypassDedup: Boolean = false): OtpResult? {
        val app = context.applicationContext as? AutoTotpApp ?: return null
        val result = app.extractor.extract(input) ?: return null

        val now = System.currentTimeMillis()
        if (!bypassDedup && result.code == lastCode && (now - lastHandledAtMs) < 15_000L) {
            Log.d(TAG, "Skipped duplicate OTP within 15s: ${result.code}")
            return result
        }
        lastCode = result.code
        lastHandledAtMs = now

        val prefs = app.prefs
        var copied = false
        if (prefs.autoCopyClipboard) {
            app.clipboardHelper.copyOtp(result.code, prefs.clipboardClearSeconds)
            copied = true
        }

        if (prefs.showLiveCapsule) {
            app.capsuleManager.showOtpCapsule(result, prefs.capsuleTimeoutSeconds, copied)
        }

        prefs.addHistory(
            HistoryItem(
                timestampMs = now,
                code = result.code,
                sender = result.senderLabel,
                packageName = result.packageName,
                confidence = result.confidence
            )
        )

        context.sendBroadcast(Intent(ACTION_HISTORY_UPDATED).setPackage(context.packageName))
        Log.i(TAG, "Handled OTP=${result.code} conf=${"%.2f".format(result.confidence)} from=${result.packageName}")
        return result
    }
}
