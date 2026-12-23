package com.brill.autototp.clipboard

import android.content.ClipData
import android.content.ClipDescription
import android.content.ClipboardManager
import android.content.Context
import android.os.Handler
import android.os.Looper
import android.os.PersistableBundle
import android.util.Log

class ClipboardHelper(private val context: Context) {
    private val mainHandler = Handler(Looper.getMainLooper())
    private var pendingClear: Runnable? = null

    fun copyOtp(code: String, clearAfterSeconds: Int) {
        mainHandler.post {
            val cm = context.getSystemService(ClipboardManager::class.java) ?: return@post
            val clip = ClipData.newPlainText("OTP", code).apply {
                description.extras = PersistableBundle().apply {
                    putBoolean(ClipDescription.EXTRA_IS_SENSITIVE, true)
                }
            }
            cm.setPrimaryClip(clip)
            Log.i(TAG, "Copied OTP to clipboard (clearAfter=${clearAfterSeconds}s)")

            pendingClear?.let { mainHandler.removeCallbacks(it) }
            pendingClear = null

            if (clearAfterSeconds > 0) {
                val task = Runnable {
                    try {
                        val current = cm.primaryClip?.takeIf { it.itemCount > 0 }
                            ?.getItemAt(0)?.text?.toString()
                        if (current == code) {
                            cm.clearPrimaryClip()
                            Log.i(TAG, "Auto-cleared OTP from clipboard")
                        }
                    } catch (t: Throwable) {
                        Log.w(TAG, "Clipboard auto-clear skipped: ${t.message}")
                    }
                }
                pendingClear = task
                mainHandler.postDelayed(task, clearAfterSeconds * 1000L)
            }
        }
    }

    companion object {
        private const val TAG = "AutoTotpClip"
    }
}
