package com.brill.autototp.service

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.util.Log
import com.brill.autototp.BuildConfig
import com.brill.autototp.extractor.MessageInput

/**
 * Debug-only receiver for adb end-to-end verification without touching user's real accounts.
 */
class DebugTestReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent?) {
        if (!BuildConfig.DEBUG) return
        if (intent?.action != "com.brill.autototp.DEBUG_SIMULATE") return

        val pkg = intent.getStringExtra("pkg") ?: "com.google.android.gm"
        val title = intent.getStringExtra("title").orEmpty()
        val text = intent.getStringExtra("text").orEmpty()
        val sender = intent.getStringExtra("sender").orEmpty()

        val result = OtpActionPipeline.processMessage(
            context,
            MessageInput(
                packageName = pkg,
                title = title,
                text = text,
                bigText = text,
                sender = sender
            ),
            bypassDedup = true
        )
        Log.i("AutoTotpDebug", "Simulated pkg=$pkg extracted=${result?.code} conf=${result?.confidence}")
    }
}
