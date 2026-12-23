package com.brill.autototp.capsule

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.widget.Toast
import com.brill.autototp.AutoTotpApp

class CapsuleActionReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent?) {
        val app = context.applicationContext as? AutoTotpApp ?: return
        when (intent?.action) {
            ACTION_COPY_CODE -> {
                val code = intent.getStringExtra(EXTRA_CODE).orEmpty()
                if (code.isNotBlank()) {
                    app.clipboardHelper.copyOtp(code, app.prefs.clipboardClearSeconds)
                    Toast.makeText(context, "已复制验证码 $code", Toast.LENGTH_SHORT).show()
                }
                app.capsuleManager.dismiss()
            }
            ACTION_DISMISS_CAPSULE -> {
                app.capsuleManager.dismiss()
            }
        }
    }

    companion object {
        const val ACTION_COPY_CODE = "com.brill.autototp.ACTION_COPY_CODE"
        const val ACTION_DISMISS_CAPSULE = "com.brill.autototp.ACTION_DISMISS_CAPSULE"
        const val EXTRA_CODE = "extra_code"
    }
}
