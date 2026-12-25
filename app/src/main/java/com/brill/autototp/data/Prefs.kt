package com.brill.autototp.data

import android.content.Context

data class HistoryItem(
    val timestampMs: Long,
    val code: String,
    val sender: String,
    val packageName: String,
    val confidence: Float
)

class Prefs(context: Context) {
    private val sp = context.getSharedPreferences("auto_totp_prefs", Context.MODE_PRIVATE)

    var monitorGmail: Boolean
        get() = sp.getBoolean(KEY_MONITOR_GMAIL, true)
        set(value) = sp.edit().putBoolean(KEY_MONITOR_GMAIL, value).apply()

    var monitorSms: Boolean
        get() = sp.getBoolean(KEY_MONITOR_SMS, true)
        set(value) = sp.edit().putBoolean(KEY_MONITOR_SMS, value).apply()

    var autoCopyClipboard: Boolean
        get() = sp.getBoolean(KEY_AUTO_COPY, true)
        set(value) = sp.edit().putBoolean(KEY_AUTO_COPY, value).apply()

    var autoDismissSourceNotification: Boolean
        get() = sp.getBoolean(KEY_AUTO_DISMISS_SOURCE, true)
        set(value) = sp.edit().putBoolean(KEY_AUTO_DISMISS_SOURCE, value).apply()

    var autoMarkAsRead: Boolean
        get() = sp.getBoolean(KEY_AUTO_MARK_AS_READ, true)
        set(value) = sp.edit().putBoolean(KEY_AUTO_MARK_AS_READ, value).apply()

    var showLiveCapsule: Boolean
        get() = sp.getBoolean(KEY_SHOW_CAPSULE, true)
        set(value) = sp.edit().putBoolean(KEY_SHOW_CAPSULE, value).apply()

    var oobeCompleted: Boolean
        get() = sp.getBoolean(KEY_OOBE_COMPLETED, false)
        set(value) = sp.edit().putBoolean(KEY_OOBE_COMPLETED, value).apply()

    var capsuleTimeoutSeconds: Int
        get() = sp.getInt(KEY_CAPSULE_TIMEOUT_SEC, 12)
        set(value) = sp.edit().putInt(KEY_CAPSULE_TIMEOUT_SEC, value.coerceIn(3, 60)).apply()

    var clipboardClearSeconds: Int
        get() = sp.getInt(KEY_CLIPBOARD_CLEAR_SEC, 60)
        set(value) = sp.edit().putInt(KEY_CLIPBOARD_CLEAR_SEC, value.coerceIn(0, 300)).apply()

    fun addHistory(item: HistoryItem) {
        val existing = getHistory().toMutableList()
        existing.add(0, item)
        val trimmed = existing.take(20)
        val serialized = trimmed.joinToString("\n") {
            "${it.timestampMs}|${sanitize(it.code)}|${sanitize(it.sender)}|${sanitize(it.packageName)}|${it.confidence}"
        }
        sp.edit().putString(KEY_HISTORY, serialized).apply()
    }

    fun getHistory(): List<HistoryItem> {
        val raw = sp.getString(KEY_HISTORY, "").orEmpty()
        if (raw.isBlank()) return emptyList()
        return raw.lineSequence().mapNotNull { line ->
            val parts = line.split("|")
            if (parts.size < 5) return@mapNotNull null
            val ts = parts[0].toLongOrNull() ?: return@mapNotNull null
            val conf = parts[4].toFloatOrNull() ?: 0f
            HistoryItem(ts, parts[1], parts[2], parts[3], conf)
        }.toList()
    }

    fun clearHistory() {
        sp.edit().remove(KEY_HISTORY).apply()
    }

    private fun sanitize(s: String): String = s.replace("|", " ").replace("\n", " ").trim()

    companion object {
        const val PKG_GMAIL = "com.google.android.gm"
        const val PKG_GOOGLE_MESSAGES = "com.google.android.apps.messaging"

        private const val KEY_MONITOR_GMAIL = "monitor_gmail"
        private const val KEY_MONITOR_SMS = "monitor_sms"
        private const val KEY_AUTO_COPY = "auto_copy"
        private const val KEY_AUTO_DISMISS_SOURCE = "auto_dismiss_source"
        private const val KEY_AUTO_MARK_AS_READ = "auto_mark_as_read"
        private const val KEY_SHOW_CAPSULE = "show_capsule"
        private const val KEY_OOBE_COMPLETED = "oobe_completed"
        private const val KEY_CAPSULE_TIMEOUT_SEC = "capsule_timeout_sec"
        private const val KEY_CLIPBOARD_CLEAR_SEC = "clipboard_clear_sec"
        private const val KEY_HISTORY = "history_items"
    }
}
