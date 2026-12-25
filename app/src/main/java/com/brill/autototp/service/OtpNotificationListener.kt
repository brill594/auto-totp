package com.brill.autototp.service

import android.app.Notification
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.service.notification.NotificationListenerService
import android.service.notification.StatusBarNotification
import android.util.Log
import com.brill.autototp.AutoTotpApp
import com.brill.autototp.data.Prefs
import com.brill.autototp.extractor.MessageInput

internal data class ActiveNotifSnapshot(
    val key: String,
    val packageName: String,
    val groupKey: String?,
    val isGroupSummary: Boolean,
    val searchableText: String
)

internal object NotificationDismissPlanner {

    /**
     * Computes which notification keys should be cancelled when an OTP is extracted:
     * - If the trigger is a non-summary child: cancel the child, and if NO other non-summary
     *   children remain in the same groupKey, also cancel the group summary so nothing lingers.
     * - If the trigger is a FLAG_GROUP_SUMMARY (e.g., Gmail InboxStyle summary arriving first or alone):
     *   - If no children exist in the group, cancel the summary.
     *   - If 1 child exists in the group, cancel both that child and the summary.
     *   - If >=2 children exist, cancel ONLY the child(ren) containing the extracted OTP code,
     *     and only cancel the summary if all children matched (preserving unrelated unread emails).
     */
    fun planDismissKeys(
        triggerKey: String,
        triggerPkg: String,
        triggerGroupKey: String?,
        triggerIsSummary: Boolean,
        extractedCode: String,
        activeNotifications: List<ActiveNotifSnapshot>
    ): List<String> {
        val keysToDismiss = LinkedHashSet<String>()
        val sameGroup = if (triggerGroupKey.isNullOrBlank()) {
            emptyList()
        } else {
            activeNotifications.filter {
                it.packageName == triggerPkg && it.groupKey == triggerGroupKey
            }
        }
        val groupChildren = sameGroup.filter { !it.isGroupSummary }
        val groupSummaries = sameGroup.filter { it.isGroupSummary }

        if (!triggerIsSummary) {
            keysToDismiss.add(triggerKey)
            val remainingChildren = groupChildren.filter { it.key != triggerKey }
            if (remainingChildren.isEmpty()) {
                groupSummaries.forEach { keysToDismiss.add(it.key) }
            }
            return keysToDismiss.toList()
        }

        // Trigger was a group summary
        if (groupChildren.isEmpty()) {
            keysToDismiss.add(triggerKey)
            return keysToDismiss.toList()
        }

        if (groupChildren.size == 1) {
            keysToDismiss.add(groupChildren.first().key)
            keysToDismiss.add(triggerKey)
            groupSummaries.forEach { keysToDismiss.add(it.key) }
            return keysToDismiss.toList()
        }

        val matchingChildren = groupChildren.filter { child ->
            containsOtpCode(child.searchableText, extractedCode)
        }
        matchingChildren.forEach { keysToDismiss.add(it.key) }

        val remainingChildren = groupChildren.filter { it.key !in keysToDismiss }
        if (remainingChildren.isEmpty() && matchingChildren.isNotEmpty()) {
            keysToDismiss.add(triggerKey)
            groupSummaries.forEach { keysToDismiss.add(it.key) }
        }
        return keysToDismiss.toList()
    }

    fun containsOtpCode(text: String, code: String): Boolean {
        if (text.isBlank() || code.isBlank()) return false
        if (text.contains(code, ignoreCase = true)) return true
        val normCode = normalizeCode(code)
        if (normCode.length < 4) return false
        val normText = normalizeCode(text)
        return normText.contains(normCode, ignoreCase = true)
    }

    private fun normalizeCode(s: String): String =
        s.filter { it.isLetterOrDigit() }

    /**
     * Selects the lines to inspect from InboxStyle EXTRA_TEXT_LINES:
     * - For group summaries (multiple unread emails in Gmail), only inspect the FIRST (newest) line
     *   so older unread emails do not re-trigger stale OTPs when a new unrelated email arrives.
     * - For non-summary notifications, keep up to 3 non-blank lines.
     */
    fun selectInboxLines(lines: List<String>, isGroupSummary: Boolean): List<String> {
        val cleaned = lines.map { it.trim() }.filter { it.isNotBlank() }
        if (cleaned.isEmpty()) return emptyList()
        return if (isGroupSummary) listOf(cleaned.first()) else cleaned.take(3)
    }

    /**
     * Derives a clean sender label for Gmail/SMS notifications, including InboxStyle summaries
     * where EXTRA_TITLE may be a count ("2 new messages") or an account email address.
     */
    fun resolveSender(
        pkg: String,
        title: String,
        subText: String,
        conversationTitle: String,
        messagingSender: String,
        isGroupSummary: Boolean,
        inboxFirstLine: String?
    ): String {
        if (pkg == Prefs.PKG_GOOGLE_MESSAGES) {
            return when {
                title.isNotBlank() -> title
                conversationTitle.isNotBlank() -> conversationTitle
                messagingSender.isNotBlank() -> messagingSender
                else -> "SMS"
            }
        }

        if (isGroupSummary && !inboxFirstLine.isNullOrBlank() && isGenericGmailTitle(title)) {
            val extracted = extractSenderFromInboxLine(inboxFirstLine)
            if (extracted.isNotBlank()) return extracted
        }

        return when {
            subText.isNotBlank() && !subText.contains("@") -> subText
            title.isNotBlank() && !isGenericGmailTitle(title) -> title
            title.isNotBlank() -> title
            else -> "Gmail"
        }
    }

    private fun isGenericGmailTitle(title: String): Boolean {
        val t = title.trim()
        if (t.isBlank()) return true
        if (t.equals("Gmail", ignoreCase = true)) return true
        if (t.contains("@")) return true
        if (GENERIC_COUNT_TITLE_REGEX.matches(t)) return true
        return false
    }

    private fun extractSenderFromInboxLine(line: String): String {
        val trimmed = line.trim()
        // Gmail InboxStyle typically formats lines as "Sender  Subject..." or "Sender: Subject..."
        val doubleSpaceIdx = trimmed.indexOf("  ")
        if (doubleSpaceIdx in 1..40) {
            return trimmed.substring(0, doubleSpaceIdx).trim()
        }
        val colonIdx = trimmed.indexOfFirst { it == ':' || it == '：' }
        if (colonIdx in 1..40) {
            return trimmed.substring(0, colonIdx).trim()
        }
        return ""
    }

    private val GENERIC_COUNT_TITLE_REGEX = Regex(
        """^\d+\s*(new\s+messages?|unread\s+messages?|条新邮件|封新邮件|封未读邮件)$""",
        RegexOption.IGNORE_CASE
    )
}

class OtpNotificationListener : NotificationListenerService() {

    private val handler = Handler(Looper.getMainLooper())
    private val recentlyMarkedReadMs = LinkedHashMap<String, Long>()

    override fun onListenerConnected() {
        super.onListenerConnected()
        Log.i(TAG, "OtpNotificationListener connected")
    }

    override fun onNotificationPosted(sbn: StatusBarNotification?) {
        if (sbn == null) return
        val pkg = sbn.packageName ?: return
        if (pkg == packageName) return

        val app = applicationContext as? AutoTotpApp ?: return
        val prefs = app.prefs

        val monitored = when (pkg) {
            Prefs.PKG_GMAIL -> prefs.monitorGmail
            Prefs.PKG_GOOGLE_MESSAGES -> prefs.monitorSms
            else -> false
        }
        if (!monitored) return

        val notification = sbn.notification ?: return
        val isSummary = (notification.flags and Notification.FLAG_GROUP_SUMMARY) != 0
        val input = extractMessageInput(pkg, notification, sbn.postTime, isSummary)
        if (input == null) {
            if (!isSummary) Log.d(TAG, "Empty text from $pkg")
            return
        }

        val result = OtpActionPipeline.processMessage(this, input)
        Log.i(
            TAG,
            "Notification from $pkg summary=$isSummary group=${sbn.groupKey} extracted=${result?.code} conf=${result?.confidence}"
        )
        if (result != null) {
            val triggerKey = sbn.key
            val triggerGroupKey = sbn.groupKey
            val extractedCode = result.code
            val shouldMarkRead = prefs.autoMarkAsRead
            val shouldDismiss = prefs.autoDismissSourceNotification

            if (shouldMarkRead) {
                val inboxLineCount = notification.extras
                    ?.getCharSequenceArray(Notification.EXTRA_TEXT_LINES)
                    ?.count { !it.isNullOrBlank() } ?: 0
                val summaryTitle = notification.extras
                    ?.getCharSequence(Notification.EXTRA_TITLE)
                    ?.toString()
                    .orEmpty()

                if (!isSummary) {
                    markChildAsReadIfNeeded(sbn, pkg, extractedCode)
                } else {
                    handler.postDelayed({
                        markSummaryResolvedTargetsAsRead(
                            triggerKey = triggerKey,
                            triggerPkg = pkg,
                            triggerGroupKey = triggerGroupKey,
                            triggerInboxLineCount = inboxLineCount,
                            triggerSummaryTitle = summaryTitle,
                            extractedCode = extractedCode
                        )
                    }, SUMMARY_MARK_READ_DELAY_MS)
                }
            }

            if (shouldDismiss) {
                val dismissDelay = if (shouldMarkRead) {
                    DISMISS_AFTER_MARK_READ_DELAY_MS
                } else {
                    DISMISS_DELAY_MS
                }
                handler.postDelayed({
                    dismissMatchingNotifications(
                        triggerKey = triggerKey,
                        triggerPkg = pkg,
                        triggerGroupKey = triggerGroupKey,
                        triggerIsSummary = isSummary,
                        extractedCode = extractedCode
                    )
                }, dismissDelay)
            }
        }
    }

    private fun markChildAsReadIfNeeded(sbn: StatusBarNotification, pkg: String, code: String) {
        val dedupKey = "$pkg|$code"
        if (wasRecentlyMarkedRead(dedupKey)) return
        if (NotificationActionHelper.invokeMarkAsRead(sbn)) {
            recordMarkedRead(dedupKey)
        }
    }

    private fun markSummaryResolvedTargetsAsRead(
        triggerKey: String,
        triggerPkg: String,
        triggerGroupKey: String?,
        triggerInboxLineCount: Int,
        triggerSummaryTitle: String,
        extractedCode: String
    ) {
        val dedupKey = "$triggerPkg|$extractedCode"
        if (wasRecentlyMarkedRead(dedupKey)) return

        val activeList = try {
            activeNotifications?.toList().orEmpty()
        } catch (_: Throwable) {
            emptyList()
        }
        val snapshots = activeList
            .filter { it.packageName == triggerPkg }
            .map { toSnapshot(it) }

        val targetKeys = NotificationActionHelper.planMarkAsReadTargetKeys(
            triggerKey = triggerKey,
            triggerPkg = triggerPkg,
            triggerGroupKey = triggerGroupKey,
            triggerIsSummary = true,
            triggerInboxLineCount = triggerInboxLineCount,
            triggerSummaryTitle = triggerSummaryTitle,
            extractedCode = extractedCode,
            activeNotifications = snapshots
        )
        if (targetKeys.isEmpty()) return

        val byKey = activeList.associateBy { it.key }
        var markedAny = false
        for (key in targetKeys) {
            val targetSbn = byKey[key] ?: continue
            if (NotificationActionHelper.invokeMarkAsRead(targetSbn)) {
                markedAny = true
            }
        }
        if (markedAny) {
            recordMarkedRead(dedupKey)
        }
    }

    private fun wasRecentlyMarkedRead(dedupKey: String): Boolean {
        val now = System.currentTimeMillis()
        val prev = recentlyMarkedReadMs[dedupKey] ?: return false
        return (now - prev) < MARK_READ_DEDUP_WINDOW_MS
    }

    private fun recordMarkedRead(dedupKey: String) {
        val now = System.currentTimeMillis()
        recentlyMarkedReadMs[dedupKey] = now
        if (recentlyMarkedReadMs.size > 32) {
            val iter = recentlyMarkedReadMs.entries.iterator()
            while (iter.hasNext() && recentlyMarkedReadMs.size > 16) {
                val entry = iter.next()
                if ((now - entry.value) >= MARK_READ_DEDUP_WINDOW_MS) {
                    iter.remove()
                }
            }
        }
    }

    private fun dismissMatchingNotifications(
        triggerKey: String,
        triggerPkg: String,
        triggerGroupKey: String?,
        triggerIsSummary: Boolean,
        extractedCode: String
    ) {
        try {
            val snapshots = buildActiveSnapshots(triggerPkg)
            val keysToDismiss = NotificationDismissPlanner.planDismissKeys(
                triggerKey = triggerKey,
                triggerPkg = triggerPkg,
                triggerGroupKey = triggerGroupKey,
                triggerIsSummary = triggerIsSummary,
                extractedCode = extractedCode,
                activeNotifications = snapshots
            )
            for (key in keysToDismiss) {
                try {
                    cancelNotification(key)
                    Log.i(TAG, "Auto-dismissed source notification: $key")
                } catch (t: Throwable) {
                    Log.w(TAG, "Failed to dismiss source notification $key: ${t.message}")
                }
            }
        } catch (t: Throwable) {
            Log.w(TAG, "Group-aware dismiss failed, falling back: ${t.message}")
            if (!triggerIsSummary) {
                runCatching { cancelNotification(triggerKey) }
            }
        }
    }

    private fun buildActiveSnapshots(pkg: String): List<ActiveNotifSnapshot> {
        val current = try {
            activeNotifications
        } catch (_: Throwable) {
            null
        } ?: return emptyList()

        return current
            .filter { it.packageName == pkg }
            .map { toSnapshot(it) }
    }

    private fun toSnapshot(sbn: StatusBarNotification): ActiveNotifSnapshot {
        val notif = sbn.notification
        val isSummary = notif != null && (notif.flags and Notification.FLAG_GROUP_SUMMARY) != 0
        val text = if (notif != null) flattenSearchableText(notif, isSummary) else ""
        return ActiveNotifSnapshot(
            key = sbn.key,
            packageName = sbn.packageName,
            groupKey = sbn.groupKey,
            isGroupSummary = isSummary,
            searchableText = text
        )
    }

    private fun flattenSearchableText(notification: Notification, isSummary: Boolean): String {
        val input = extractMessageInput(Prefs.PKG_GMAIL, notification, 0L, isSummary) ?: return ""
        return listOf(input.title, input.text, input.bigText)
            .filter { it.isNotBlank() }
            .joinToString("\n")
    }

    private fun extractMessageInput(
        pkg: String,
        notification: Notification,
        postTime: Long,
        isSummary: Boolean
    ): MessageInput? {
        val extras = notification.extras ?: return null

        val title = extras.getCharSequence(Notification.EXTRA_TITLE)?.toString().orEmpty()
        val text = extras.getCharSequence(Notification.EXTRA_TEXT)?.toString().orEmpty()
        val bigText = extras.getCharSequence(Notification.EXTRA_BIG_TEXT)?.toString().orEmpty()
        val subText = extras.getCharSequence(Notification.EXTRA_SUB_TEXT)?.toString().orEmpty()
        val conversationTitle = extras.getCharSequence(Notification.EXTRA_CONVERSATION_TITLE)?.toString().orEmpty()

        val extraChunks = mutableListOf<String>()
        var inboxFirstLine: String? = null

        // InboxStyle lines (commonly used by Gmail for grouped / multi-unread summaries)
        val rawTextLines = extras.getCharSequenceArray(Notification.EXTRA_TEXT_LINES)
            ?.mapNotNull { it?.toString() }
            .orEmpty()
        val selectedInboxLines = NotificationDismissPlanner.selectInboxLines(rawTextLines, isSummary)
        if (selectedInboxLines.isNotEmpty()) {
            inboxFirstLine = selectedInboxLines.first()
            extraChunks.addAll(selectedInboxLines)
        }

        // MessagingStyle messages (used by Google Messages)
        var messagingSender = ""
        val rawMessages = extras.getParcelableArray(Notification.EXTRA_MESSAGES, Bundle::class.java)
        if (!rawMessages.isNullOrEmpty()) {
            val parsedMessages = Notification.MessagingStyle.Message.getMessagesFromBundleArray(rawMessages)
            val lastMessage = parsedMessages.lastOrNull()
            val msgText = lastMessage?.text?.toString()?.trim().orEmpty()
            if (msgText.isNotBlank()) {
                extraChunks.add(msgText)
            }
            messagingSender = lastMessage?.senderPerson?.name?.toString()?.trim().orEmpty()
            if (msgText.isBlank()) {
                val lastBundle = rawMessages.lastOrNull()
                val fallbackText = lastBundle?.getCharSequence("text")?.toString()?.trim().orEmpty()
                if (fallbackText.isNotBlank()) extraChunks.add(fallbackText)
            }
        }

        val mergedBig = buildString {
            if (bigText.isNotBlank()) append(bigText.trim())
            for (chunk in extraChunks) {
                if (!this.contains(chunk)) {
                    if (isNotEmpty()) append('\n')
                    append(chunk)
                }
            }
        }

        if (title.isBlank() && text.isBlank() && mergedBig.isBlank()) {
            return null
        }

        val sender = NotificationDismissPlanner.resolveSender(
            pkg = pkg,
            title = title,
            subText = subText,
            conversationTitle = conversationTitle,
            messagingSender = messagingSender,
            isGroupSummary = isSummary,
            inboxFirstLine = inboxFirstLine
        )

        return MessageInput(
            packageName = pkg,
            title = title,
            text = text,
            bigText = mergedBig,
            sender = sender,
            timestampMs = postTime
        )
    }

    companion object {
        private const val TAG = "AutoTotpListener"
        private const val SUMMARY_MARK_READ_DELAY_MS = 250L
        private const val DISMISS_DELAY_MS = 350L
        private const val DISMISS_AFTER_MARK_READ_DELAY_MS = 850L
        private const val MARK_READ_DEDUP_WINDOW_MS = 15_000L
    }
}
