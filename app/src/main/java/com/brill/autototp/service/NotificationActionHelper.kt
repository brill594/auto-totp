package com.brill.autototp.service

import android.app.Notification
import android.app.PendingIntent
import android.service.notification.StatusBarNotification
import android.util.Log

internal data class ActionDescriptor(
    val index: Int,
    val title: String,
    val semanticAction: Int,
    val hasRemoteInputs: Boolean,
    val hasPendingIntent: Boolean
)

/**
 * Pure-Kotlin locator and safety planner for invoking a notification's "Mark as read" action
 * without accidentally triggering Reply, Archive, Delete, Copy, or bulk multi-email actions.
 */
internal object NotificationActionHelper {

    private const val TAG = "AutoTotpAction"

    // Standard Android Notification.Action.SEMANTIC_ACTION_* constants mirrored for JVM tests.
    const val SEMANTIC_ACTION_NONE = 0
    const val SEMANTIC_ACTION_REPLY = 1
    const val SEMANTIC_ACTION_MARK_AS_READ = 2
    const val SEMANTIC_ACTION_MARK_AS_UNREAD = 3
    const val SEMANTIC_ACTION_DELETE = 4
    const val SEMANTIC_ACTION_ARCHIVE = 5
    const val SEMANTIC_ACTION_MUTE = 6
    const val SEMANTIC_ACTION_THUMBS_DOWN = 9

    private val BLOCKED_SEMANTIC_ACTIONS = setOf(
        SEMANTIC_ACTION_REPLY,
        SEMANTIC_ACTION_MARK_AS_UNREAD,
        SEMANTIC_ACTION_DELETE,
        SEMANTIC_ACTION_ARCHIVE,
        SEMANTIC_ACTION_MUTE,
        SEMANTIC_ACTION_THUMBS_DOWN
    )

    private val DISALLOWED_TITLE_TOKENS = listOf(
        "unread", "未读", "未讀", "未読",
        "archive", "归档", "歸檔", "封存", "アーカイブ",
        "delete", "删除", "刪除", "削除", "trash",
        "reply", "回复", "回覆", "返信",
        "copy", "复制", "複製", "コピー",
        "spam", "垃圾", "report", "举报", "檢舉",
        "unsubscribe", "退订", "退訂",
        "mute", "静音", "靜音",
        "forward", "转发", "轉發"
    )

    private val MARK_AS_READ_TITLE_TOKENS = listOf(
        "标记为已读",
        "标为已读",
        "设为已读",
        "標示為已讀",
        "標記為已讀",
        "標為已讀",
        "mark as read",
        "mark read",
        "既読にする",
        "既読としてマーク"
    )

    private val EXACT_SHORT_READ_TITLES = setOf("已读", "已讀", "既読", "read")

    private val MULTI_MESSAGE_TITLE_REGEX = Regex(
        """^\s*(\d+)\s*(?:new\s+messages?|unread\s+messages?|条新邮件|封新邮件|封未读邮件|條新郵件|封新郵件|件の新着)""",
        RegexOption.IGNORE_CASE
    )

    /**
     * Selects the safest mark-as-read action index from a list of notification actions:
     * 1. Strictly excludes actions with RemoteInputs, missing PendingIntent, blocked semantic
     *    actions (Reply/Archive/Delete/MarkUnread/Mute), or disallowed title keywords.
     * 2. Prefers `SEMANTIC_ACTION_MARK_AS_READ`.
     * 3. Falls back to localized mark-as-read title matching (ZH-Hans, ZH-Hant, EN, JA).
     */
    fun findMarkAsReadActionIndex(actions: List<ActionDescriptor>): Int? {
        val eligible = actions.filter { action ->
            action.hasPendingIntent &&
                !action.hasRemoteInputs &&
                action.semanticAction !in BLOCKED_SEMANTIC_ACTIONS &&
                !isDisallowedTitle(action.title)
        }
        if (eligible.isEmpty()) return null

        eligible.firstOrNull { it.semanticAction == SEMANTIC_ACTION_MARK_AS_READ }?.let {
            return it.index
        }

        eligible.firstOrNull { isMarkAsReadTitle(it.title) }?.let {
            return it.index
        }

        return null
    }

    /**
     * Computes which notification key(s) are safe to mark as read:
     * - For a non-summary child notification: marks only that child (`triggerKey`).
     * - For a `FLAG_GROUP_SUMMARY` notification:
     *   - If 1 child exists in the group, returns ONLY that child (never the summary).
     *   - If >=2 children exist in the group, returns ONLY the child(ren) whose text contains
     *     `extractedCode` (never the summary, preserving unrelated unread emails).
     *   - If 0 children exist, returns `triggerKey` ONLY when it is demonstrably a single-item
     *     summary (`triggerInboxLineCount <= 1` and title does not report >=2 messages).
     */
    fun planMarkAsReadTargetKeys(
        triggerKey: String,
        triggerPkg: String,
        triggerGroupKey: String?,
        triggerIsSummary: Boolean,
        triggerInboxLineCount: Int,
        triggerSummaryTitle: String,
        extractedCode: String,
        activeNotifications: List<ActiveNotifSnapshot>
    ): List<String> {
        if (!triggerIsSummary) {
            return listOf(triggerKey)
        }

        val groupChildren = if (triggerGroupKey.isNullOrBlank()) {
            emptyList()
        } else {
            activeNotifications.filter {
                it.packageName == triggerPkg &&
                    it.groupKey == triggerGroupKey &&
                    !it.isGroupSummary
            }
        }

        if (groupChildren.size == 1) {
            return listOf(groupChildren.first().key)
        }

        if (groupChildren.size >= 2) {
            return groupChildren
                .filter { NotificationDismissPlanner.containsOtpCode(it.searchableText, extractedCode) }
                .map { it.key }
        }

        // No child notifications present: only allow marking summary if it represents a single item.
        return if (isSingleItemSummary(triggerInboxLineCount, triggerSummaryTitle)) {
            listOf(triggerKey)
        } else {
            emptyList()
        }
    }

    internal fun isSingleItemSummary(inboxLineCount: Int, summaryTitle: String): Boolean {
        if (inboxLineCount > 1) return false
        val m = MULTI_MESSAGE_TITLE_REGEX.find(summaryTitle.trim())
        if (m != null) {
            val count = m.groupValues[1].toIntOrNull() ?: 2
            if (count > 1) return false
        }
        return true
    }

    internal fun isDisallowedTitle(rawTitle: String): Boolean {
        val norm = rawTitle.trim().lowercase()
        if (norm.isEmpty()) return false
        return DISALLOWED_TITLE_TOKENS.any { norm.contains(it) }
    }

    internal fun isMarkAsReadTitle(rawTitle: String): Boolean {
        val norm = rawTitle.trim().lowercase()
        if (norm.isEmpty() || isDisallowedTitle(norm)) return false
        if (norm in EXACT_SHORT_READ_TITLES) return true
        return MARK_AS_READ_TITLE_TOKENS.any { norm.contains(it) }
    }

    fun findMarkAsReadAction(notification: Notification?): Notification.Action? {
        val actions = notification?.actions ?: return null
        if (actions.isEmpty()) return null

        val descriptors = actions.mapIndexed { idx, action ->
            ActionDescriptor(
                index = idx,
                title = action.title?.toString().orEmpty(),
                semanticAction = action.semanticAction,
                hasRemoteInputs = !action.remoteInputs.isNullOrEmpty(),
                hasPendingIntent = action.actionIntent != null
            )
        }
        val matchedIndex = findMarkAsReadActionIndex(descriptors) ?: return null
        return actions.getOrNull(matchedIndex)
    }

    fun invokeMarkAsRead(sbn: StatusBarNotification): Boolean {
        val action = findMarkAsReadAction(sbn.notification) ?: return false
        val pi = action.actionIntent ?: return false
        return try {
            pi.send()
            Log.i(
                TAG,
                "Marked notification as read: key=${sbn.key} action='${action.title}' semantic=${action.semanticAction}"
            )
            true
        } catch (e: PendingIntent.CanceledException) {
            Log.w(TAG, "Mark-as-read PendingIntent canceled for ${sbn.key}: ${e.message}")
            false
        } catch (e: SecurityException) {
            Log.w(TAG, "Mark-as-read PendingIntent blocked for ${sbn.key}: ${e.message}")
            false
        } catch (t: Throwable) {
            Log.w(TAG, "Mark-as-read failed for ${sbn.key}: ${t.message}")
            false
        }
    }
}
