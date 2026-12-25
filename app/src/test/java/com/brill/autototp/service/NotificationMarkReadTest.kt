package com.brill.autototp.service

import com.brill.autototp.data.Prefs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class NotificationMarkReadTest {

    @Test
    fun prefersSemanticActionMarkAsReadOverTitleFallback() {
        val actions = listOf(
            ActionDescriptor(
                index = 0,
                title = "回复",
                semanticAction = NotificationActionHelper.SEMANTIC_ACTION_REPLY,
                hasRemoteInputs = true,
                hasPendingIntent = true
            ),
            ActionDescriptor(
                index = 1,
                title = "自定义按钮",
                semanticAction = NotificationActionHelper.SEMANTIC_ACTION_MARK_AS_READ,
                hasRemoteInputs = false,
                hasPendingIntent = true
            ),
            ActionDescriptor(
                index = 2,
                title = "标记为已读",
                semanticAction = NotificationActionHelper.SEMANTIC_ACTION_NONE,
                hasRemoteInputs = false,
                hasPendingIntent = true
            )
        )

        assertEquals(1, NotificationActionHelper.findMarkAsReadActionIndex(actions))
    }

    @Test
    fun matchesMultilingualMarkAsReadTitleWhenSemanticActionIsNone() {
        val localizedTitles = listOf(
            "标记为已读",
            "标为已读",
            "標示為已讀",
            "Mark as read",
            "Mark Read",
            "既読にする"
        )
        for (title in localizedTitles) {
            val actions = listOf(
                ActionDescriptor(
                    index = 0,
                    title = "归档",
                    semanticAction = NotificationActionHelper.SEMANTIC_ACTION_ARCHIVE,
                    hasRemoteInputs = false,
                    hasPendingIntent = true
                ),
                ActionDescriptor(
                    index = 1,
                    title = title,
                    semanticAction = NotificationActionHelper.SEMANTIC_ACTION_NONE,
                    hasRemoteInputs = false,
                    hasPendingIntent = true
                )
            )
            assertEquals("Failed for title '$title'", 1, NotificationActionHelper.findMarkAsReadActionIndex(actions))
        }
    }

    @Test
    fun strictlyExcludesReplyArchiveDeleteCopyAndUnreadActions() {
        val actions = listOf(
            ActionDescriptor(
                index = 0,
                title = "回复",
                semanticAction = NotificationActionHelper.SEMANTIC_ACTION_MARK_AS_READ,
                hasRemoteInputs = true,
                hasPendingIntent = true
            ),
            ActionDescriptor(
                index = 1,
                title = "Archive",
                semanticAction = NotificationActionHelper.SEMANTIC_ACTION_ARCHIVE,
                hasRemoteInputs = false,
                hasPendingIntent = true
            ),
            ActionDescriptor(
                index = 2,
                title = "删除",
                semanticAction = NotificationActionHelper.SEMANTIC_ACTION_DELETE,
                hasRemoteInputs = false,
                hasPendingIntent = true
            ),
            ActionDescriptor(
                index = 3,
                title = "复制“821533”",
                semanticAction = NotificationActionHelper.SEMANTIC_ACTION_NONE,
                hasRemoteInputs = false,
                hasPendingIntent = true
            ),
            ActionDescriptor(
                index = 4,
                title = "Mark as unread",
                semanticAction = NotificationActionHelper.SEMANTIC_ACTION_NONE,
                hasRemoteInputs = false,
                hasPendingIntent = true
            ),
            ActionDescriptor(
                index = 5,
                title = "标记为未读",
                semanticAction = NotificationActionHelper.SEMANTIC_ACTION_NONE,
                hasRemoteInputs = false,
                hasPendingIntent = true
            ),
            ActionDescriptor(
                index = 6,
                title = "标记为已读",
                semanticAction = NotificationActionHelper.SEMANTIC_ACTION_MARK_AS_READ,
                hasRemoteInputs = false,
                hasPendingIntent = false
            )
        )

        assertNull(NotificationActionHelper.findMarkAsReadActionIndex(actions))
    }

    @Test
    fun multiChildGmailSummaryOnlyMarksMatchingOtpChildNeverBulkSummary() {
        val active = listOf(
            ActiveNotifSnapshot(
                key = "0|com.google.android.gm|1|summary|100",
                packageName = Prefs.PKG_GMAIL,
                groupKey = "gmail_acct_1",
                isGroupSummary = true,
                searchableText = "GitHub  Your code is 592047"
            ),
            ActiveNotifSnapshot(
                key = "0|com.google.android.gm|2|child_otp|100",
                packageName = Prefs.PKG_GMAIL,
                groupKey = "gmail_acct_1",
                isGroupSummary = false,
                searchableText = "GitHub\nEnter code 592-047 to sign in"
            ),
            ActiveNotifSnapshot(
                key = "0|com.google.android.gm|3|child_other|100",
                packageName = Prefs.PKG_GMAIL,
                groupKey = "gmail_acct_1",
                isGroupSummary = false,
                searchableText = "Boss\nImportant project update"
            )
        )

        val markTargets = NotificationActionHelper.planMarkAsReadTargetKeys(
            triggerKey = "0|com.google.android.gm|1|summary|100",
            triggerPkg = Prefs.PKG_GMAIL,
            triggerGroupKey = "gmail_acct_1",
            triggerIsSummary = true,
            triggerInboxLineCount = 2,
            triggerSummaryTitle = "2 new messages",
            extractedCode = "592047",
            activeNotifications = active
        )

        assertEquals(listOf("0|com.google.android.gm|2|child_otp|100"), markTargets)

        // Verify dismiss planner agrees and also preserves summary + unrelated child.
        val dismissTargets = NotificationDismissPlanner.planDismissKeys(
            triggerKey = "0|com.google.android.gm|1|summary|100",
            triggerPkg = Prefs.PKG_GMAIL,
            triggerGroupKey = "gmail_acct_1",
            triggerIsSummary = true,
            extractedCode = "592047",
            activeNotifications = active
        )
        assertEquals(listOf("0|com.google.android.gm|2|child_otp|100"), dismissTargets)
    }

    @Test
    fun summaryWithSoleChildTargetsChildInsteadOfSummary() {
        val active = listOf(
            ActiveNotifSnapshot(
                key = "0|com.google.android.gm|1|summary|100",
                packageName = Prefs.PKG_GMAIL,
                groupKey = "gmail_acct_1",
                isGroupSummary = true,
                searchableText = "OpenAI  Code 648291"
            ),
            ActiveNotifSnapshot(
                key = "0|com.google.android.gm|2|child_otp|100",
                packageName = Prefs.PKG_GMAIL,
                groupKey = "gmail_acct_1",
                isGroupSummary = false,
                searchableText = "OpenAI\nYour verification code is 648291"
            )
        )

        val markTargets = NotificationActionHelper.planMarkAsReadTargetKeys(
            triggerKey = "0|com.google.android.gm|1|summary|100",
            triggerPkg = Prefs.PKG_GMAIL,
            triggerGroupKey = "gmail_acct_1",
            triggerIsSummary = true,
            triggerInboxLineCount = 1,
            triggerSummaryTitle = "OpenAI",
            extractedCode = "648291",
            activeNotifications = active
        )

        assertEquals(listOf("0|com.google.android.gm|2|child_otp|100"), markTargets)
    }

    @Test
    fun standaloneSummaryOnlyMarkedReadWhenSingleMessageNeverWhenMultiMessage() {
        val singleSummary = NotificationActionHelper.planMarkAsReadTargetKeys(
            triggerKey = "0|com.google.android.gm|1|summary|100",
            triggerPkg = Prefs.PKG_GMAIL,
            triggerGroupKey = "gmail_acct_1",
            triggerIsSummary = true,
            triggerInboxLineCount = 1,
            triggerSummaryTitle = "OpenAI",
            extractedCode = "648291",
            activeNotifications = emptyList()
        )
        assertEquals(listOf("0|com.google.android.gm|1|summary|100"), singleSummary)

        val multiLineSummary = NotificationActionHelper.planMarkAsReadTargetKeys(
            triggerKey = "0|com.google.android.gm|1|summary|100",
            triggerPkg = Prefs.PKG_GMAIL,
            triggerGroupKey = "gmail_acct_1",
            triggerIsSummary = true,
            triggerInboxLineCount = 3,
            triggerSummaryTitle = "OpenAI",
            extractedCode = "648291",
            activeNotifications = emptyList()
        )
        assertEquals(emptyList<String>(), multiLineSummary)

        val multiTitleSummary = NotificationActionHelper.planMarkAsReadTargetKeys(
            triggerKey = "0|com.google.android.gm|1|summary|100",
            triggerPkg = Prefs.PKG_GMAIL,
            triggerGroupKey = "gmail_acct_1",
            triggerIsSummary = true,
            triggerInboxLineCount = 0,
            triggerSummaryTitle = "3 new messages",
            extractedCode = "648291",
            activeNotifications = emptyList()
        )
        assertEquals(emptyList<String>(), multiTitleSummary)
    }

    @Test
    fun childNotificationDirectlyTargetsItself() {
        val targets = NotificationActionHelper.planMarkAsReadTargetKeys(
            triggerKey = "0|com.google.android.apps.messaging|5|sms|100",
            triggerPkg = Prefs.PKG_GOOGLE_MESSAGES,
            triggerGroupKey = "sms_group",
            triggerIsSummary = false,
            triggerInboxLineCount = 0,
            triggerSummaryTitle = "95555",
            extractedCode = "821533",
            activeNotifications = emptyList()
        )
        assertEquals(listOf("0|com.google.android.apps.messaging|5|sms|100"), targets)
    }
}
