package com.brill.autototp.service

import com.brill.autototp.data.Prefs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OtpNotificationGroupingTest {

    @Test
    fun soleChildDismissesBothChildAndGroupSummary() {
        val active = listOf(
            ActiveNotifSnapshot(
                key = "0|com.google.android.gm|1|summary|100",
                packageName = Prefs.PKG_GMAIL,
                groupKey = "gmail_acct_1",
                isGroupSummary = true,
                searchableText = "OpenAI  Your verification code is 648291"
            ),
            ActiveNotifSnapshot(
                key = "0|com.google.android.gm|2|child_otp|100",
                packageName = Prefs.PKG_GMAIL,
                groupKey = "gmail_acct_1",
                isGroupSummary = false,
                searchableText = "OpenAI\nYour verification code is 648291"
            )
        )

        val keys = NotificationDismissPlanner.planDismissKeys(
            triggerKey = "0|com.google.android.gm|2|child_otp|100",
            triggerPkg = Prefs.PKG_GMAIL,
            triggerGroupKey = "gmail_acct_1",
            triggerIsSummary = false,
            extractedCode = "648291",
            activeNotifications = active
        )

        assertEquals(
            listOf(
                "0|com.google.android.gm|2|child_otp|100",
                "0|com.google.android.gm|1|summary|100"
            ),
            keys
        )
    }

    @Test
    fun multiChildGroupDismissesOnlyOtpChildPreservingOtherEmailsAndSummary() {
        val active = listOf(
            ActiveNotifSnapshot(
                key = "0|com.google.android.gm|1|summary|100",
                packageName = Prefs.PKG_GMAIL,
                groupKey = "gmail_acct_1",
                isGroupSummary = true,
                searchableText = "OpenAI  Your verification code is 648291"
            ),
            ActiveNotifSnapshot(
                key = "0|com.google.android.gm|2|child_otp|100",
                packageName = Prefs.PKG_GMAIL,
                groupKey = "gmail_acct_1",
                isGroupSummary = false,
                searchableText = "OpenAI\nYour verification code is 648291"
            ),
            ActiveNotifSnapshot(
                key = "0|com.google.android.gm|3|child_other|100",
                packageName = Prefs.PKG_GMAIL,
                groupKey = "gmail_acct_1",
                isGroupSummary = false,
                searchableText = "Newsletter\nWeekly digest"
            )
        )

        val keys = NotificationDismissPlanner.planDismissKeys(
            triggerKey = "0|com.google.android.gm|2|child_otp|100",
            triggerPkg = Prefs.PKG_GMAIL,
            triggerGroupKey = "gmail_acct_1",
            triggerIsSummary = false,
            extractedCode = "648291",
            activeNotifications = active
        )

        assertEquals(listOf("0|com.google.android.gm|2|child_otp|100"), keys)
    }

    @Test
    fun summaryTriggerWithMultipleChildrenDismissesOnlyMatchingOtpChild() {
        val active = listOf(
            ActiveNotifSnapshot(
                key = "0|com.google.android.gm|1|summary|100",
                packageName = Prefs.PKG_GMAIL,
                groupKey = "gmail_acct_1",
                isGroupSummary = true,
                searchableText = "GitHub  Enter 291-847 to sign in"
            ),
            ActiveNotifSnapshot(
                key = "0|com.google.android.gm|2|child_otp|100",
                packageName = Prefs.PKG_GMAIL,
                groupKey = "gmail_acct_1",
                isGroupSummary = false,
                searchableText = "GitHub\nEnter code 291-847 to continue"
            ),
            ActiveNotifSnapshot(
                key = "0|com.google.android.gm|3|child_other|100",
                packageName = Prefs.PKG_GMAIL,
                groupKey = "gmail_acct_1",
                isGroupSummary = false,
                searchableText = "Alice\nLunch tomorrow?"
            )
        )

        val keys = NotificationDismissPlanner.planDismissKeys(
            triggerKey = "0|com.google.android.gm|1|summary|100",
            triggerPkg = Prefs.PKG_GMAIL,
            triggerGroupKey = "gmail_acct_1",
            triggerIsSummary = true,
            extractedCode = "291847",
            activeNotifications = active
        )

        assertEquals(listOf("0|com.google.android.gm|2|child_otp|100"), keys)
    }

    @Test
    fun summaryTriggerWithSoleChildDismissesBothChildAndSummary() {
        val active = listOf(
            ActiveNotifSnapshot(
                key = "0|com.google.android.gm|1|summary|100",
                packageName = Prefs.PKG_GMAIL,
                groupKey = "gmail_acct_1",
                isGroupSummary = true,
                searchableText = "OpenAI  Code 739104"
            ),
            ActiveNotifSnapshot(
                key = "0|com.google.android.gm|2|child_otp|100",
                packageName = Prefs.PKG_GMAIL,
                groupKey = "gmail_acct_1",
                isGroupSummary = false,
                searchableText = "OpenAI\nYour verification code is 739104"
            )
        )

        val keys = NotificationDismissPlanner.planDismissKeys(
            triggerKey = "0|com.google.android.gm|1|summary|100",
            triggerPkg = Prefs.PKG_GMAIL,
            triggerGroupKey = "gmail_acct_1",
            triggerIsSummary = true,
            extractedCode = "739104",
            activeNotifications = active
        )

        assertEquals(
            listOf(
                "0|com.google.android.gm|2|child_otp|100",
                "0|com.google.android.gm|1|summary|100"
            ),
            keys
        )
    }

    @Test
    fun inboxStyleSummaryOnlySelectsNewestLine() {
        val lines = listOf(
            "Newsletter  Big spring sale",
            "OpenAI  Old verification code 123456",
            "GitHub  Old code 654321"
        )
        val summarySelected = NotificationDismissPlanner.selectInboxLines(lines, isGroupSummary = true)
        assertEquals(listOf("Newsletter  Big spring sale"), summarySelected)

        val childSelected = NotificationDismissPlanner.selectInboxLines(lines, isGroupSummary = false)
        assertEquals(3, childSelected.size)
    }

    @Test
    fun resolvesSenderFromGmailInboxSummaryLineWhenTitleIsGeneric() {
        val sender = NotificationDismissPlanner.resolveSender(
            pkg = Prefs.PKG_GMAIL,
            title = "2 new messages",
            subText = "user@gmail.com",
            conversationTitle = "",
            messagingSender = "",
            isGroupSummary = true,
            inboxFirstLine = "OpenAI  Your verification code is 648291"
        )
        assertEquals("OpenAI", sender)

        assertTrue(NotificationDismissPlanner.containsOtpCode("Code: 291-847", "291847"))
        assertFalse(NotificationDismissPlanner.containsOtpCode("No code here", "291847"))
    }
}
