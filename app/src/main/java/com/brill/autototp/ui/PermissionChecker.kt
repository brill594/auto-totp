package com.brill.autototp.ui

import android.Manifest
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.provider.Settings
import androidx.core.content.ContextCompat
import com.brill.autototp.AutoTotpApp
import com.brill.autototp.service.OtpNotificationListener

data class RequiredPermissionsState(
    val postNotifications: Boolean,
    val notificationListener: Boolean,
    val promotedNotifications: Boolean
) {
    val grantedCount: Int
        get() = (if (postNotifications) 1 else 0) +
            (if (notificationListener) 1 else 0) +
            (if (promotedNotifications) 1 else 0)

    val allGranted: Boolean
        get() = postNotifications && notificationListener && promotedNotifications
}

object PermissionChecker {

    fun checkRequired(context: Context): RequiredPermissionsState {
        return RequiredPermissionsState(
            postNotifications = hasPostNotifications(context),
            notificationListener = hasNotificationListener(context),
            promotedNotifications = hasPromotedNotifications(context)
        )
    }

    fun hasPostNotifications(context: Context): Boolean {
        return ContextCompat.checkSelfPermission(
            context,
            Manifest.permission.POST_NOTIFICATIONS
        ) == PackageManager.PERMISSION_GRANTED
    }

    fun hasNotificationListener(context: Context): Boolean {
        val flat = Settings.Secure.getString(
            context.contentResolver,
            "enabled_notification_listeners"
        ).orEmpty()
        val comp = ComponentName(context, OtpNotificationListener::class.java)
        val full = comp.flattenToString()
        val short = comp.flattenToShortString()
        return flat.split(':').any { it == full || it == short }
    }

    fun hasPromotedNotifications(context: Context): Boolean {
        val app = context.applicationContext as? AutoTotpApp ?: return false
        return app.capsuleManager.canPostPromoted()
    }

    fun openAppNotificationSettings(context: Context) {
        val intent = Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS).apply {
            putExtra(Settings.EXTRA_APP_PACKAGE, context.packageName)
        }
        context.startActivity(intent)
    }

    fun openNotificationListenerSettings(context: Context) {
        context.startActivity(Intent(Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS))
    }

    fun openPromotedNotificationSettings(context: Context) {
        val intent = Intent("android.settings.APP_NOTIFICATION_PROMOTION_SETTINGS").apply {
            putExtra(Settings.EXTRA_APP_PACKAGE, context.packageName)
        }
        runCatching { context.startActivity(intent) }.onFailure {
            openAppNotificationSettings(context)
        }
    }
}
