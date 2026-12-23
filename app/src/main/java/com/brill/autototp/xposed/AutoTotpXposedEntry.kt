package com.brill.autototp.xposed

import de.robv.android.xposed.IXposedHookLoadPackage
import de.robv.android.xposed.XC_MethodHook
import de.robv.android.xposed.XC_MethodReplacement
import de.robv.android.xposed.XposedBridge
import de.robv.android.xposed.XposedHelpers
import de.robv.android.xposed.callbacks.XC_LoadPackage

object XposedStatus {
    fun isModuleActive(): Boolean = false
}

/**
 * Vector / LSPosed hook entry:
 * 1. Marks XposedStatus.isModuleActive() = true inside AutoTOTP itself.
 * 2. Exempts com.brill.autototp from Android 15/16 OTP notification redaction inside system_server
 *    by hooking the verified NotificationManagerService$NotificationListeners methods:
 *    - isAppTrustedNotificationListenerService(int uid, String pkg)
 *    - isUidTrusted(int uid)
 *    so our NotificationListenerService always receives unredacted SMS & Gmail text across reboots.
 */
class AutoTotpXposedEntry : IXposedHookLoadPackage {

    override fun handleLoadPackage(lpparam: XC_LoadPackage.LoadPackageParam) {
        when (lpparam.packageName) {
            SELF_PKG -> hookSelf(lpparam)
            "android" -> hookSystemServerOtpRedaction(lpparam)
        }
    }

    private fun hookSelf(lpparam: XC_LoadPackage.LoadPackageParam) {
        try {
            XposedHelpers.findAndHookMethod(
                "com.brill.autototp.xposed.XposedStatus",
                lpparam.classLoader,
                "isModuleActive",
                XC_MethodReplacement.returnConstant(true)
            )
        } catch (t: Throwable) {
            XposedBridge.log("$TAG: hookSelf failed: ${t.message}")
        }
    }

    private fun hookSystemServerOtpRedaction(lpparam: XC_LoadPackage.LoadPackageParam) {
        val listenersClass = XposedHelpers.findClassIfExists(
            LISTENERS_CLASS,
            lpparam.classLoader
        )
        if (listenersClass == null) {
            XposedBridge.log("$TAG: class not found: $LISTENERS_CLASS")
            return
        }

        var attachedHooks = 0

        // 1. Hook isAppTrustedNotificationListenerService(int uid, String pkg):
        //    Called in onServiceAdded() and setPackageOrComponentEnabled() to populate mTrustedListenerUids.
        try {
            val hooks = XposedBridge.hookAllMethods(
                listenersClass,
                "isAppTrustedNotificationListenerService",
                object : XC_MethodHook() {
                    override fun beforeHookedMethod(param: MethodHookParam) {
                        val pkg = param.args?.getOrNull(1) as? String ?: return
                        if (pkg == SELF_PKG) {
                            param.result = true
                        }
                    }
                }
            )
            attachedHooks += hooks.size
        } catch (t: Throwable) {
            XposedBridge.log("$TAG: failed to hook isAppTrustedNotificationListenerService: ${t.message}")
        }

        // 2. Hook isUidTrusted(int uid):
        //    Checked directly in prepareNotifyPostedLocked(), makeRankingUpdateLocked(),
        //    addToListIfNeeded(), and notifyRemovedLocked().
        try {
            val hooks = XposedBridge.hookAllMethods(
                listenersClass,
                "isUidTrusted",
                object : XC_MethodHook() {
                    override fun beforeHookedMethod(param: MethodHookParam) {
                        val uid = param.args?.getOrNull(0) as? Int ?: return
                        if (uid < FIRST_APPLICATION_UID) return
                        if (isSelfUid(param.thisObject, uid)) {
                            param.result = true
                        }
                    }
                }
            )
            attachedHooks += hooks.size
        } catch (t: Throwable) {
            XposedBridge.log("$TAG: failed to hook isUidTrusted: ${t.message}")
        }

        XposedBridge.log("$TAG: attached $attachedHooks Android 16 OTP redaction exemption hook(s) on $LISTENERS_CLASS")
    }

    private fun isSelfUid(listenersObj: Any?, uid: Int): Boolean {
        if (listenersObj == null) return false
        return try {
            val nms = XposedHelpers.getSurroundingThis(listenersObj) ?: return false
            val pmi = XposedHelpers.getObjectField(nms, "mPackageManagerInternal") ?: return false
            val userId = uid / PER_USER_RANGE
            val selfUid = XposedHelpers.callMethod(pmi, "getPackageUid", SELF_PKG, 0L, userId) as? Int
            selfUid != null && selfUid >= 0 && selfUid == uid
        } catch (_: Throwable) {
            false
        }
    }

    companion object {
        private const val TAG = "AutoTotpXposed"
        private const val SELF_PKG = "com.brill.autototp"
        private const val LISTENERS_CLASS =
            "com.android.server.notification.NotificationManagerService\$NotificationListeners"
        private const val FIRST_APPLICATION_UID = 10000
        private const val PER_USER_RANGE = 100000
    }
}
